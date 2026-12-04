#!/usr/bin/env python3
"""Hold the main DensePol predictor fixed and sweep the *reference* angular density.

Table 3 varies training-label density against one fixed 180-view reference.
This probe is the transpose: one fixed predictor scored against N-view
references for N in {4, 8, 16, 32, 90(even), 90(odd), 180}. If reference
sparsity is what injects error, the measured error should fall as N grows.

Two AoLP columns are reported because the DoLP>0.05 mask is derived from the
reference itself, so an own-mask column changes its pixel population between
rows. The common-mask column reuses the measurement-disjoint odd-indexed
90-view mask for every row and is the one that is comparable across rows.
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ABL = Path("data/label_density")
FULL180 = Path("data/processed/test/Polarized_encoded")
ODD90 = ABL / "ref_b90/test/Polarized_encoded"

REFERENCES = [
    ("4", ABL / "labels_n4/test/Polarized_encoded"),
    ("8", ABL / "labels_n8/test/Polarized_encoded"),
    ("16", ABL / "labels_n16/test/Polarized_encoded"),
    ("32", ABL / "labels_n32/test/Polarized_encoded"),
    ("90even", ABL / "labels_n90/test/Polarized_encoded"),
    ("90odd", ODD90),
    ("180", FULL180),
]


def configure_references(labels_root, full_root):
    global ABL, FULL180, ODD90, REFERENCES
    ABL, FULL180 = Path(labels_root), Path(full_root)
    ODD90 = ABL / "ref_b90/test/Polarized_encoded"
    REFERENCES = [(str(n), ABL / f"labels_n{n}/test/Polarized_encoded") for n in [4,8,16,32]]
    REFERENCES += [("90even", ABL / "labels_n90/test/Polarized_encoded"), ("90odd", ODD90), ("180", FULL180)]


def read_encoded(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    if image.dtype == np.uint16:
        return image.astype(np.float32) / 65535.0
    return image.astype(np.float32)


def decode(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sin2a = image_bgr[..., 0] * 2.0 - 1.0
    cos2a = image_bgr[..., 1] * 2.0 - 1.0
    norm = np.sqrt(sin2a**2 + cos2a**2).clip(1e-8)
    aolp = 0.5 * np.arctan2(sin2a / norm, cos2a / norm)
    dolp = np.clip(image_bgr[..., 2], 0.0, 1.0)
    return aolp, dolp


def angular_error_deg(target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    difference = np.rad2deg(prediction - target)
    return np.abs((difference + 90.0) % 180.0 - 90.0)


def score_one(job: tuple[str, str, float]) -> list[dict]:
    """All references for a single test image; the prediction is read once."""
    stem, pred_path, threshold = job
    prediction = read_encoded(Path(pred_path))
    pred_aolp, pred_dolp = decode(prediction)

    common_mask = decode(read_encoded(ODD90 / stem))[1] > threshold

    rows = []
    for name, gt_dir in REFERENCES:
        target = read_encoded(Path(gt_dir) / stem)
        if target.shape[:2] != prediction.shape[:2]:
            raise ValueError(f"{stem}: {target.shape[:2]} vs {prediction.shape[:2]}")
        gt_aolp, gt_dolp = decode(target)
        error = angular_error_deg(gt_aolp, pred_aolp)
        own_mask = gt_dolp > threshold
        rows.append(
            {
                "reference": name,
                "filename": stem,
                "aolp_mae_deg": float(error.mean()),
                "aolp_masked_own_deg": float(error[own_mask].mean()) if own_mask.any() else np.nan,
                "aolp_masked_common_deg": float(error[common_mask].mean()) if common_mask.any() else np.nan,
                "own_mask_fraction": float(own_mask.mean()),
                "dolp_mae": float(np.abs(pred_dolp - gt_dolp).mean()),
                "dolp_psnr": float(peak_signal_noise_ratio(gt_dolp, pred_dolp, data_range=1.0)),
                "dolp_ssim": float(structural_similarity(gt_dolp, pred_dolp, data_range=1.0)),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pred-dir",
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        required=True,
    )
    parser.add_argument("--dolp-mask-threshold", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--labels-root", type=Path, required=True)
    parser.add_argument("--full-reference-dir", type=Path, required=True)
    args = parser.parse_args()
    configure_references(args.labels_root, args.full_reference_dir)

    pred_dir = Path(args.pred_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prediction filenames carry a trailing content hash the references lack.
    jobs = []
    for path in sorted(pred_dir.glob("*.png")):
        stem = "_".join(path.stem.split("_")[:-1]) + ".png"
        if not (FULL180 / stem).exists():
            stem = path.name
        jobs.append((stem, str(path), args.dolp_mask_threshold))
    expected = {p.name for p in FULL180.glob("*.png")}
    if {j[0] for j in jobs} != expected or len(jobs) != len(expected):
        raise RuntimeError("Prediction set does not match the complete reference set")
    if not jobs:
        raise RuntimeError(f"no predictions in {pred_dir}")
    print(f"{len(jobs)} predictions x {len(REFERENCES)} references", flush=True)

    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=configure_references,
                             initargs=(str(args.labels_root), str(args.full_reference_dir))) as pool:
        for done, batch in enumerate(pool.map(score_one, jobs, chunksize=2), start=1):
            rows.extend(batch)
            if done % 25 == 0:
                print(f"  {done}/{len(jobs)}", flush=True)

    fields = list(rows[0])
    with (output_dir / "per_image.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for name, gt_dir in REFERENCES:
        subset = [row for row in rows if row["reference"] == name]
        entry = {
            "reference": name,
            "gt_dir": str(gt_dir),
            "common_mask_dir": str(ODD90),
            "count": len(subset),
        }
        for key in fields:
            if key not in {"reference", "filename"}:
                entry[key] = float(np.nanmean([row[key] for row in subset]))
        summary.append(entry)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    header = f"{'N':>7}  {'AoLP(common)':>12}  {'AoLP(own)':>10}  {'AoLP(all)':>9}  {'DoLP MAE':>8}  {'PSNR':>6}  {'SSIM':>6}  {'mask%':>6}"
    print("\n" + header)
    print("-" * len(header))
    for entry in summary:
        print(
            f"{entry['reference']:>7}  {entry['aolp_masked_common_deg']:>12.2f}  "
            f"{entry['aolp_masked_own_deg']:>10.2f}  {entry['aolp_mae_deg']:>9.2f}  "
            f"{entry['dolp_mae']:>8.4f}  {entry['dolp_psnr']:>6.2f}  "
            f"{entry['dolp_ssim']:>6.4f}  {100*entry['own_mask_fraction']:>5.1f}%"
        )
    print(f"\nwrote {output_dir}/summary.json")


if __name__ == "__main__":
    main()
