#!/usr/bin/env python3
"""Score DensePol or GenPolar under the paper's 256x256 Stokes protocol.

Ground truth is the released green-channel encoded polarization PNG. GenPolar's
RGB Stokes prediction is reduced to its green channel and converted to the same
DoLP/cos(2 AoLP)/sin(2 AoLP) representation before bilinear resizing. Metrics
match ``rgb2pol_benchmark.metrics.StokesMetrics``: per-image S1/S2 PSNR and
SSIM, their averages, DoLP metrics, and circular AoLP MAE at GT DoLP >= 0.05.
All integer images use their declared 8/16-bit range rather than per-image max
normalization.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

GREEN = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--prepared-manifest", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument(
        "--format",
        choices=("densepol", "genpolar", "genpolar_qu"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--mask-threshold", type=float, default=0.05)
    return parser.parse_args()


def load_encoded_png(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(f"Expected encoded three-channel PNG: {path}")
    scale = 65535.0 if image.dtype == np.uint16 else 255.0
    return cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32) / scale


def genpolar_encoded(path: Path):
    with np.load(path) as data:
        s0, s1, s2 = (
            np.asarray(data[key], dtype=np.float32)[..., GREEN]
            for key in ("s0", "s1", "s2")
        )
    magnitude = np.hypot(s1, s2)
    dolp = np.clip(magnitude / np.maximum(s0, 1e-6), 0.0, 1.0)
    cosine = s1 / np.maximum(magnitude, 1e-8)
    sine = s2 / np.maximum(magnitude, 1e-8)
    return np.stack([dolp, (cosine + 1.0) / 2.0, (sine + 1.0) / 2.0], axis=-1)


def genpolar_qu(path: Path, size: int):
    """Load normalized-Stokes output as direct q/u without DoLP projection."""
    with np.load(path) as data:
        representation = str(data.get("target_representation", ""))
        if representation != "normalized_stokes":
            raise ValueError(
                f"Expected normalized_stokes prediction, got {representation!r}: {path}"
            )
        q, u = (
            np.asarray(data[key], dtype=np.float32)[..., GREEN]
            for key in ("s1", "s2")
        )
    prediction = np.stack(
        [np.clip(q, -1.0, 1.0), np.clip(u, -1.0, 1.0)], axis=-1
    )
    prediction = cv2.resize(
        prediction, (size, size), interpolation=cv2.INTER_LINEAR
    )
    return prediction[..., 0], prediction[..., 1]


def encoded_to_stokes(encoded: np.ndarray, size: int):
    encoded = cv2.resize(encoded, (size, size), interpolation=cv2.INTER_LINEAR)
    dolp = np.clip(encoded[..., 0], 0.0, 1.0)
    cosine = 2.0 * encoded[..., 1] - 1.0
    sine = 2.0 * encoded[..., 2] - 1.0
    return dolp * cosine, dolp * sine


def psnr01(prediction: np.ndarray, target: np.ndarray):
    mse = float(np.mean((prediction - target) ** 2))
    return float(-10.0 * np.log10(max(mse, 1e-12)))


def score(prediction, target, threshold: float):
    ps1, ps2 = prediction
    gs1, gs2 = target
    row = {}
    for pred, gt, label in ((ps1, gs1, "s1"), (ps2, gs2, "s2")):
        pred01, gt01 = (pred + 1.0) / 2.0, (gt + 1.0) / 2.0
        row[f"{label}_psnr"] = psnr01(pred01, gt01)
        row[f"{label}_ssim"] = float(
            structural_similarity(gt01, pred01, data_range=1.0)
        )
    pred_dolp = np.hypot(ps1, ps2)
    gt_dolp = np.hypot(gs1, gs2)
    row["dolp_mae"] = float(np.abs(pred_dolp - gt_dolp).mean())
    row["dolp_psnr"] = psnr01(np.clip(pred_dolp, 0, 1), np.clip(gt_dolp, 0, 1))
    row["dolp_ssim"] = float(structural_similarity(
        np.clip(gt_dolp, 0, 1), np.clip(pred_dolp, 0, 1), data_range=1.0
    ))
    pred_aolp = 0.5 * np.arctan2(ps2, ps1)
    gt_aolp = 0.5 * np.arctan2(gs2, gs1)
    delta = 2.0 * (pred_aolp - gt_aolp)
    angular = 0.5 * np.abs(np.arctan2(np.sin(delta), np.cos(delta)))
    observable = gt_dolp >= threshold
    if not observable.any():
        raise RuntimeError("Empty AoLP observability mask")
    row["aolp_mae_deg"] = float(np.degrees(angular[observable]).mean())
    row["avg_psnr"] = (row["s1_psnr"] + row["s2_psnr"]) / 2.0
    row["avg_ssim"] = (row["s1_ssim"] + row["s2_ssim"]) / 2.0
    return row


def prediction_names(root: Path, fmt: str):
    if fmt in {"genpolar", "genpolar_qu"}:
        return {path.parent.name for path in root.glob("*/polarization.npz")}
    return {path.stem for path in root.glob("*.png")}


def main() -> None:
    args = parse_args()
    with args.prepared_manifest.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    expected = {record["name"] for record in records}
    actual = prediction_names(args.pred_dir, args.format)
    if expected != actual:
        raise RuntimeError(
            f"Prediction set mismatch: missing={sorted(expected-actual)[:10]} "
            f"extra={sorted(actual-expected)[:10]}"
        )

    rows = []
    for record in records:
        name = record["name"]
        target_name = Path(record["relative_source"]).with_suffix(".png").name
        target = encoded_to_stokes(load_encoded_png(args.target_dir / target_name), args.size)
        if args.format == "genpolar":
            encoded = genpolar_encoded(args.pred_dir / name / "polarization.npz")
            prediction = encoded_to_stokes(encoded, args.size)
        elif args.format == "genpolar_qu":
            prediction = genpolar_qu(
                args.pred_dir / name / "polarization.npz", args.size
            )
        else:
            encoded = load_encoded_png(args.pred_dir / f"{name}.png")
            prediction = encoded_to_stokes(encoded, args.size)
        rows.append({"name": name, **score(prediction, target, args.mask_threshold)})

    keys = tuple(key for key in rows[0] if key != "name")
    summary = {
        "protocol": "rgb2pol_stokes_256_green_common_v1",
        "target": "released green-channel encoded polarization PNG",
        "format": args.format,
        "aggregation": "macro mean over images",
        "count": len(rows),
        "size": args.size,
        "mask_threshold": args.mask_threshold,
        "prediction_dir": str(args.pred_dir.resolve()),
        **{key: float(np.mean([float(row[key]) for row in rows])) for key in keys},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "per_image.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
