#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exact PolarAnything-compatible metrics")
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dolp-mask-threshold", type=float, default=0.05)
    parser.add_argument("--tag", default="D3-SD2.1")
    parser.add_argument(
        "--allow-partial", action="store_true",
        help="Explicitly allow scoring only common filenames; default requires the full target set.",
    )
    parser.add_argument(
        "--allow-size-mismatch-resize",
        action="store_true",
        help=(
            "Resize predictions to ground-truth size instead of failing. "
            "Disabled by default so native-resolution evaluation is strict."
        ),
    )
    return parser.parse_args()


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


def main() -> None:
    args = parse_args()
    gt_dir = Path(args.gt_dir)
    pred_dir = Path(args.pred_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target_names = {path.name for path in gt_dir.glob("*.png")}
    prediction_names = {path.name for path in pred_dir.glob("*.png")}
    missing = sorted(target_names - prediction_names)
    if missing and not args.allow_partial:
        raise RuntimeError(
            f"Missing predictions for {len(missing)} target images: {missing[:5]}. "
            "Refusing to report a partial benchmark."
        )
    filenames = sorted(target_names & prediction_names)
    if not filenames:
        raise RuntimeError("No common PNG files between ground truth and predictions")

    rows = []
    for filename in filenames:
        target = read_encoded(gt_dir / filename)
        prediction = read_encoded(pred_dir / filename)
        if prediction.shape[:2] != target.shape[:2]:
            if not args.allow_size_mismatch_resize:
                raise ValueError(
                    f"{filename}: prediction size {prediction.shape[:2]} does not "
                    f"match ground-truth size {target.shape[:2]}; refusing to resize"
                )
            prediction = cv2.resize(
                prediction,
                (target.shape[1], target.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        target_aolp, target_dolp = decode(target)
        pred_aolp, pred_dolp = decode(prediction)
        error = angular_error_deg(target_aolp, pred_aolp)
        mask = target_dolp > args.dolp_mask_threshold
        rows.append(
            {
                "filename": filename,
                "aolp_mae_deg": float(error.mean()),
                "aolp_masked_deg": float(error[mask].mean()) if mask.any() else float("nan"),
                "mask_fraction": float(mask.mean()),
                "dolp_mae": float(np.abs(pred_dolp - target_dolp).mean()),
                "dolp_psnr": float(
                    peak_signal_noise_ratio(target_dolp, pred_dolp, data_range=1.0)
                ),
                "dolp_ssim": float(
                    structural_similarity(target_dolp, pred_dolp, data_range=1.0)
                ),
            }
        )

    summary = {
        "tag": args.tag,
        "count": len(rows),
        "dolp_mask_threshold": args.dolp_mask_threshold,
        "target_count": len(target_names),
        "missing_prediction_count": len(missing),
        "partial_evaluation": bool(missing),
    }
    for key in rows[0]:
        if key != "filename":
            summary[key] = float(np.nanmean([row[key] for row in rows]))

    with (output_dir / "per_image.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    text = (
        f"[{args.tag}] n={summary['count']}  AoLP MAE={summary['aolp_mae_deg']:.2f} deg "
        f"(masked>{args.dolp_mask_threshold:g}: {summary['aolp_masked_deg']:.2f} deg "
        f"on {100*summary['mask_fraction']:.1f}% px)  |  "
        f"DoLP MAE={summary['dolp_mae']:.4f}  PSNR={summary['dolp_psnr']:.2f} dB  "
        f"SSIM={summary['dolp_ssim']:.4f}"
    )
    (output_dir / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
