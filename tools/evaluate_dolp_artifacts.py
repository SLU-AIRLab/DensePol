#!/usr/bin/env python3
"""Measure low-frequency DoLP fidelity and refiner-introduced grid energy."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--window", type=int, default=9)
    parser.add_argument("--edge-scale", type=float, default=0.02)
    parser.add_argument("--expected", type=int, default=0)
    parser.add_argument("--tag", default="DoLP artifact audit")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--split", default="val")
    return parser.parse_args()


def read_dolp(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected three-channel encoded image: {path}")
    scale = 255.0 if image.dtype == np.uint8 else 65535.0
    return image[..., 2].astype(np.float32) / scale


def blur(value: np.ndarray, window: int) -> np.ndarray:
    return cv2.boxFilter(
        value,
        ddepth=-1,
        ksize=(window, window),
        normalize=True,
        borderType=cv2.BORDER_REFLECT_101,
    )


def phase_spread(value: np.ndarray) -> float:
    means = [
        float(value[row::2, column::2].mean())
        for row in range(2)
        for column in range(2)
    ]
    return max(means) - min(means)


def main() -> None:
    args = parse_args()
    if args.window < 1 or args.window % 2 == 0:
        raise ValueError("window must be a positive odd integer")
    if args.edge_scale <= 0:
        raise ValueError("edge-scale must be positive")
    gt_dir = Path(args.gt_dir)
    pred_dir = Path(args.pred_dir)
    base_dir = Path(args.base_dir)
    name_sets = [
        {path.name for path in directory.glob("*.png")}
        for directory in (gt_dir, pred_dir, base_dir)
    ]
    filenames = sorted(set.intersection(*name_sets))
    if not filenames:
        raise RuntimeError("No common PNGs in GT, prediction, and base directories")
    if args.expected and len(filenames) != args.expected:
        raise RuntimeError(
            f"Expected {args.expected} common images, found {len(filenames)}"
        )

    rows = []
    for filename in filenames:
        target = read_dolp(gt_dir / filename)
        prediction = read_dolp(pred_dir / filename)
        base = read_dolp(base_dir / filename)
        if target.shape != prediction.shape or target.shape != base.shape:
            raise ValueError(
                f"{filename}: shape mismatch GT={target.shape}, "
                f"prediction={prediction.shape}, base={base.shape}"
            )
        target_low = blur(target, args.window)
        prediction_low = blur(prediction, args.window)
        correction = prediction - base
        correction_high = correction - blur(correction, args.window)
        gradient_x = np.pad(
            np.abs(np.diff(target_low, axis=1)), ((0, 0), (0, 1)), mode="edge"
        )
        gradient_y = np.pad(
            np.abs(np.diff(target_low, axis=0)), ((0, 1), (0, 0)), mode="edge"
        )
        smooth_weight = np.exp(
            -(gradient_x + gradient_y) / float(args.edge_scale)
        )
        rows.append(
            {
                "filename": filename,
                "dolp_mae": float(np.abs(prediction - target).mean()),
                "lowpass_dolp_mae": float(
                    np.abs(prediction_low - target_low).mean()
                ),
                "smooth_correction_highfreq": float(
                    (np.abs(correction_high) * smooth_weight).sum()
                    / max(float(smooth_weight.sum()), 1.0)
                ),
                "prediction_phase_spread": phase_spread(prediction),
                "target_phase_spread": phase_spread(target),
                "base_phase_spread": phase_spread(base),
            }
        )

    summary = {"tag": args.tag, "count": len(rows), "window": args.window}
    for key in rows[0]:
        if key != "filename":
            summary[key] = float(np.mean([row[key] for row in rows]))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "per_image.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    text = (
        f"[{args.tag}] n={summary['count']} raw_MAE={summary['dolp_mae']:.6f} "
        f"lowpass_MAE={summary['lowpass_dolp_mae']:.6f} "
        f"smooth_correction_HF={summary['smooth_correction_highfreq']:.6f} "
        f"phase_spread={summary['prediction_phase_spread']:.6f}"
    )
    (output_dir / "summary.txt").write_text(text + "\n")
    print(text)

    if args.manifest:
        with Path(args.manifest).open(newline="") as handle:
            manifest_rows = list(csv.DictReader(handle))
        origin_by_name = {
            row["dst_name"]: row["origin"]
            for row in manifest_rows
            if row["logical_split"] == args.split
        }
        grouped: dict[str, list[dict[str, str | float]]] = defaultdict(list)
        for row in rows:
            if row["filename"] not in origin_by_name:
                raise KeyError(f"{row['filename']} is absent from {args.manifest}")
            grouped[origin_by_name[row["filename"]]].append(row)
        origin_summary = {}
        for origin, origin_rows in sorted(grouped.items()):
            values = {"count": len(origin_rows)}
            for key in rows[0]:
                if key != "filename":
                    values[key] = float(
                        np.mean([float(row[key]) for row in origin_rows])
                    )
            origin_summary[origin] = values
        (output_dir / "metrics_by_origin.json").write_text(
            json.dumps(
                {
                    "manifest": args.manifest,
                    "split": args.split,
                    "origins": origin_summary,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        lines = [
            "origin          n  raw_MAE  lowpass_MAE  smooth_corr_HF  phase_spread"
        ]
        for origin, values in origin_summary.items():
            lines.append(
                f"{origin:<12} {values['count']:>3}  "
                f"{values['dolp_mae']:.6f}  "
                f"{values['lowpass_dolp_mae']:.6f}     "
                f"{values['smooth_correction_highfreq']:.6f}       "
                f"{values['prediction_phase_spread']:.6f}"
            )
        origin_text = "\n".join(lines) + "\n"
        (output_dir / "summary_by_origin.txt").write_text(origin_text)
        print(origin_text, end="")


if __name__ == "__main__":
    main()
