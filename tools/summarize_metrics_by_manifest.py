#!/usr/bin/env python3
"""Summarize an evaluation's per-image metrics by manifest acquisition origin."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-image", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    per_image_path = Path(args.per_image)
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)

    with manifest_path.open(newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    origin_by_name = {
        row["dst_name"]: row["origin"]
        for row in manifest_rows
        if row["logical_split"] == args.split
    }
    if not origin_by_name:
        raise RuntimeError(
            f"No manifest rows for split={args.split!r}: {manifest_path}"
        )

    with per_image_path.open(newline="") as handle:
        metric_rows = list(csv.DictReader(handle))
    if not metric_rows:
        raise RuntimeError(f"No metric rows: {per_image_path}")

    metric_names = [name for name in metric_rows[0] if name != "filename"]
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    missing = []
    for row in metric_rows:
        origin = origin_by_name.get(row["filename"])
        if origin is None:
            missing.append(row["filename"])
            continue
        grouped[origin].append(row)
    if missing:
        raise KeyError(
            f"{len(missing)} evaluated filenames are absent from the manifest: "
            f"{missing[:5]}"
        )

    summaries: dict[str, dict[str, float | int]] = {}
    for origin, rows in sorted(grouped.items()):
        summary: dict[str, float | int] = {"count": len(rows)}
        for metric in metric_names:
            values = np.asarray([float(row[metric]) for row in rows], dtype=np.float64)
            summary[metric] = float(np.nanmean(values))
        summaries[origin] = summary

    result = {
        "split": args.split,
        "manifest": str(manifest_path),
        "evaluated_count": len(metric_rows),
        "origins": summaries,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics_by_origin.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )

    lines = [
        (
            "origin          n  masked_AoLP  DoLP_MAE   PSNR    SSIM  "
            "mask_fraction"
        )
    ]
    for origin, summary in summaries.items():
        lines.append(
            f"{origin:<12} {summary['count']:>3}  "
            f"{summary['aolp_masked_deg']:>11.3f}  "
            f"{summary['dolp_mae']:>8.5f}  "
            f"{summary['dolp_psnr']:>6.2f}  "
            f"{summary['dolp_ssim']:>6.4f}  "
            f"{summary['mask_fraction']:>13.4f}"
        )
    text = "\n".join(lines) + "\n"
    (output_dir / "summary_by_origin.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
