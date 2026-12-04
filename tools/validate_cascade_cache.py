#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify exact native alignment of a coarse cache")
    parser.add_argument("--rgb-dir", required=True)
    parser.add_argument("--coarse-dir", required=True)
    parser.add_argument("--expected", type=int, default=0)
    args = parser.parse_args()
    rgb_dir, coarse_dir = Path(args.rgb_dir), Path(args.coarse_dir)
    rgb_names = {path.name for path in rgb_dir.glob("*.png")}
    coarse_names = {path.name for path in coarse_dir.glob("*.png")}
    if rgb_names != coarse_names:
        missing = sorted(rgb_names - coarse_names)[:10]
        extra = sorted(coarse_names - rgb_names)[:10]
        raise RuntimeError(f"Cache filename mismatch: missing={missing}, extra={extra}")
    if args.expected and len(rgb_names) != args.expected:
        raise RuntimeError(f"Expected {args.expected} images, found {len(rgb_names)}")
    for index, filename in enumerate(sorted(rgb_names), 1):
        rgb = cv2.imread(str(rgb_dir / filename), cv2.IMREAD_UNCHANGED)
        coarse = cv2.imread(str(coarse_dir / filename), cv2.IMREAD_UNCHANGED)
        if rgb is None or coarse is None:
            raise RuntimeError(f"Unreadable pair: {filename}")
        if rgb.shape[:2] != coarse.shape[:2]:
            raise RuntimeError(f"{filename}: RGB={rgb.shape[:2]} coarse={coarse.shape[:2]}")
        if coarse.ndim != 3 or coarse.shape[2] != 3:
            raise RuntimeError(f"{filename}: invalid coarse shape {coarse.shape}")
        if index % 250 == 0:
            print(f"checked {index}/{len(rgb_names)}", flush=True)
    print(f"Cache OK: {len(rgb_names)} exact-size three-channel predictions in {coarse_dir}")


if __name__ == "__main__":
    main()
