#!/usr/bin/env python3
"""Fuse AoLP channels from one encoded prediction with DoLP from another."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aolp-dir", required=True)
    parser.add_argument("--dolp-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def read(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected three-channel encoded image: {path}")
    return image


def main() -> None:
    args = parse_args()
    aolp_dir = Path(args.aolp_dir)
    dolp_dir = Path(args.dolp_dir)
    output_dir = Path(args.output_dir)
    filenames = sorted(
        {path.name for path in aolp_dir.glob("*.png")}
        & {path.name for path in dolp_dir.glob("*.png")}
    )
    if not filenames:
        raise RuntimeError("No common encoded PNG predictions to fuse")

    output_dir.mkdir(parents=True, exist_ok=True)
    for index, filename in enumerate(filenames, 1):
        output_path = output_dir / filename
        if args.skip_existing and output_path.is_file():
            print(f"[{index}/{len(filenames)}] cached {filename}", flush=True)
            continue
        angle = read(aolp_dir / filename)
        dolp = read(dolp_dir / filename)
        if angle.shape != dolp.shape or angle.dtype != dolp.dtype:
            raise ValueError(
                f"{filename}: AoLP {angle.shape}/{angle.dtype} and DoLP "
                f"{dolp.shape}/{dolp.dtype} do not match"
            )
        # Disk BGR channels are sin(2*AoLP), cos(2*AoLP), and DoLP.
        fused = angle.copy()
        fused[..., 2] = dolp[..., 2]
        if not cv2.imwrite(str(output_path), fused):
            raise OSError(f"Failed to write {output_path}")
        print(f"[{index}/{len(filenames)}] {filename}", flush=True)


if __name__ == "__main__":
    main()
