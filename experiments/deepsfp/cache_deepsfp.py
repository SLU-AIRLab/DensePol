"""Build reusable, official-preprocessed DeepSfP training tensors and crop indices."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from sfp_common import (
    DEFAULT_DATA_ROOT,
    analytic_normal_priors,
    load_mat_sample,
    read_split,
    sample_id,
    stokes_from_analyzers,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path("outputs/deepsfp_cache"),
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--foreground-ratio", type=float, default=0.4)
    parser.add_argument("--refractive-index", type=float, default=1.5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def valid_crop_coordinates(
    mask: np.ndarray, crop_size: int, foreground_ratio: float
) -> np.ndarray:
    """Enumerate official-style valid top-left crop coordinates using an integral image."""
    height, width = mask.shape
    if height < crop_size or width < crop_size:
        raise ValueError(f"Mask {mask.shape} is smaller than crop {crop_size}")
    integral = cv2.integral(mask.astype(np.uint8), sdepth=cv2.CV_32S)
    sums = (
        integral[crop_size:, crop_size:]
        - integral[:-crop_size, crop_size:]
        - integral[crop_size:, :-crop_size]
        + integral[:-crop_size, :-crop_size]
    )
    valid = np.argwhere(sums >= foreground_ratio * crop_size * crop_size)
    if valid.size == 0:
        best = np.unravel_index(int(np.argmax(sums)), sums.shape)
        valid = np.asarray([best], dtype=np.int64)
    maximum = max(height, width)
    dtype = np.int16 if maximum < np.iinfo(np.int16).max else np.int32
    return valid.astype(dtype)


def main() -> None:
    args = parse_args()
    relatives = read_split(args.data_root, args.split)
    if args.limit:
        relatives = relatives[: args.limit]
    split_dir = args.cache_root / args.split
    split_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    start = time.time()

    for index, relative in enumerate(relatives, start=1):
        item_id = sample_id(relative)
        destination = split_dir / f"{item_id}.pt"
        if destination.is_file() and not args.overwrite:
            payload = torch.load(destination, map_location="cpu", mmap=True, weights_only=True)
            rows.append(
                {
                    "id": item_id,
                    "relative_mat": relative,
                    "cache_path": str(destination.resolve()),
                    "valid_crops": int(payload["valid_xy"].shape[0]),
                }
            )
            print(f"[cache {index:03d}/{len(relatives):03d}] {item_id}", flush=True)
            continue

        sample = load_mat_sample(args.data_root, relative)
        images = sample["images"]
        mask = sample["mask"]
        normals = sample["normals_gt"]
        _, q, u = stokes_from_analyzers(images)
        priors = analytic_normal_priors(q, u, refractive_index=args.refractive_index)
        valid_xy = valid_crop_coordinates(mask, args.crop_size, args.foreground_ratio)

        mask_float = mask.astype(np.float32)[..., None]
        payload = {
            "polar": torch.from_numpy((images * mask_float).transpose(2, 0, 1).copy()),
            "prior": torch.from_numpy((priors * mask_float).transpose(2, 0, 1).copy()),
            "normal": torch.from_numpy((normals * mask_float).transpose(2, 0, 1).copy()),
            "mask": torch.from_numpy(mask[None, ...].copy()),
            "valid_xy": torch.from_numpy(valid_xy),
        }
        temporary = destination.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(destination)
        rows.append(
            {
                "id": item_id,
                "relative_mat": relative,
                "cache_path": str(destination.resolve()),
                "valid_crops": int(valid_xy.shape[0]),
            }
        )
        print(
            f"[write {index:03d}/{len(relatives):03d}] {item_id} "
            f"valid_crops={valid_xy.shape[0]:,}",
            flush=True,
        )

    manifest = args.cache_root / f"{args.split}_manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    total_bytes = sum(Path(row["cache_path"]).stat().st_size for row in rows)
    write_json(
        args.cache_root / f"{args.split}_cache_summary.json",
        {
            "split": args.split,
            "items": len(rows),
            "cache_bytes": total_bytes,
            "crop_size": args.crop_size,
            "foreground_ratio": args.foreground_ratio,
            "refractive_index": args.refractive_index,
            "precision": "float32 (official)",
            "masking": "polar, priors, and normals zeroed outside foreground (official)",
            "elapsed_seconds": time.time() - start,
        },
    )
    print(
        f"Wrote {manifest}: {len(rows)} items, {total_bytes / 2**30:.2f} GiB, "
        f"{time.time() - start:.1f}s"
    )


if __name__ == "__main__":
    main()
