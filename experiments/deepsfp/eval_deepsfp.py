"""Evaluate a frozen DeepSfP model with measured or generated polarization."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from deepsfp_model import build_deepsfp_model, count_parameters
from sfp_common import (
    DEFAULT_DATA_ROOT,
    analytic_normal_priors,
    analyzers_from_stokes,
    angular_error_deg,
    load_mat_sample,
    load_qu_artifact,
    read_split,
    sample_id,
    stokes_from_analyzers,
    summarize_errors,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--refractive-index", type=float, default=1.5)
    parser.add_argument("--tiling", choices=("official", "single"), default="official")
    parser.add_argument("--patch-batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save-normals", action="store_true")
    return parser.parse_args()


def patchify(tensor: torch.Tensor, patch_size: int) -> torch.Tensor:
    _, channels, height, width = tensor.shape
    if height % patch_size or width % patch_size:
        raise ValueError(f"Image {(height, width)} not divisible by patch {patch_size}")
    patches = tensor.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    return (
        patches.permute(0, 2, 3, 1, 4, 5)
        .reshape(-1, channels, patch_size, patch_size)
        .contiguous()
    )


def unpatchify(patches: torch.Tensor, height: int, width: int) -> torch.Tensor:
    patch_size = patches.shape[-1]
    rows, columns = height // patch_size, width // patch_size
    channels = patches.shape[1]
    return (
        patches.reshape(1, rows, columns, channels, patch_size, patch_size)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(1, channels, height, width)
        .contiguous()
    )


@torch.inference_mode()
def official_tiled_inference(
    model,
    polar: torch.Tensor,
    prior: torch.Tensor,
    patch_batch_size: int,
) -> torch.Tensor:
    """Exact 32-roll, non-overlapping 256-patch averaging from official code."""
    height, width = polar.shape[-2:]
    if height != width or height % 256:
        raise ValueError(f"Official DeepSfP testing expects square /256 input, got {(height, width)}")
    predictions = []
    for roll in range(0, 256, 8):
        polar_patches = patchify(torch.roll(polar, (roll, roll), dims=(2, 3)), 256)
        prior_patches = patchify(torch.roll(prior, (roll, roll), dims=(2, 3)), 256)
        predicted_patches = []
        for offset in range(0, polar_patches.shape[0], patch_batch_size):
            predicted_patches.append(
                model(
                    polar_patches[offset : offset + patch_batch_size],
                    prior_patches[offset : offset + patch_batch_size],
                ).float()
            )
        combined = unpatchify(torch.cat(predicted_patches, dim=0), height, width)
        predictions.append(torch.roll(combined, (-roll, -roll), dims=(2, 3)))
    return torch.stack(predictions).mean(dim=0)


def extended_summary(errors: np.ndarray) -> dict[str, float | int]:
    summary = summarize_errors(errors)
    summary.update(
        {
            "within_10_pct": float(np.mean(errors < 10.0) * 100.0),
            "within_20_pct": float(np.mean(errors < 20.0) * 100.0),
        }
    )
    return summary


def save_normal_preview(path: Path, normal: np.ndarray, mask: np.ndarray) -> None:
    visual = np.clip((normal + 1.0) * 0.5, 0.0, 1.0)
    visual = np.where(mask[..., None], visual, 0.0)
    bgr = cv2.cvtColor(np.rint(visual * 65535.0).astype(np.uint16), cv2.COLOR_RGB2BGR)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), bgr):
        raise OSError(path)


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_deepsfp_model(state).to(args.device).eval()
    relatives = read_split(args.data_root, args.split)
    if args.limit:
        relatives = relatives[: args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pooled_errors = []
    rows = []
    start = time.time()
    for index, relative in enumerate(relatives, start=1):
        item_id = sample_id(relative)
        sample = load_mat_sample(args.data_root, relative)
        measured_images = sample["images"]
        mask = sample["mask"]
        target = sample["normals_gt"]
        i_un, q_measured, u_measured = stokes_from_analyzers(measured_images)
        q, u = load_qu_artifact(args.source_root, item_id)
        if q.shape != mask.shape:
            raise ValueError(f"{item_id}: source q/u shape {q.shape}, expected {mask.shape}")

        if args.source_name == "measured":
            polar_numpy = measured_images
        else:
            polar_numpy = analyzers_from_stokes(i_un, q, u)
        prior_numpy = analytic_normal_priors(
            q, u, refractive_index=args.refractive_index
        )
        mask_float = mask.astype(np.float32)[..., None]
        polar = torch.from_numpy((polar_numpy * mask_float).transpose(2, 0, 1)).unsqueeze(0)
        prior = torch.from_numpy((prior_numpy * mask_float).transpose(2, 0, 1)).unsqueeze(0)
        polar = polar.to(args.device)
        prior = prior.to(args.device)

        with torch.inference_mode():
            if args.tiling == "official":
                predicted = official_tiled_inference(
                    model, polar, prior, args.patch_batch_size
                )
            else:
                predicted = model(polar, prior)
            predicted = F.normalize(predicted.float(), p=2.0, dim=1)
        predicted_numpy = predicted[0].permute(1, 2, 0).cpu().numpy()
        errors = angular_error_deg(predicted_numpy, target)[mask]
        pooled_errors.append(errors)
        row_summary = extended_summary(errors)
        row = {"id": item_id, "relative_mat": relative, **row_summary}
        rows.append(row)
        if args.save_normals:
            save_normal_preview(
                args.output_dir / "normal_png" / f"{item_id}.png", predicted_numpy, mask
            )
        print(
            f"[{index:02d}/{len(relatives):02d}] {item_id:<38} "
            f"mean={row_summary['mean_deg']:.2f} median={row_summary['median_deg']:.2f}",
            flush=True,
        )

    pooled = np.concatenate(pooled_errors)
    summary = extended_summary(pooled)
    summary.update(
        {
            "macro_image_mean_deg": float(np.mean([row["mean_deg"] for row in rows])),
            "source": args.source_name,
            "source_root": str(args.source_root.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_epoch": int(state.get("epoch", -1)),
            "parameters": count_parameters(model),
            "split": args.split,
            "objects": len(rows),
            "tiling": args.tiling,
            "elapsed_seconds": time.time() - start,
        }
    )
    write_json(args.output_dir / "summary.json", summary)
    with (args.output_dir / "per_image.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = (
        f"DeepSfP frozen evaluation | source={args.source_name} | n={len(rows)}\n"
        f"mean={summary['mean_deg']:.2f} deg | median={summary['median_deg']:.2f} deg | "
        f"RMSE={summary['rmse_deg']:.2f} deg | macro={summary['macro_image_mean_deg']:.2f} deg\n"
        f"<=10={summary['within_10_pct']:.1f}% | <=20={summary['within_20_pct']:.1f}% | "
        f"<=30={summary['within_30_pct']:.1f}% | "
        f"<=11.25={summary['within_11_25_pct']:.1f}% | "
        f"<=22.5={summary['within_22_5_pct']:.1f}%\n"
    )
    (args.output_dir / "summary.txt").write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
