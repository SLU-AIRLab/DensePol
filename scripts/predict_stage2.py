#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `import densepol` works


import cv2
import numpy as np
import torch
import torch.nn.functional as F

from densepol.stage2.model import build_cascade_refiner, project_model_encoding
from predict_stage1 import read_rgb, save_encoded, tile_starts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Native inference for a cached cascade refiner")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--rgb-dir", required=True)
    parser.add_argument("--coarse-dir", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=["resize", "tile"], default="tile")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=256)
    parser.add_argument(
        "--tile-blend",
        choices=["hann", "uniform"],
        default="hann",
        help="Weight overlapping tile predictions with a Hann window or equally.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mixed-limit", action="store_true")
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def read_encoded(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel encoded image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    scale = 255.0 if image.dtype == np.uint8 else 65535.0
    tensor = torch.from_numpy(image.astype(np.float32) / scale).permute(2, 0, 1)
    return tensor.contiguous() * 2.0 - 1.0


@torch.inference_mode()
def predict_tile(model, rgb, coarse, size, overlap, device, autocast, tile_blend="hann"):
    _, height, width = rgb.shape
    pad_bottom, pad_right = max(size - height, 0), max(size - width, 0)
    if pad_bottom or pad_right:
        pad_mode = "reflect" if pad_bottom < height and pad_right < width else "replicate"
        rgb = F.pad(rgb[None], (0, pad_right, 0, pad_bottom), mode=pad_mode)[0]
        coarse = F.pad(coarse[None], (0, pad_right, 0, pad_bottom), mode=pad_mode)[0]
    if tile_blend == "hann":
        window_1d = torch.hann_window(size, periodic=False).clamp_min(1e-3)
        window = torch.outer(window_1d, window_1d)[None]
    elif tile_blend == "uniform":
        window = torch.ones(1, size, size)
    else:
        raise ValueError(f"Unknown tile_blend={tile_blend!r}")
    accumulator = torch.zeros(3, *rgb.shape[-2:])
    weights = torch.zeros(1, *rgb.shape[-2:])
    for top in tile_starts(rgb.shape[-2], size, overlap):
        for left in tile_starts(rgb.shape[-1], size, overlap):
            rgb_tile = rgb[:, top : top + size, left : left + size][None].to(device)
            coarse_tile = coarse[:, top : top + size, left : left + size][None].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                value = model(rgb_tile, coarse_tile)[0].float().cpu()
            accumulator[:, top : top + size, left : left + size] += value * window
            weights[:, top : top + size, left : left + size] += window
    return (accumulator / weights.clamp_min(1e-6))[:, :height, :width]


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    if checkpoint.get("format") != "densepol_cached_cascade_v1":
        raise ValueError(f"Unsupported checkpoint: {checkpoint.get('format')}")
    if len(args.coarse_dir) != checkpoint["num_coarse"]:
        raise ValueError(
            f"Checkpoint expects {checkpoint['num_coarse']} coarse inputs in order "
            f"{checkpoint.get('coarse_labels')}; received {len(args.coarse_dir)}"
        )
    device = torch.device("cuda")
    model = build_cascade_refiner(
        checkpoint.get("architecture", "unet"),
        checkpoint["num_coarse"],
        checkpoint["base_index"],
        checkpoint["base_channels"],
        checkpoint["residual_scale"],
        checkpoint.get("gated", False),
        checkpoint.get("local_blocks", 8),
        checkpoint.get("refine_components", "both"),
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.to(device).eval()
    rgb_dir = Path(args.rgb_dir)
    coarse_dirs = [Path(path) for path in args.coarse_dir]
    output_dir = Path(args.output_dir)
    name_sets = [{path.name for path in rgb_dir.glob("*.png")}]
    name_sets.extend({path.name for path in directory.glob("*.png")} for directory in coarse_dirs)
    filenames = sorted(set.intersection(*name_sets))
    if args.limit > 0:
        if args.mixed_limit:
            cleaned = [name for name in filenames if name.startswith("cleaned_")]
            other = [name for name in filenames if not name.startswith("cleaned_")]
            first = min(args.limit // 2, len(cleaned))
            second = min(args.limit - first, len(other))
            filenames = sorted(cleaned[:first] + other[:second])
        else:
            filenames = filenames[: args.limit]
    if not filenames:
        raise RuntimeError("No common RGB/coarse filenames")
    autocast = args.precision == "bf16"
    for index, filename in enumerate(filenames, 1):
        output_path = output_dir / filename
        if args.skip_existing and output_path.is_file():
            source = cv2.imread(str(rgb_dir / filename), cv2.IMREAD_UNCHANGED)
            cached = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
            if source is not None and cached is not None and source.shape[:2] == cached.shape[:2]:
                print(f"[{index}/{len(filenames)}] cached {filename}", flush=True)
                continue
        rgb = read_rgb(rgb_dir / filename)
        sources = [read_encoded(directory / filename) for directory in coarse_dirs]
        shapes = {rgb.shape[-2:], *[value.shape[-2:] for value in sources]}
        if len(shapes) != 1:
            raise ValueError(f"{filename}: native input shape mismatch: {sorted(shapes)}")
        coarse = torch.cat(sources, dim=0)
        original = rgb.shape[-2:]
        if args.mode == "resize":
            rgb_input = F.interpolate(
                rgb[None], (args.resolution, args.resolution), mode="bilinear", align_corners=False
            ).to(device)
            coarse_input = F.interpolate(
                coarse[None], (args.resolution, args.resolution), mode="bilinear", align_corners=False
            ).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                prediction = model(rgb_input, coarse_input).float()
            prediction = F.interpolate(
                prediction, original, mode="bilinear", align_corners=False
            )[0].cpu()
        else:
            prediction = predict_tile(
                model,
                rgb,
                coarse,
                args.resolution,
                args.overlap,
                device,
                autocast,
                args.tile_blend,
            )
        prediction = project_model_encoding(prediction[None])[0]
        save_encoded((prediction + 1.0) * 0.5, output_path)
        print(f"[{index}/{len(filenames)}] {filename}", flush=True)


if __name__ == "__main__":
    main()
