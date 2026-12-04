#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `import densepol` works

from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from densepol.stage1.model import D3PolarizationPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-step D3 polarization inference")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-model", default="", help="Override checkpoint model path")
    parser.add_argument("--mode", choices=["resize", "tile"], default="resize")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument(
        "--tile-blend",
        choices=["hann", "uniform"],
        default="hann",
        help="Weight overlapping tile predictions with a Hann window or equally.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse an existing prediction when it already matches the input image size.",
    )
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument(
        "--target-representation",
        choices=["auto", "circular", "normalized_stokes"],
        default="auto",
        help="Decode outputs using the representation recorded in the checkpoint.",
    )
    parser.add_argument(
        "--local-files-only", action=argparse.BooleanOptionalAction, default=True
    )
    return parser.parse_args()


def read_rgb(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    elif image.dtype == np.uint16:
        image = image.astype(np.float32) / 65535.0
    else:
        image = np.clip(image.astype(np.float32), 0.0, 1.0)
    return torch.from_numpy(image).permute(2, 0, 1).contiguous() * 2.0 - 1.0


def project_physical_encoding(
    prediction: torch.Tensor,
    target_representation: str = "circular",
) -> torch.Tensor:
    """Return valid RGB01=(DoLP, cos2A encoded, sin2A encoded)."""
    if target_representation not in {"circular", "normalized_stokes"}:
        raise ValueError(
            f"Unknown target_representation={target_representation!r}"
        )
    dolp = ((prediction[0] + 1.0) * 0.5).clamp(0.0, 1.0)
    vector = prediction[1:3]
    vector = vector / torch.linalg.vector_norm(vector, dim=0, keepdim=True).clamp_min(1e-6)
    return torch.stack((dolp, (vector[0] + 1.0) * 0.5, (vector[1] + 1.0) * 0.5))


def save_encoded(rgb01: torch.Tensor, path: Path) -> None:
    array = rgb01.permute(1, 2, 0).float().cpu().numpy()
    array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0)
    array = (np.clip(array, 0.0, 1.0) * 65535.0).round().astype(np.uint16)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR))


def tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    starts = list(range(0, max(length - tile_size, 0) + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


@torch.inference_mode()
def predict_resized(
    model: D3PolarizationPredictor,
    image: torch.Tensor,
    device: torch.device,
    resolution: int,
    use_autocast: bool,
) -> torch.Tensor:
    original_size = image.shape[-2:]
    resized = F.interpolate(
        image[None], size=(resolution, resolution), mode="bilinear", align_corners=False
    ).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
        prediction = model.predict(resized)[0].float()
    return F.interpolate(
        prediction[None], size=original_size, mode="bilinear", align_corners=False
    )[0].cpu()


@torch.inference_mode()
def predict_tiled(
    model: D3PolarizationPredictor,
    image: torch.Tensor,
    device: torch.device,
    tile_size: int,
    overlap: int,
    use_autocast: bool,
    tile_blend: str = "hann",
) -> torch.Tensor:
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must satisfy 0 <= overlap < resolution")
    _, height, width = image.shape
    pad_bottom = max(tile_size - height, 0)
    pad_right = max(tile_size - width, 0)
    if pad_bottom or pad_right:
        pad_mode = "reflect" if pad_bottom < height and pad_right < width else "replicate"
        image = F.pad(image[None], (0, pad_right, 0, pad_bottom), mode=pad_mode)[0]
    padded_height, padded_width = image.shape[-2:]

    if tile_blend == "hann":
        window_1d = torch.hann_window(tile_size, periodic=False).clamp_min(1e-3)
        window = torch.outer(window_1d, window_1d)[None]
    elif tile_blend == "uniform":
        window = torch.ones(1, tile_size, tile_size)
    else:
        raise ValueError(f"Unknown tile_blend={tile_blend!r}")
    accumulator = torch.zeros(3, padded_height, padded_width, dtype=torch.float32)
    weight_sum = torch.zeros(1, padded_height, padded_width, dtype=torch.float32)

    for top in tile_starts(padded_height, tile_size, overlap):
        for left in tile_starts(padded_width, tile_size, overlap):
            tile = image[:, top : top + tile_size, left : left + tile_size][None].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
                prediction = model.predict(tile)[0].float().cpu()
            accumulator[:, top : top + tile_size, left : left + tile_size] += prediction * window
            weight_sum[:, top : top + tile_size, left : left + tile_size] += window
    return (accumulator / weight_sum.clamp_min(1e-6))[:, :height, :width]


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    from densepol.stage1.model import D3PolarizationPredictor
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    if checkpoint.get("format") != "densepol_d3_sd21_v1":
        raise ValueError(f"Unsupported checkpoint format: {checkpoint.get('format')}")
    base_model = args.base_model or checkpoint["base_model"]
    recorded_representation = checkpoint.get(
        "target_representation",
        checkpoint.get("train_args", {}).get("target_representation", "circular"),
    )
    target_representation = (
        recorded_representation
        if args.target_representation == "auto"
        else args.target_representation
    )
    model = D3PolarizationPredictor(
        base_model=base_model,
        prompt_embedding=checkpoint["prompt_embedding"],
        timestep=float(checkpoint["timestep"]),
        prompt=checkpoint.get("prompt", "A polarization parameter map."),
        local_files_only=args.local_files_only,
    )
    model.d3_predictor.load_state_dict(checkpoint["predictor"], strict=True)
    model = model.to(device).eval()
    print(
        f"Loaded step={checkpoint.get('step')} timestep={checkpoint['timestep']:.2f} "
        f"base={base_model} target={target_representation}"
    )

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    filenames = sorted(
        path.name
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if args.limit > 0:
        filenames = filenames[: args.limit]
    if not filenames:
        raise RuntimeError(f"No input images in {input_dir}")

    use_autocast = args.precision == "bf16"
    for index, filename in enumerate(filenames, 1):
        output_path = output_dir / filename
        if args.skip_existing and output_path.is_file():
            cached = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
            source = cv2.imread(str(input_dir / filename), cv2.IMREAD_UNCHANGED)
            if cached is not None and source is not None and cached.shape[:2] == source.shape[:2]:
                print(f"[{index}/{len(filenames)}] cached {filename}", flush=True)
                continue
        image = read_rgb(input_dir / filename)
        if args.mode == "resize":
            prediction = predict_resized(
                model, image, device, args.resolution, use_autocast
            )
        else:
            prediction = predict_tiled(
                model,
                image,
                device,
                args.resolution,
                args.overlap,
                use_autocast,
                args.tile_blend,
            )
        save_encoded(
            project_physical_encoding(prediction, target_representation), output_path
        )
        print(f"[{index}/{len(filenames)}] {filename}", flush=True)
    print(f"Predictions saved to {output_dir}")


if __name__ == "__main__":
    main()
