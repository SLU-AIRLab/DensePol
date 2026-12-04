#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `import densepol` works


import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, WeightedRandomSampler

from densepol.stage2.data import CachedCascadeDataset
from densepol.stage2.losses import (
    dolp_charbonnier_loss,
    dolp_multiscale_gradient_loss,
    dolp_multiscale_l1_loss,
    dolp_ssim_loss,
    no_degradation_loss,
    smooth_region_correction_loss,
)
from densepol.stage2.model import build_cascade_refiner, project_model_encoding
from densepol.stage1.metrics import polarization_losses, polarization_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a cached diffusion cascade refiner")
    parser.add_argument("--data-root", required=True)
    parser.add_argument(
        "--coarse-root", action="append", required=True,
        help="Cache root containing train/ and val/. Repeat for fusion in model input order.",
    )
    parser.add_argument("--coarse-label", action="append", default=[])
    parser.add_argument("--base-index", type=int, default=0)
    parser.add_argument("--variant-name", default="cascade")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--resolution", type=int, default=768)
    parser.add_argument("--crop-mode", choices=["random", "center", "resize"], default="random")
    parser.add_argument("--val-crop-mode", choices=["random", "center", "resize"], default="center")
    parser.add_argument("--horizontal-flip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=16)
    parser.add_argument(
        "--mixed-limit",
        action="store_true",
        help="When limiting data, take half cleaned and half non-cleaned images.",
    )
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--base-channels", type=int, default=48)
    parser.add_argument(
        "--architecture",
        choices=["unet", "rotation_unet", "local", "nafnet"],
        default="unet",
    )
    parser.add_argument(
        "--local-blocks",
        type=int,
        default=8,
        help="Number of full-resolution dilated residual blocks for architecture=local.",
    )
    parser.add_argument(
        "--refine-components",
        choices=["both", "dolp", "aolp"],
        default="both",
        help="Hard-copy non-selected polarization components from the frozen base.",
    )
    parser.add_argument("--residual-scale", type=float, default=0.75)
    parser.add_argument("--gated", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--domain-balanced",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Sample cleaned and non-cleaned images with equal probability.",
    )
    parser.add_argument(
        "--synth-sampling-fraction",
        type=float,
        default=0.0,
        help=(
            "Target synthetic-image fraction for weighted training sampling. "
            "Zero preserves ordinary dataset frequencies."
        ),
    )
    parser.add_argument("--dolp-mask-threshold", type=float, default=0.05)
    parser.add_argument("--lambda-mse", type=float, default=1.0)
    parser.add_argument("--lambda-dolp", type=float, default=4.0)
    parser.add_argument("--lambda-angular", type=float, default=5.0)
    parser.add_argument("--lambda-unit", type=float, default=0.1)
    parser.add_argument("--lambda-gradient", type=float, default=2.0)
    parser.add_argument("--lambda-ssim", type=float, default=1.0)
    parser.add_argument("--lambda-charbonnier", type=float, default=0.0)
    parser.add_argument("--lambda-multiscale-dolp", type=float, default=0.0)
    parser.add_argument("--lambda-multiscale-gradient", type=float, default=0.0)
    parser.add_argument("--lambda-smooth-correction", type=float, default=0.0)
    parser.add_argument("--smooth-edge-scale", type=float, default=0.02)
    parser.add_argument("--lambda-residual", type=float, default=0.01)
    parser.add_argument("--lambda-guard", type=float, default=0.0)
    parser.add_argument("--save-steps", default="1000,3000,5000")
    parser.add_argument("--validate-steps", default="1000,3000,5000")
    parser.add_argument(
        "--init-checkpoint",
        default="",
        help=(
            "Warm-start model weights from a portable cascade checkpoint. "
            "Optimizer and LR schedule are intentionally reset; max-steps remains "
            "the global step at which this new phase ends."
        ),
    )
    parser.add_argument(
        "--checkpoint-precision",
        choices=["bf16", "fp32"],
        default="bf16",
        help="Tensor precision used in portable model checkpoints.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_steps(value: str) -> set[int]:
    return {int(part) for part in value.split(",") if part.strip()}


def load_initial_checkpoint(args: argparse.Namespace) -> dict | None:
    if not args.init_checkpoint:
        return None
    path = Path(args.init_checkpoint)
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("format") != "densepol_cached_cascade_v1":
        raise ValueError(
            f"Unsupported initialization checkpoint format: {checkpoint.get('format')}"
        )

    expected = {
        "num_coarse": len(args.coarse_root),
        "base_index": args.base_index,
        "base_channels": args.base_channels,
        "architecture": args.architecture,
        "local_blocks": args.local_blocks,
        "refine_components": args.refine_components,
        "gated": args.gated,
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(
                f"Initialization checkpoint {key}={checkpoint.get(key)!r}, "
                f"but this run requests {value!r}"
            )
    if not np.isclose(
        float(checkpoint.get("residual_scale", float("nan"))),
        float(args.residual_scale),
        rtol=0.0,
        atol=1e-8,
    ):
        raise ValueError(
            "Initialization checkpoint residual_scale="
            f"{checkpoint.get('residual_scale')!r}, but this run requests "
            f"{args.residual_scale!r}"
        )
    checkpoint_labels = checkpoint.get("coarse_labels")
    if checkpoint_labels is not None and list(checkpoint_labels) != list(args.coarse_label):
        raise ValueError(
            f"Initialization checkpoint coarse_labels={checkpoint_labels!r}, "
            f"but this run requests {args.coarse_label!r}"
        )
    if "model" not in checkpoint:
        raise KeyError(f"Missing model weights in {path}")
    return checkpoint


def make_loader(args, split: str, mode: str, limit: int, shuffle: bool) -> DataLoader:
    coarse_dirs = [str(Path(root) / split) for root in args.coarse_root]
    dataset = CachedCascadeDataset(
        args.data_root, split, coarse_dirs, args.resolution, mode,
        args.horizontal_flip if shuffle else False,
        0 if args.mixed_limit and limit > 0 else limit,
    )
    if args.mixed_limit and limit > 0:
        cleaned = [name for name in dataset.filenames if name.startswith("cleaned_")]
        other = [name for name in dataset.filenames if not name.startswith("cleaned_")]
        first = min(limit // 2, len(cleaned))
        second = min(limit - first, len(other))
        dataset.filenames = sorted(cleaned[:first] + other[:second])
    sampler = None
    if shuffle and args.synth_sampling_fraction > 0:
        synthetic = [name.startswith("synth_") for name in dataset.filenames]
        synth_count = sum(synthetic)
        other_count = len(synthetic) - synth_count
        if synth_count == 0 or other_count == 0:
            raise ValueError(
                "synth-sampling-fraction requires both synthetic and non-synthetic data"
            )
        weights = torch.tensor(
            [
                (
                    args.synth_sampling_fraction / synth_count
                    if is_synthetic
                    else (1.0 - args.synth_sampling_fraction) / other_count
                )
                for is_synthetic in synthetic
            ],
            dtype=torch.double,
        )
        sampler = WeightedRandomSampler(
            weights, num_samples=len(dataset), replacement=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
    elif shuffle and args.domain_balanced:
        groups = [0 if name.startswith("cleaned_") else 1 for name in dataset.filenames]
        counts = [max(groups.count(index), 1) for index in (0, 1)]
        weights = torch.tensor([1.0 / counts[group] for group in groups], dtype=torch.double)
        sampler = WeightedRandomSampler(
            weights, num_samples=len(dataset), replacement=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
    return DataLoader(
        dataset,
        batch_size=args.batch_size if shuffle else 1,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=shuffle,
        persistent_workers=args.num_workers > 0,
    )


def append_csv(path: Path, row: dict) -> None:
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def compute_objective(model, rgb, coarse, target, args):
    prediction = model(rgb, coarse)
    losses = polarization_losses(
        prediction, target, args.dolp_mask_threshold, loss_mode="dolp_weighted"
    )
    structural = dolp_ssim_loss(prediction, target)
    base = coarse[:, 3 * args.base_index : 3 * (args.base_index + 1)]
    if args.refine_components == "dolp":
        residual = (prediction[:, :1] - base[:, :1]).abs().mean()
    elif args.refine_components == "aolp":
        residual = (prediction[:, 1:3] - base[:, 1:3]).abs().mean()
    else:
        residual = (prediction - base).abs().mean()
    guard = no_degradation_loss(
        prediction, target, base, args.dolp_mask_threshold
    )
    zero = prediction.new_zeros(())
    charbonnier = (
        dolp_charbonnier_loss(prediction, target)
        if args.lambda_charbonnier
        else zero
    )
    multiscale_dolp = (
        dolp_multiscale_l1_loss(prediction, target)
        if args.lambda_multiscale_dolp
        else zero
    )
    multiscale_gradient = (
        dolp_multiscale_gradient_loss(prediction, target)
        if args.lambda_multiscale_gradient
        else zero
    )
    smooth_correction = (
        smooth_region_correction_loss(
            prediction,
            target,
            base,
            edge_scale=args.smooth_edge_scale,
        )
        if args.lambda_smooth_correction
        else zero
    )
    total = (
        args.lambda_mse * losses["mse"]
        + args.lambda_dolp * losses["dolp_l1"]
        + args.lambda_angular * losses["angular"]
        + args.lambda_unit * losses["unit"]
        + args.lambda_gradient * losses["gradient"]
        + args.lambda_ssim * structural
        + args.lambda_charbonnier * charbonnier
        + args.lambda_multiscale_dolp * multiscale_dolp
        + args.lambda_multiscale_gradient * multiscale_gradient
        + args.lambda_smooth_correction * smooth_correction
        + args.lambda_residual * residual
        + args.lambda_guard * guard
    )
    return (
        prediction,
        losses,
        structural,
        charbonnier,
        multiscale_dolp,
        multiscale_gradient,
        smooth_correction,
        residual,
        guard,
        total,
    )


@torch.inference_mode()
def validate(model, loader, args, device):
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    autocast = args.precision == "bf16"
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        coarse = batch["coarse"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            prediction = project_model_encoding(model(rgb, coarse)).float()
        values = polarization_metrics(prediction, target, args.dolp_mask_threshold)
        values["dolp_ssim_local"] = 1.0 - dolp_ssim_loss(prediction, target)
        for key, value in values.items():
            totals[key] = totals.get(key, 0.0) + float(value)
        count += 1
    model.train()
    return {key: value / max(count, 1) for key, value in totals.items()}


def main() -> None:
    args = parse_args()
    if args.coarse_label and len(args.coarse_label) != len(args.coarse_root):
        raise ValueError("Repeat --coarse-label exactly once per --coarse-root, or omit labels")
    if not args.coarse_label:
        args.coarse_label = [Path(root).name for root in args.coarse_root]
    if not 0 <= args.base_index < len(args.coarse_root):
        raise ValueError("base-index must select one of the coarse roots")
    if not 0.0 <= args.synth_sampling_fraction < 1.0:
        raise ValueError("synth-sampling-fraction must be in [0, 1)")
    if args.domain_balanced and args.synth_sampling_fraction > 0:
        raise ValueError(
            "Use either domain-balanced or synth-sampling-fraction, not both"
        )
    initial_checkpoint = load_initial_checkpoint(args)
    initial_step = (
        int(initial_checkpoint.get("global_step", initial_checkpoint.get("step", 0)))
        if initial_checkpoint
        else 0
    )
    if args.max_steps <= initial_step:
        raise ValueError(
            f"max-steps={args.max_steps} must be greater than initialization "
            f"step={initial_step}"
        )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "training.csv").exists() and not args.dry_run:
        raise FileExistsError(f"Refusing to overwrite {output_dir / 'training.csv'}")
    (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    train_loader = make_loader(args, args.train_split, args.crop_mode, args.limit_train, True)
    val_loader = make_loader(args, args.val_split, args.val_crop_mode, args.limit_val, False)
    print(
        f"Data OK: variant={args.variant_name} train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)} sources={args.coarse_label} base={args.base_index}"
    )
    if initial_checkpoint:
        print(
            f"Warm start OK: {args.init_checkpoint} at global step {initial_step}; "
            "optimizer and LR schedule will reset"
        )
    sample = train_loader.dataset[0]
    print(
        f"First pair {sample['filename']}: RGB={tuple(sample['rgb'].shape)} "
        f"coarse={tuple(sample['coarse'].shape)} target={tuple(sample['target'].shape)}"
    )
    if args.dry_run:
        print("Dry run complete")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    model = build_cascade_refiner(
        args.architecture,
        len(args.coarse_root),
        args.base_index,
        args.base_channels,
        args.residual_scale,
        args.gated,
        args.local_blocks,
        args.refine_components,
    ).to(device).train()
    if initial_checkpoint:
        model.load_state_dict(initial_checkpoint["model"], strict=True)
    parameters = list(model.parameters())
    print(f"Refiner parameters: {sum(p.numel() for p in parameters)/1e6:.2f}M")
    optimizer = AdamW(parameters, lr=args.learning_rate, weight_decay=1e-3)
    phase_steps = args.max_steps - initial_step
    scheduler = LambdaLR(
        optimizer,
        lambda phase_step: min(
            (phase_step + 1) / max(args.warmup_steps, 1), 1.0
        )
        * max(
            (phase_steps - phase_step)
            / max(phase_steps - args.warmup_steps, 1),
            0.0,
        ),
    )
    save_steps = parse_steps(args.save_steps) | {args.max_steps}
    validate_steps = parse_steps(args.validate_steps) | {args.max_steps}
    autocast = args.precision == "bf16"
    step = initial_step
    epoch = 0
    started = time.time()
    while step < args.max_steps:
        epoch += 1
        for batch in train_loader:
            rgb = batch["rgb"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            coarse = batch["coarse"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                (
                    prediction,
                    losses,
                    structural,
                    charbonnier,
                    multiscale_dolp,
                    multiscale_gradient,
                    smooth_correction,
                    residual,
                    guard,
                    total,
                ) = compute_objective(model, rgb, coarse, target, args)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            grad_norm = float(clip_grad_norm_(parameters, 1.0))
            optimizer.step()
            scheduler.step()
            step += 1
            metrics = polarization_metrics(prediction.detach(), target, args.dolp_mask_threshold)
            row = {
                "step": step,
                "epoch": epoch,
                "elapsed_sec": round(time.time() - started, 2),
                "lr": optimizer.param_groups[0]["lr"],
                "grad_norm": grad_norm,
                "loss": float(total.detach()),
                "ssim_loss": float(structural.detach()),
                "charbonnier_loss": float(charbonnier.detach()),
                "multiscale_dolp_loss": float(multiscale_dolp.detach()),
                "multiscale_gradient_loss": float(multiscale_gradient.detach()),
                "smooth_correction_loss": float(smooth_correction.detach()),
                "residual_l1": float(residual.detach()),
                "guard_loss": float(guard.detach()),
                "aolp_masked_deg": float(metrics["aolp_masked_deg"]),
                "dolp_mae": float(metrics["dolp_mae"]),
            }
            append_csv(output_dir / "training.csv", row)
            if step == initial_step + 1 or step % 20 == 0:
                print(
                    f"step={step}/{args.max_steps} loss={row['loss']:.4f} "
                    f"masked={row['aolp_masked_deg']:.2f}deg DoLP={row['dolp_mae']:.4f} "
                    f"residual={row['residual_l1']:.4f}", flush=True
                )
            validation = None
            if step in validate_steps:
                validation = validate(model, val_loader, args, device)
                print(f"VAL step={step}: {validation}", flush=True)
            if step in save_steps:
                checkpoint_dir = output_dir / "checkpoints"
                checkpoint_dir.mkdir(exist_ok=True)
                path = checkpoint_dir / f"model_step{step:06d}.pt"
                checkpoint_dtype = (
                    torch.bfloat16
                    if args.checkpoint_precision == "bf16"
                    else torch.float32
                )
                payload = {
                    "format": "densepol_cached_cascade_v1",
                    "step": step,
                    "global_step": step,
                    "phase_step": step - initial_step,
                    "initial_step": initial_step,
                    "initialized_from": args.init_checkpoint or None,
                    "model": {
                        key: value.detach().cpu().to(checkpoint_dtype)
                        for key, value in model.state_dict().items()
                    },
                    "num_coarse": len(args.coarse_root),
                    "base_index": args.base_index,
                    "base_channels": args.base_channels,
                    "residual_scale": args.residual_scale,
                    "gated": args.gated,
                    "architecture": args.architecture,
                    "local_blocks": args.local_blocks,
                    "refine_components": args.refine_components,
                    "coarse_labels": args.coarse_label,
                    "validation": validation or {},
                    "train_args": vars(args),
                }
                temporary = path.with_suffix(".pt.tmp")
                torch.save(payload, temporary)
                os.replace(temporary, path)
                print(f"Saved {path}", flush=True)
            if step >= args.max_steps:
                break
    print(f"Training complete in {(time.time()-started)/3600:.2f}h")


if __name__ == "__main__":
    main()
