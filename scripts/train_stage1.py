#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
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

from densepol.stage1.data import PolarizationDataset
from densepol.stage1.metrics import polarization_metrics
from densepol.stage1.model import D3PolarizationModel


DEFAULT_BASE_MODEL = os.environ.get("BASE_MODEL", "")


def parse_steps(value: str) -> set[int]:
    return {int(part.strip()) for part in value.split(",") if part.strip()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train noise-free D3-Predictor SD2.1 for polarization."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--prompt", default="A polarization parameter map.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument(
        "--crop-mode", choices=["random", "center", "resize"], default="random"
    )
    parser.add_argument(
        "--val-crop-mode", choices=["center", "resize"], default="resize"
    )
    parser.add_argument("--horizontal-flip", action="store_true")
    parser.add_argument(
        "--domain-balanced",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Sample cleaned and non-cleaned images with equal probability.",
    )
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=16)

    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument(
        "--stop-after-steps",
        type=int,
        default=0,
        help=(
            "Stop training at this optimizer step while retaining --max-steps as "
            "the learning-rate scheduler horizon. Zero means stop at max_steps."
        ),
    )
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-t-bins", type=int, default=3)
    parser.add_argument("--initial-timestep", type=float, default=261.0)
    parser.add_argument(
        "--learn-timestep", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--dolp-mask-threshold", type=float, default=0.05)
    parser.add_argument(
        "--target-representation",
        choices=["circular", "normalized_stokes"],
        default="circular",
        help=(
            "Model-space target: [2*rho-1,cos2phi,sin2phi] or "
            "[2*rho-1,q,u] with q=S1/S0 and u=S2/S0."
        ),
    )
    parser.add_argument(
        "--loss-mode",
        choices=["legacy", "dolp_weighted"],
        default="legacy",
        help="Use DoLP reliability weighting for angle-vector MSE/gradient losses.",
    )

    parser.add_argument("--lambda-align", type=float, default=1.0)
    parser.add_argument("--lambda-mse", type=float, default=8.0)
    parser.add_argument("--lambda-angular", type=float, default=3.0)
    parser.add_argument("--lambda-dolp", type=float, default=2.0)
    parser.add_argument("--lambda-unit", type=float, default=0.25)
    parser.add_argument("--lambda-gradient", type=float, default=1.0)

    parser.add_argument("--save-steps", default="100,300,1000")
    parser.add_argument("--validate-steps", default="100,300,1000")
    parser.add_argument("--resume", default="")
    parser.add_argument(
        "--init-checkpoint",
        default="",
        help=(
            "Load model weights/timestep from a full training checkpoint but reset "
            "optimizer, scheduler, and step to zero. Useful when changing resolution."
        ),
    )
    parser.add_argument(
        "--save-resume", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--local-files-only", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments/data and exit before allocating the SD2.1 model.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(
    args: argparse.Namespace,
    split: str,
    crop_mode: str,
    limit: int,
    shuffle: bool,
) -> DataLoader:
    dataset = PolarizationDataset(
        data_root=args.data_root,
        split=split,
        resolution=args.resolution,
        crop_mode=crop_mode,
        horizontal_flip=args.horizontal_flip if shuffle else False,
        limit=limit,
        target_representation=args.target_representation,
    )
    generator = torch.Generator().manual_seed(args.seed)
    sampler = None
    if shuffle and args.domain_balanced:
        groups = [0 if name.startswith("cleaned_") else 1 for name in dataset.filenames]
        counts = [max(groups.count(index), 1) for index in (0, 1)]
        weights = torch.tensor([1.0 / counts[group] for group in groups], dtype=torch.double)
        sampler = WeightedRandomSampler(
            weights,
            num_samples=len(dataset),
            replacement=True,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=args.micro_batch_size if shuffle else 1,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=shuffle,
        persistent_workers=args.num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def lr_multiplier(step: int, warmup_steps: int, max_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(max_steps - warmup_steps, 1)
    return max(0.0, float(max_steps - step) / float(decay_steps))


def module_cpu_state(module: torch.nn.Module, dtype: torch.dtype | None = None):
    state = {}
    for key, value in module.state_dict().items():
        tensor = value.detach().cpu()
        if dtype is not None and torch.is_floating_point(tensor):
            tensor = tensor.to(dtype)
        state[key] = tensor
    return state


def atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def portable_checkpoint(
    model: D3PolarizationModel,
    args: argparse.Namespace,
    step: int,
    validation: dict[str, float] | None,
) -> dict:
    return {
        "format": "densepol_d3_sd21_v1",
        "step": step,
        "base_model": args.base_model,
        "prompt": args.prompt,
        "resolution": args.resolution,
        "target_representation": args.target_representation,
        "channel_order_model_rgb": (
            "2DoLP-1,cos2AoLP,sin2AoLP"
            if args.target_representation == "circular"
            else "2DoLP-1,q=S1/S0,u=S2/S0"
        ),
        "predictor": module_cpu_state(model.d3_predictor, torch.bfloat16),
        "prompt_embedding": model.prompt_embedding.detach().cpu(),
        "timestep": float(model.timestep.detach().cpu()),
        "validation": validation or {},
        "train_args": vars(args),
    }


def save_checkpoints(
    model: D3PolarizationModel,
    optimizer: AdamW,
    scheduler: LambdaLR,
    args: argparse.Namespace,
    step: int,
    validation: dict[str, float] | None,
) -> Path:
    checkpoint_dir = Path(args.output_dir) / "checkpoints"
    model_path = checkpoint_dir / f"model_step{step:06d}.pt"
    atomic_torch_save(portable_checkpoint(model, args, step, validation), model_path)

    if args.save_resume:
        resume_payload = {
            "format": "densepol_d3_sd21_train_v1",
            "step": step,
            "predictor": module_cpu_state(model.d3_predictor),
            "adapters": module_cpu_state(model.adapters),
            "mapping": module_cpu_state(model.mapping),
            "time_features": module_cpu_state(model.time_features),
            "time_projection": module_cpu_state(model.time_projection),
            "timestep": model.timestep.detach().cpu(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "prompt_embedding": model.prompt_embedding.detach().cpu(),
            "train_args": vars(args),
        }
        atomic_torch_save(resume_payload, checkpoint_dir / "train_latest.pt")
    return model_path


def load_resume(
    model: D3PolarizationModel,
    optimizer: AdamW,
    scheduler: LambdaLR,
    path: str,
) -> int:
    checkpoint = torch.load(path, map_location="cpu")
    model.d3_predictor.load_state_dict(checkpoint["predictor"], strict=True)
    if "adapters" in checkpoint:
        model.adapters.load_state_dict(checkpoint["adapters"], strict=True)
        model.mapping.load_state_dict(checkpoint["mapping"], strict=True)
        model.time_features.load_state_dict(checkpoint["time_features"], strict=True)
        model.time_projection.load_state_dict(checkpoint["time_projection"], strict=True)
    with torch.no_grad():
        model.timestep.copy_(torch.as_tensor(checkpoint["timestep"]).float())
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return int(checkpoint.get("step", 0))


def load_model_initialization(model: D3PolarizationModel, path: str) -> None:
    checkpoint = torch.load(path, map_location="cpu")
    model.d3_predictor.load_state_dict(checkpoint["predictor"], strict=True)
    if "adapters" in checkpoint:
        model.adapters.load_state_dict(checkpoint["adapters"], strict=True)
        model.mapping.load_state_dict(checkpoint["mapping"], strict=True)
        model.time_features.load_state_dict(checkpoint["time_features"], strict=True)
        model.time_projection.load_state_dict(checkpoint["time_projection"], strict=True)
    with torch.no_grad():
        model.timestep.copy_(torch.as_tensor(checkpoint["timestep"]).float())


@torch.inference_mode()
def validate(
    model: D3PolarizationModel,
    loader: DataLoader,
    device: torch.device,
    precision: str,
    threshold: float,
    target_representation: str,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    count = 0
    autocast_enabled = precision == "bf16"
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
            prediction = model.predict(rgb)
        metrics = polarization_metrics(
            prediction,
            target,
            threshold,
            target_representation=target_representation,
        )
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.0) + float(value)
        count += 1
    model.train()
    return {key: value / max(count, 1) for key, value in sums.items()}


def append_csv(path: Path, row: dict[str, float | int]) -> None:
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    if args.resume and args.init_checkpoint:
        raise ValueError("Use either --resume or --init-checkpoint, not both")
    if args.micro_batch_size <= 0 or args.grad_accum_steps <= 0:
        raise ValueError("Batch and accumulation sizes must be positive")
    if args.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if args.target_representation == "normalized_stokes" and args.loss_mode != "legacy":
        raise ValueError(
            "Use --loss-mode legacy with --target-representation normalized_stokes"
        )
    stop_step = args.stop_after_steps or args.max_steps
    if stop_step <= 0 or stop_step > args.max_steps:
        raise ValueError("stop_after_steps must be in [1, max_steps], or zero")
    save_steps = parse_steps(args.save_steps) | {stop_step}
    validate_steps = parse_steps(args.validate_steps) | {stop_step}

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "training.csv").exists() and not args.resume and not args.dry_run:
        raise FileExistsError(
            f"{output_dir / 'training.csv'} already exists. Use --resume for an "
            "intentional continuation or choose a new --output-dir."
        )
    (output_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2, sort_keys=True) + "\n"
    )

    train_loader = make_loader(
        args, args.train_split, args.crop_mode, args.limit_train, shuffle=True
    )
    val_loader = make_loader(
        args, args.val_split, args.val_crop_mode, args.limit_val, shuffle=False
    )
    train_count = len(train_loader.dataset)
    val_count = len(val_loader.dataset)
    print(
        f"Data OK: train={train_count}, val={val_count}, resolution={args.resolution}, "
        f"input_dtype=8-bit decoded to float32, crop={args.crop_mode}, "
        f"target={args.target_representation}, loss={args.loss_mode}"
    )
    sample = train_loader.dataset[0]
    print(
        f"First pair: {sample['filename']} RGB={tuple(sample['rgb'].shape)} "
        f"target={tuple(sample['target'].shape)}"
    )
    if args.dry_run:
        print("Dry run complete; SD2.1 was not allocated.")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for D3-Predictor training")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    print(f"Loading SD2.1 from {args.base_model}")
    model = D3PolarizationModel(
        base_model=args.base_model,
        prompt=args.prompt,
        local_files_only=args.local_files_only,
        num_t_bins=args.num_t_bins,
        initial_timestep=args.initial_timestep,
        learn_timestep=args.learn_timestep,
    ).to(device)
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trainable = sum(parameter.numel() for parameter in parameters)
    frozen = sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)
    print(f"Parameters: trainable={trainable/1e6:.1f}M frozen={frozen/1e6:.1f}M")

    optimizer = AdamW(
        parameters,
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    scheduler = LambdaLR(
        optimizer,
        lambda step: lr_multiplier(step, args.warmup_steps, args.max_steps),
    )
    step = 0
    if args.resume:
        step = load_resume(model, optimizer, scheduler, args.resume)
        print(f"Resumed at optimizer step {step}: {args.resume}")
    elif args.init_checkpoint:
        load_model_initialization(model, args.init_checkpoint)
        print(
            f"Initialized model weights from {args.init_checkpoint}; "
            "optimizer/scheduler/step reset"
        )

    weights = {
        "align": args.lambda_align,
        "mse": args.lambda_mse,
        "angular": args.lambda_angular,
        "dolp_l1": args.lambda_dolp,
        "unit": args.lambda_unit,
        "gradient": args.lambda_gradient,
    }
    metrics_path = output_dir / "training.csv"
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    accumulated: dict[str, float] = {}
    epoch = 0
    start_time = time.time()
    autocast_enabled = args.precision == "bf16"

    if step > stop_step:
        raise ValueError(
            f"Resume step {step} is beyond requested stop step {stop_step}"
        )

    while step < stop_step:
        epoch += 1
        for batch in train_loader:
            rgb = batch["rgb"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
                losses = model(
                    rgb,
                    target,
                    args.dolp_mask_threshold,
                    loss_mode=args.loss_mode,
                    target_representation=args.target_representation,
                )
                total_loss = sum(weights[key] * losses[key] for key in weights)

            (total_loss / args.grad_accum_steps).backward()
            micro_step += 1
            for key, value in losses.items():
                accumulated[key] = accumulated.get(key, 0.0) + float(value.detach())
            accumulated["total"] = accumulated.get("total", 0.0) + float(
                total_loss.detach()
            )

            if micro_step % args.grad_accum_steps != 0:
                continue

            grad_norm = float(clip_grad_norm_(parameters, args.gradient_clip))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            averaged = {
                key: value / args.grad_accum_steps for key, value in accumulated.items()
            }
            accumulated = {}
            elapsed = time.time() - start_time
            row: dict[str, float | int] = {
                "step": step,
                "epoch": epoch,
                "elapsed_sec": round(elapsed, 2),
                "lr": optimizer.param_groups[0]["lr"],
                "grad_norm": grad_norm,
                "learned_timestep": float(model.timestep.detach()),
                **averaged,
            }
            append_csv(metrics_path, row)
            if step == 1 or step % 10 == 0:
                print(
                    f"step={step}/{stop_step} schedule_horizon={args.max_steps} "
                    f"loss={averaged['total']:.5f} "
                    f"AoLP={averaged['metric_aolp_masked_deg']:.2f}deg "
                    f"DoLP_MAE={averaged['metric_dolp_mae']:.4f} "
                    f"lr={row['lr']:.2e} t={row['learned_timestep']:.1f} "
                    f"elapsed={elapsed/3600:.2f}h",
                    flush=True,
                )

            validation = None
            if step in validate_steps:
                validation = validate(
                    model,
                    val_loader,
                    device,
                    args.precision,
                    args.dolp_mask_threshold,
                    args.target_representation,
                )
                print(
                    f"VAL step={step}: AoLP={validation['aolp_deg']:.2f}deg "
                    f"masked={validation['aolp_masked_deg']:.2f}deg "
                    f"DoLP_MAE={validation['dolp_mae']:.4f} "
                    f"PSNR={validation['dolp_psnr']:.2f}dB",
                    flush=True,
                )

            if step in save_steps:
                path = save_checkpoints(
                    model, optimizer, scheduler, args, step, validation
                )
                print(f"Saved {path}", flush=True)

            if step >= stop_step:
                break

    print(f"Training complete in {(time.time()-start_time)/3600:.2f} hours")
    print(
        "CUDA peak memory: "
        f"allocated={torch.cuda.max_memory_allocated(device)/(1024**3):.2f} GiB "
        f"reserved={torch.cuda.max_memory_reserved(device)/(1024**3):.2f} GiB"
    )


if __name__ == "__main__":
    main()
