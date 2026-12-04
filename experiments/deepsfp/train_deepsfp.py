"""Train the exact published DeepSfP architecture on measured polarization."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from deepsfp_model import OFFICIAL_PARAMETER_COUNT, build_deepsfp_model, count_parameters


class CachedCropDataset(Dataset):
    def __init__(self, manifest: Path, crop_size: int = 256) -> None:
        with manifest.open(newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if not self.rows:
            raise RuntimeError(f"Empty cache manifest: {manifest}")
        self.crop_size = crop_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.rows[index]
        payload = torch.load(
            row["cache_path"], map_location="cpu", mmap=True, weights_only=True
        )
        valid_xy = payload["valid_xy"]
        choice = int(torch.randint(valid_xy.shape[0], (1,)).item())
        top, left = (int(value) for value in valid_xy[choice])
        crop = self.crop_size
        return {
            "polar": payload["polar"][:, top : top + crop, left : left + crop],
            "prior": payload["prior"][:, top : top + crop, left : left + crop],
            "normal": payload["normal"][:, top : top + crop, left : left + crop],
            "mask": payload["mask"][:, top : top + crop, left : left + crop],
            "id": row["id"],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-manifest",
        type=Path,
        default=Path(
            "outputs/deepsfp_cache/train_manifest.csv"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    args: argparse.Namespace,
) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "architecture": "official DeepSfP SfPNet (ECCV 2020)",
            "parameters": count_parameters(model),
        },
        temporary,
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dataset = CachedCropDataset(args.cache_manifest, args.crop_size)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=args.num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )

    model = build_deepsfp_model().to(args.device)
    if count_parameters(model) != OFFICIAL_PARAMETER_COUNT:
        raise RuntimeError("DeepSfP architecture parameter-count mismatch")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.9,
        patience=10,
        threshold=0.001,
    )
    start_epoch = 1
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        print(f"Resumed {args.resume} at epoch {start_epoch}")

    log_path = args.output_dir / "train.csv"
    if start_epoch == 1:
        with log_path.open("w") as handle:
            handle.write("epoch,loss,mean_angular_error_deg,lr,elapsed_seconds\n")
    autocast_enabled = args.precision == "bf16"
    start_time = time.time()
    print(
        f"DeepSfP: {count_parameters(model):,} params | {len(dataset)} samples | "
        f"{len(loader)} steps/epoch | epochs={args.epochs} | batch={args.batch_size} | "
        f"precision={args.precision}",
        flush=True,
    )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        error_sum = 0.0
        pixel_sum = 0
        epoch_start = time.time()
        for batch in loader:
            polar = batch["polar"].to(args.device, non_blocking=True)
            prior = batch["prior"].to(args.device, non_blocking=True)
            target = batch["normal"].to(args.device, non_blocking=True)
            mask = batch["mask"].to(args.device, non_blocking=True).bool()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                predicted = model(polar, prior)
                cosine = torch.sum(predicted * target, dim=1, keepdim=True).clamp(-1.0, 1.0)
                valid_cosine = cosine[mask]
                if valid_cosine.numel() == 0:
                    raise RuntimeError("Training crop has no foreground pixels")
                loss = (1.0 - valid_cosine).mean()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                error = torch.rad2deg(torch.acos(valid_cosine.float()))
                count = int(valid_cosine.numel())
                loss_sum += float(loss.detach()) * count
                error_sum += float(error.sum())
                pixel_sum += count

        epoch_loss = loss_sum / max(pixel_sum, 1)
        epoch_error = error_sum / max(pixel_sum, 1)
        scheduler.step(epoch_loss)
        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - start_time
        with log_path.open("a") as handle:
            handle.write(
                f"{epoch},{epoch_loss:.8f},{epoch_error:.6f},{lr:.8g},{elapsed:.2f}\n"
            )
        print(
            f"epoch={epoch:03d}/{args.epochs} loss={epoch_loss:.6f} "
            f"train_AE={epoch_error:.2f}deg lr={lr:.3g} "
            f"epoch_time={time.time() - epoch_start:.1f}s elapsed={elapsed / 3600:.2f}h",
            flush=True,
        )
        save_checkpoint(
            args.output_dir / "latest.pth", model, optimizer, scheduler, epoch, args
        )
        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(
                args.output_dir / f"checkpoint_epoch{epoch:04d}.pth",
                model,
                optimizer,
                scheduler,
                epoch,
                args,
            )

    final_path = args.output_dir / "final.pth"
    save_checkpoint(final_path, model, optimizer, scheduler, args.epochs, args)
    metadata = {
        "checkpoint": str(final_path.resolve()),
        "epochs": args.epochs,
        "optimizer_steps": args.epochs * len(loader),
        "parameters": count_parameters(model),
        "final_train_loss": epoch_loss,
        "final_train_angular_error_deg": epoch_error,
        "elapsed_seconds": time.time() - start_time,
        "paper_recipe": {
            "optimizer": "Adam",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "scheduler": "ReduceLROnPlateau factor=0.9 patience=10 threshold=0.001",
            "crop_size": args.crop_size,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
        },
    }
    with (args.output_dir / "training_summary.json").open("w") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Finished: {final_path}")


if __name__ == "__main__":
    main()
