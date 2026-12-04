"""Train any registered backbone for RGB -> Stokes, benchmark-style.

Default recipe follows the paper's restoration baselines: swap the backbone,
widen the output head, train with L1. Use --paper to match Appendix A exactly:

    Adam, lr 1.5e-4 (constant), step-based training, per-model batch sizes,
    [0,1] normalization, no augmentation, raw output head, ViT-Large MAE.
    steps: restormer/uformer 70k, mae 40k ; batch: 16 / 48 / 128.

Examples:
    python train.py --model restormer --paper --out runs/restormer_paper
    python train.py --model mae       --paper --mae_ckpt mae_pretrain_vit_large.pth --out runs/mae_paper

Multi-GPU: `accelerate launch train.py ...`.
"""

import argparse
import itertools
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from accelerate import Accelerator
from tqdm import tqdm

from data import StokesDataset, collate_fn
from metrics import StokesMetrics
from models import build_model

PAPER_STEPS = {"restormer": 70000, "uformer_official": 70000, "mae": 40000, "nafnet": 70000}
PAPER_BATCH = {"restormer": 16, "uformer_official": 48, "mae": 128, "nafnet": 16}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True,
                   choices=["nafnet", "restormer", "uformer_official", "mae"])
    p.add_argument("--paper", action="store_true", help="match Appendix A exactly (see module docstring)")
    p.add_argument("--out_ch", type=int, default=2)
    p.add_argument("--stokes_head", action="store_true",
                   help="apply tanh + DoLP<=1 head (DensePol prior); default raw, matching the paper")
    p.add_argument("--mae_ckpt", type=str, default=None, help="official MAE weights for --model mae")
    p.add_argument("--mae_vit", type=str, default="", choices=["", "base", "large"],
                   help="MAE encoder size (paper=large); default base, paper-preset=large")
    p.add_argument("--no_pretrained", action="store_true", help="disable ImageNet init for MAE")

    p.add_argument("--data_root", type=str, default="data/processed")
    p.add_argument("--train_split", type=str, default="train")
    p.add_argument("--val_split", type=str, default="val")
    p.add_argument("--rgb_subdir", type=str, default="RGB")
    p.add_argument("--pol_subdir", type=str, default="Polarized_encoded")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--crop_mode", type=str, default="resize",
                   choices=["resize", "random", "center"],
                   help="resize = Lin et al. whole-frame downscale; random/center = native-scale crop")
    p.add_argument("--norm", type=str, default="", choices=["", "pm1", "unit"],
                   help="default pm1; paper-preset=unit ([0,1])")
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=None,
                   help="default on; paper-preset off")

    p.add_argument("--max_steps", type=int, default=0, help="0=auto (paper per-model, or --epochs)")
    p.add_argument("--epochs", type=int, default=0, help="alternative to --max_steps")
    p.add_argument("--batch_size", type=int, default=0, help="0=auto (paper per-model, else 8)")
    p.add_argument("--lr", type=float, default=0.0, help="0=auto (paper 1.5e-4, else 2e-4)")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    # Training was unseeded, so repeat runs differed for uncontrolled reasons.
    # The supervision ablation needs paired conditions to share an init and a
    # data order, with only the labels differing -- otherwise seed noise is
    # confounded with the effect being measured.
    p.add_argument("--seed", type=int, default=0, help="0 = leave unseeded")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--val_every", type=int, default=2000, help="validate every N steps")
    p.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    p.add_argument("--grad_checkpoint", action="store_true",
                   help="trade compute for memory in restormer/uformer")
    p.add_argument("--out", type=str, default="runs/model")
    args = p.parse_args()

    # ---- resolve auto/paper values ----
    args.norm = args.norm or ("unit" if args.paper else "pm1")
    args.augment = (False if args.paper else True) if args.augment is None else args.augment
    args.mae_vit = args.mae_vit or ("large" if args.paper else "base")
    args.lr = args.lr or (1.5e-4 if args.paper else 2e-4)
    args.batch_size = args.batch_size or (PAPER_BATCH[args.model] if args.paper else 8)
    if args.max_steps == 0 and args.paper:
        args.max_steps = PAPER_STEPS[args.model]   # else resolved in main (epochs / default)
    if args.paper and args.stokes_head:
        print("[warn] --paper benchmark uses a raw head; --stokes_head overrides that.")
    return args


@torch.no_grad()
def validate(model, loader, accelerator, metrics):
    model.eval()
    metrics.reset()
    loss_sum, n = 0.0, 0
    for data in loader:
        if data is None:
            continue
        rgb = data["rgb"].to(accelerator.device)
        gt = data["stokes"].to(accelerator.device)
        pred = model(rgb)
        loss_sum += F.l1_loss(pred, gt).item()
        n += 1
        metrics.update(pred, gt)
    model.train()
    return loss_sum / max(n, 1), metrics.compute()


def main():
    args = parse_args()
    acc = Accelerator(mixed_precision=args.mixed_precision)
    if args.seed:
        import random as _random
        _random.seed(args.seed); np.random.seed(args.seed)
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.out, exist_ok=True)

    model = build_model(args.model, out_ch=args.out_ch, stokes_head=args.stokes_head,
                        img_size=args.size, vit=args.mae_vit,
                        pretrained=not args.no_pretrained, mae_ckpt=args.mae_ckpt,
                        use_checkpoint=args.grad_checkpoint)
    n_params = sum(p.numel() for p in model.parameters())

    def split(name):
        return (os.path.join(args.data_root, name, args.pol_subdir),
                os.path.join(args.data_root, name, args.rgb_subdir))

    tr_pol, tr_rgb = split(args.train_split)
    va_pol, va_rgb = split(args.val_split)
    train_set = StokesDataset(tr_pol, tr_rgb, size=args.size, augment=args.augment,
                              norm=args.norm, crop_mode=args.crop_mode)
    # Validation uses a deterministic centre crop so the metric is stable across steps.
    val_set = StokesDataset(va_pol, va_rgb, size=args.size, augment=False, norm=args.norm,
                            crop_mode="center" if args.crop_mode != "resize" else "resize")

    if args.max_steps == 0:   # not paper, not preset above
        args.max_steps = (args.epochs * max(len(train_set) // args.batch_size, 1)
                          if args.epochs else 50000)

    # paper: Adam, constant lr, no schedule. else: AdamW + warmup/cosine over steps.
    if args.paper:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = None
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        warmup = min(2000, args.max_steps // 20)
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt,
            [torch.optim.lr_scheduler.LinearLR(opt, 1e-2, 1.0, total_iters=max(warmup, 1)),
             torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.max_steps - warmup, 1), eta_min=1e-7)],
            milestones=[max(warmup, 1)])

    val_batch = min(args.batch_size, 8)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=collate_fn,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=val_batch, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True)

    model, opt, train_loader, val_loader = acc.prepare(model, opt, train_loader, val_loader)
    if sched is not None:
        sched = acc.prepare(sched)

    if acc.is_main_process:
        print(f"[{args.model}] {n_params:,} params | head={'stokes' if args.stokes_head else 'raw'} "
              f"| norm={args.norm} | bs={args.batch_size} | steps={args.max_steps} | lr={args.lr:g} "
              f"| {'PAPER' if args.paper else 'default'}")

    metrics = StokesMetrics(acc.device, use_lpips=False, stokes_norm=args.norm)
    cfg = {"model": args.model, "out_ch": args.out_ch, "stokes_head": args.stokes_head,
           "mae_vit": args.mae_vit, "size": args.size, "norm": args.norm, "paper": args.paper,
           "crop_mode": args.crop_mode}

    best_val = float("inf")
    csv_path = os.path.join(args.out, "log.csv")
    if acc.is_main_process and not os.path.exists(csv_path):
        with open(csv_path, "w") as f:
            f.write("step,train_l1,val_l1,avg_psnr,avg_ssim,dolp_mae,aolp_mae_deg,lr\n")

    def save(tag, step):
        torch.save({"model": acc.unwrap_model(model).state_dict(), "cfg": cfg,
                    "args": vars(args), "step": step}, os.path.join(args.out, tag))

    data_iter = itertools.cycle(train_loader)
    bar = tqdm(range(1, args.max_steps + 1), dynamic_ncols=True) if acc.is_main_process else range(1, args.max_steps + 1)
    run_sum, run_n, start = 0.0, 0, time.time()
    model.train()
    for step in bar:
        data = next(data_iter)
        while data is None:
            data = next(data_iter)
        rgb = data["rgb"].to(acc.device)
        gt = data["stokes"].to(acc.device)
        pred = model(rgb)
        loss = F.l1_loss(pred, gt)
        opt.zero_grad(set_to_none=True)
        acc.backward(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if sched is not None:
            sched.step()
        run_sum += loss.item()
        run_n += 1
        if acc.is_main_process:
            bar.set_postfix(l1=f"{run_sum / run_n:.4f}", step=step)

        if step % args.val_every == 0 or step == args.max_steps:
            val_l1, vm = validate(model, val_loader, acc, metrics)
            if acc.is_main_process:
                lr = opt.param_groups[0]["lr"]
                train_l1 = run_sum / max(run_n, 1)
                run_sum, run_n = 0.0, 0
                print(f"\nstep {step}/{args.max_steps} train={train_l1:.4f} val={val_l1:.4f} "
                      f"psnr={vm['avg_psnr']:.2f} ssim={vm['avg_ssim']:.4f} "
                      f"dolp_mae={vm['dolp_mae']:.4f} aolp={vm['aolp_mae_deg']:.2f} lr={lr:.1e}")
                with open(csv_path, "a") as f:
                    f.write(f"{step},{train_l1:.6f},{val_l1:.6f},{vm['avg_psnr']:.4f},"
                            f"{vm['avg_ssim']:.4f},{vm['dolp_mae']:.4f},{vm['aolp_mae_deg']:.4f},{lr:.2e}\n")
                if val_l1 < best_val:
                    best_val = val_l1
                    save("best.pth", step)
                    print(f"  [best] val_l1={best_val:.4f} saved")

    if acc.is_main_process:
        save("final.pth", args.max_steps)
        print("done.")


if __name__ == "__main__":
    main()
