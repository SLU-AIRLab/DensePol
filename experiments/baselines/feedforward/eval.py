"""Evaluate one or more trained models on the test split and print a table.

Computes the paper's per-component PSNR/SSIM/LPIPS (+ DoLP/AoLP) on the held-out
split and prints a markdown comparison table (and optional CSV).

Example:
    python eval.py \
        --data_root data/processed --split val \
        --model restormer=runs/restormer/best.pth \
        --model uformer_official=runs/uformer_official/best.pth \
        --model mae=runs/mae/best.pth \
        --out_csv benchmark.csv
"""

import argparse
import csv
import os

import torch
from torch.utils.data import DataLoader

from data import StokesDataset, collate_fn
from metrics import StokesMetrics, format_table
from models import build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", required=True, metavar="NAME=CKPT",
                   help="repeatable: backbone name = path to best.pth")
    p.add_argument("--data_root", type=str, default="data/processed")
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--rgb_subdir", type=str, default="RGB")
    p.add_argument("--pol_subdir", type=str, default="Polarized_encoded")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--out_ch", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lpips_net", type=str, default="alex")
    p.add_argument("--out_csv", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pol = os.path.join(args.data_root, args.split, args.pol_subdir)
    rgb = os.path.join(args.data_root, args.split, args.rgb_subdir)
    ds = StokesDataset(pol, rgb, size=args.size, augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=4, collate_fn=collate_fn)

    results = {}
    for spec in args.model:
        name, _, ckpt = spec.partition("=")
        if not ckpt:
            raise SystemExit(f"--model must be NAME=CKPT, got {spec!r}")
        state = torch.load(ckpt, map_location="cpu")
        cfg = state.get("cfg", {})              # written by train.py; rebuild exactly as trained
        stokes_norm = cfg.get("norm", "pm1")
        # NAME is a display label, not the architecture: an ablation compares many
        # checkpoints of ONE backbone, so the arch comes from the checkpoint's own
        # cfg and NAME only has to be unique across the rows of the output table.
        arch = cfg.get("model", name)
        # mae needs no pretrained download at eval; weights come from ckpt
        model = build_model(arch, out_ch=cfg.get("out_ch", args.out_ch),
                            stokes_head=cfg.get("stokes_head", False),
                            img_size=cfg.get("size", args.size),
                            vit=cfg.get("mae_vit", "base"), pretrained=False)
        model.load_state_dict(state.get("model", state))
        model = model.to(device).eval()

        ds.norm = stokes_norm                    # match the data normalization used in training
        metrics = StokesMetrics(device, use_lpips=True, lpips_net=args.lpips_net,
                                stokes_norm=stokes_norm)
        with torch.no_grad():
            for data in loader:
                if data is None:
                    continue
                pred = model(data["rgb"].to(device))
                metrics.update(pred, data["stokes"].to(device))
        results[name] = metrics.compute()
        print(f"[{name}] done ({arch}, {ckpt})")

    print("\n" + format_table(results) + "\n")

    if args.out_csv:
        keys = sorted({k for r in results.values() for k in r})
        with open(args.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model"] + keys)
            for name, r in results.items():
                w.writerow([name] + [f"{r.get(k, float('nan')):.6f}" for k in keys])
        print(f"wrote {args.out_csv}")


if __name__ == "__main__":
    main()
