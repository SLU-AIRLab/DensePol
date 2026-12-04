"""Benchmark metrics for RGB->Stokes, matching the paper's protocol.

Primary (paper): PSNR, SSIM, LPIPS computed independently per Stokes component
(S1, S2) and averaged. Components live in [-1, 1]; for PSNR/SSIM they are mapped
to [0, 1] (data_range=1.0, consistent with the paper's [0,1] normalization);
LPIPS is fed the native [-1, 1] range, channel-replicated to 3 channels.

Secondary (continuity with prior DensePol eval): DoLP PSNR/SSIM/MAE and a
DoLP-masked circular AoLP MAE in degrees.

Usage:
    m = StokesMetrics(device, use_lpips=True)
    m.update(pred, gt)          # pred, gt: (B, 2, H, W) torch, range [-1, 1]
    results = m.compute()       # dict of float means
"""

import numpy as np
import torch
from skimage.metrics import structural_similarity


def _psnr01(a, b):
    mse = float(((a - b) ** 2).mean())
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


class StokesMetrics:
    def __init__(self, device="cpu", use_lpips=True, lpips_net="alex", dolp_threshold=0.05,
                 stokes_norm="pm1"):
        self.device = device
        self.dolp_threshold = dolp_threshold
        self.stokes_norm = stokes_norm        # "pm1" or "unit"; metrics work in [-1,1]
        self.rows = []
        self.lpips = None
        if use_lpips:
            import lpips
            self.lpips = lpips.LPIPS(net=lpips_net, verbose=False).to(device).eval()

    @torch.no_grad()
    def _lpips_component(self, pred_c, gt_c):
        # pred_c, gt_c: (1,1,H,W) in [-1,1] -> replicate to 3 channels
        p = pred_c.repeat(1, 3, 1, 1).to(self.device)
        g = gt_c.repeat(1, 3, 1, 1).to(self.device)
        return float(self.lpips(p, g).item())

    @torch.no_grad()
    def update(self, pred, gt):
        pred = pred.detach().float().cpu()
        gt = gt.detach().float().cpu()
        if self.stokes_norm == "unit":            # [0,1] -> [-1,1] so metrics are consistent
            pred, gt = pred * 2.0 - 1.0, gt * 2.0 - 1.0
        pred = pred.clamp(-1, 1)
        gt = gt.clamp(-1, 1)
        B = pred.shape[0]
        for i in range(B):
            row = {}
            for c, tag in enumerate(["s1", "s2"]):
                p = pred[i, c].numpy()
                g = gt[i, c].numpy()
                p01, g01 = (p + 1) / 2, (g + 1) / 2
                row[f"{tag}_psnr"] = _psnr01(p01, g01)
                row[f"{tag}_ssim"] = float(structural_similarity(g01, p01, data_range=1.0))
                if self.lpips is not None:
                    row[f"{tag}_lpips"] = self._lpips_component(
                        pred[i, c][None, None], gt[i, c][None, None])
            # derived DoLP / AoLP
            ps1, ps2 = pred[i, 0].numpy(), pred[i, 1].numpy()
            gs1, gs2 = gt[i, 0].numpy(), gt[i, 1].numpy()
            pd = np.sqrt(ps1 ** 2 + ps2 ** 2)
            gd = np.sqrt(gs1 ** 2 + gs2 ** 2)
            pa = 0.5 * np.arctan2(ps2, ps1)
            ga = 0.5 * np.arctan2(gs2, gs1)
            row["dolp_psnr"] = _psnr01(np.clip(pd, 0, 1), np.clip(gd, 0, 1))
            row["dolp_ssim"] = float(structural_similarity(
                np.clip(gd, 0, 1), np.clip(pd, 0, 1), data_range=1.0))
            row["dolp_mae"] = float(np.abs(pd - gd).mean())
            d = pa - ga
            d_deg = np.degrees(np.arctan2(np.sin(2 * d), np.cos(2 * d)) / 2.0)
            mask = gd >= self.dolp_threshold
            row["aolp_mae_deg"] = float(np.abs(d_deg)[mask].mean()) if mask.any() else float("nan")
            self.rows.append(row)

    def compute(self):
        if not self.rows:
            return {}
        keys = self.rows[0].keys()
        out = {k: float(np.nanmean([r[k] for r in self.rows])) for k in keys}
        # paper-style averages over Stokes components
        out["avg_psnr"] = np.mean([out["s1_psnr"], out["s2_psnr"]])
        out["avg_ssim"] = np.mean([out["s1_ssim"], out["s2_ssim"]])
        if "s1_lpips" in out:
            out["avg_lpips"] = np.mean([out["s1_lpips"], out["s2_lpips"]])
        return out

    def reset(self):
        self.rows = []


def format_table(results_by_model):
    """results_by_model: {label: compute()-dict} -> markdown table string."""
    has_lpips = any("avg_lpips" in r for r in results_by_model.values())
    cols = ["S1 PSNR", "S1 SSIM", "S2 PSNR", "S2 SSIM", "Avg PSNR", "Avg SSIM"]
    if has_lpips:
        cols += ["Avg LPIPS"]
    cols += ["DoLP PSNR", "AoLP MAE"]
    head = "| Model                | " + " | ".join(f"{c:>9}" for c in cols) + " |"
    sep = "|" + "-" * 22 + "|" + "|".join("-" * 11 for _ in cols) + "|"
    lines = [head, sep]
    for label, r in results_by_model.items():
        vals = [r["s1_psnr"], r["s1_ssim"], r["s2_psnr"], r["s2_ssim"],
                r["avg_psnr"], r["avg_ssim"]]
        if has_lpips:
            vals.append(r.get("avg_lpips", float("nan")))
        vals += [r["dolp_psnr"], r["aolp_mae_deg"]]
        lines.append(f"| {label:<20} | " + " | ".join(f"{v:9.4f}" for v in vals) + " |")
    return "\n".join(lines)
