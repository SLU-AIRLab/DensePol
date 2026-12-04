"""RGB -> Stokes dataset for the benchmark.

Reads PolarAnything-style encoded polarization PNGs (on disk, after BGR->RGB:
ch0=DoLP, ch1=cos(2*AoLP), ch2=sin(2*AoLP)) and converts to a 2-channel
normalized Stokes target (S1/S0, S2/S0) in [-1, 1]. RGB is normalized to
[-1, 1]. Both inputs and targets are resized to `size` x `size` (paper uses
256), matching the benchmark protocol. Optional physics-aware flip/rotation
augmentation (Stokes-correct sign flips).
"""

import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


class StokesDataset(Dataset):
    """norm: "pm1" -> RGB & Stokes in [-1,1] (DensePol convention);
             "unit" -> both in [0,1] (paper convention)."""

    def __init__(self, pol_dir, rgb_dir, size=256, augment=False, norm="pm1",
                 crop_mode="resize"):
        super().__init__()
        self.pol_dir, self.rgb_dir, self.size, self.augment = pol_dir, rgb_dir, size, augment
        # "resize" downsamples the whole frame (Lin et al. 256 protocol);
        # "random"/"center" keep native scale and take a size x size window,
        # so fine polarization structure survives training.
        assert crop_mode in ("resize", "random", "center")
        self.crop_mode = crop_mode
        assert norm in ("pm1", "unit")
        self.norm = norm
        pol = {f for f in os.listdir(pol_dir) if os.path.splitext(f)[1].lower() in EXT}
        rgb = {f for f in os.listdir(rgb_dir) if os.path.splitext(f)[1].lower() in EXT}
        self.files = sorted(pol & rgb)
        if not self.files:
            raise RuntimeError(f"No matching files between {pol_dir} and {rgb_dir}")
        print(f"[StokesDataset] {len(self.files)} pairs from {pol_dir}")

    def __len__(self):
        return len(self.files)

    @staticmethod
    def _load(path):
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"Failed to load {path}")
        if img.ndim == 3 and img.shape[2] >= 3:
            img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB)
        return img.astype(np.float32)

    @staticmethod
    def _pol_to_stokes(img):
        denom = 255.0 if img.max() <= 255.0 else max(float(img.max()), 1.0)
        dolp = img[:, :, 0] / denom
        cos2a = (img[:, :, 1] / denom) * 2.0 - 1.0
        sin2a = (img[:, :, 2] / denom) * 2.0 - 1.0
        return np.stack([dolp * cos2a, dolp * sin2a], axis=-1)        # (H,W,2) in [-1,1]

    @staticmethod
    def _augment(rgb, stokes):
        if random.random() < 0.5:                                    # h-flip: S2 -> -S2
            rgb, stokes = np.flip(rgb, 1).copy(), np.flip(stokes, 1).copy()
            stokes[:, :, 1] *= -1
        if random.random() < 0.5:                                    # v-flip: S2 -> -S2
            rgb, stokes = np.flip(rgb, 0).copy(), np.flip(stokes, 0).copy()
            stokes[:, :, 1] *= -1
        if random.random() < 0.5:                                    # 90/270: S1,S2 -> -S1,-S2
            k = random.choice([1, 3])
            rgb, stokes = np.rot90(rgb, k).copy(), np.rot90(stokes, k).copy()
            stokes[:, :, 0] *= -1
            stokes[:, :, 1] *= -1
        return rgb, stokes

    def __getitem__(self, idx):
        f = self.files[idx]
        try:
            pol = self._load(os.path.join(self.pol_dir, f))
            rgb = self._load(os.path.join(self.rgb_dir, f))
            s = self.size
            if self.crop_mode == "resize":
                pol = cv2.resize(pol, (s, s), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.resize(rgb, (s, s), interpolation=cv2.INTER_LINEAR)
            else:
                h, w = pol.shape[:2]
                if h < s or w < s:                      # upscale only if smaller than the window
                    scale = max(s / h, s / w)
                    nh, nw = int(round(h * scale)), int(round(w * scale))
                    pol = cv2.resize(pol, (nw, nh), interpolation=cv2.INTER_LINEAR)
                    rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
                    h, w = nh, nw
                if self.crop_mode == "random":
                    y = random.randint(0, h - s)
                    x = random.randint(0, w - s)
                else:
                    y, x = (h - s) // 2, (w - s) // 2
                pol = pol[y:y + s, x:x + s]             # identical window for both
                rgb = rgb[y:y + s, x:x + s]
            stokes = self._pol_to_stokes(pol)          # base [-1,1]
            rgb = rgb / 255.0                          # base [0,1]
            if self.augment:                           # spatial + Stokes sign (needs [-1,1])
                rgb, stokes = self._augment(rgb, stokes)
            if self.norm == "pm1":
                rgb, stokes = rgb * 2.0 - 1.0, stokes
            else:                                       # unit / paper: both in [0,1]
                stokes = (stokes + 1.0) / 2.0
            return {
                "rgb": torch.from_numpy(rgb.transpose(2, 0, 1)).float(),
                "stokes": torch.from_numpy(stokes.transpose(2, 0, 1)).float(),
                "name": os.path.splitext(f)[0],
            }
        except Exception as e:
            print(f"[StokesDataset] skip {f}: {e}")
            return None


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return {
        "rgb": torch.stack([b["rgb"] for b in batch]),
        "stokes": torch.stack([b["stokes"] for b in batch]),
        "name": [b["name"] for b in batch],
    }
