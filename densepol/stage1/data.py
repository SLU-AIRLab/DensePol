from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
TargetRepresentation = Literal["circular", "normalized_stokes"]


def _read_three_channel(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected a three-channel image, got {image.shape}: {path}")
    return image


def _to_minus_one_one(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        scale = 255.0
    elif image.dtype == np.uint16:
        scale = 65535.0
    else:
        scale = max(float(np.nanmax(image)), 1.0)
    image = image.astype(np.float32) / scale
    return image * 2.0 - 1.0


def convert_circular_target(
    target: np.ndarray,
    representation: TargetRepresentation,
) -> np.ndarray:
    """Convert model RGB=(2*rho-1, cos2A, sin2A) to the requested target.

    The source angle vector is normalized after spatial interpolation.  For the
    normalized-Stokes arm, q and u are dimensionless S1/S0 and S2/S0.
    """
    if representation == "circular":
        return target
    if representation != "normalized_stokes":
        raise ValueError(f"Unknown target representation={representation!r}")

    dolp = np.clip((target[..., 0] + 1.0) * 0.5, 0.0, 1.0)
    vector = target[..., 1:3]
    magnitude = np.linalg.norm(vector, axis=-1, keepdims=True)
    unit = vector / np.maximum(magnitude, 1e-6)
    stokes = np.empty_like(target, dtype=np.float32)
    stokes[..., 0] = 2.0 * dolp - 1.0
    stokes[..., 1:3] = dolp[..., None] * unit
    return stokes


class PolarizationDataset(Dataset):
    """Paired RGB/polarization images in the PolarAnything encoding.

    The files on disk are read with OpenCV as BGR=(sin(2A), cos(2A), DoLP).
    Converting BGR to RGB therefore gives the model-facing channel order
    (DoLP, cos(2A), sin(2A)), all mapped to [-1, 1]. This deliberately matches
    the existing PolarAnything dataloader and evaluator.
    """

    def __init__(
        self,
        data_root: str | os.PathLike,
        split: str,
        resolution: int = 512,
        crop_mode: Literal["random", "center", "resize"] = "random",
        horizontal_flip: bool = False,
        limit: int = 0,
        rgb_subdir: str = "RGB",
        target_subdir: str = "Polarized_encoded",
        target_representation: TargetRepresentation = "circular",
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.resolution = int(resolution)
        self.crop_mode = crop_mode
        self.horizontal_flip = horizontal_flip
        self.target_representation = target_representation

        if self.resolution <= 0:
            raise ValueError("resolution must be positive")
        if crop_mode not in {"random", "center", "resize"}:
            raise ValueError(f"Unknown crop_mode={crop_mode!r}")
        if target_representation not in {"circular", "normalized_stokes"}:
            raise ValueError(
                f"Unknown target_representation={target_representation!r}"
            )

        self.rgb_dir = self.data_root / split / rgb_subdir
        self.target_dir = self.data_root / split / target_subdir
        if not self.rgb_dir.is_dir():
            raise FileNotFoundError(f"RGB directory not found: {self.rgb_dir}")
        if not self.target_dir.is_dir():
            raise FileNotFoundError(f"Target directory not found: {self.target_dir}")

        rgb_names = {
            path.name for path in self.rgb_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        }
        target_names = {
            path.name for path in self.target_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        }
        self.filenames = sorted(rgb_names & target_names)
        if limit > 0:
            self.filenames = self.filenames[:limit]
        if not self.filenames:
            raise RuntimeError(
                f"No paired images found in {self.rgb_dir} and {self.target_dir}"
            )

    def __len__(self) -> int:
        return len(self.filenames)

    def _paired_spatial_transform(
        self, rgb: np.ndarray, target: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if rgb.shape[:2] != target.shape[:2]:
            raise ValueError(f"Pair shape mismatch: RGB={rgb.shape}, target={target.shape}")

        size = self.resolution
        height, width = rgb.shape[:2]
        if self.crop_mode == "resize":
            interpolation = cv2.INTER_AREA if max(height, width) > size else cv2.INTER_CUBIC
            rgb = cv2.resize(rgb, (size, size), interpolation=interpolation)
            target = cv2.resize(target, (size, size), interpolation=interpolation)
        else:
            if height < size or width < size:
                scale = max(size / height, size / width)
                new_height = max(size, round(height * scale))
                new_width = max(size, round(width * scale))
                rgb = cv2.resize(rgb, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
                target = cv2.resize(target, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
                height, width = new_height, new_width

            if self.crop_mode == "random":
                top = random.randint(0, height - size)
                left = random.randint(0, width - size)
            else:
                top = (height - size) // 2
                left = (width - size) // 2
            rgb = rgb[top : top + size, left : left + size]
            target = target[top : top + size, left : left + size]

        # Only use a physically correct horizontal reflection. In model RGB
        # order, channel 2 is sin(2A), which changes sign under A -> -A.
        do_flip = self.horizontal_flip and random.random() < 0.5
        if do_flip:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
            target = np.ascontiguousarray(target[:, ::-1])

        rgb = _to_minus_one_one(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
        target = _to_minus_one_one(cv2.cvtColor(target, cv2.COLOR_BGR2RGB))
        if do_flip:
            target[..., 2] *= -1.0
        target = convert_circular_target(target, self.target_representation)
        return rgb, target

    def __getitem__(self, index: int) -> dict[str, object]:
        filename = self.filenames[index]
        rgb = _read_three_channel(self.rgb_dir / filename)
        target = _read_three_channel(self.target_dir / filename)
        rgb, target = self._paired_spatial_transform(rgb, target)
        return {
            "rgb": torch.from_numpy(rgb).permute(2, 0, 1).contiguous(),
            "target": torch.from_numpy(target).permute(2, 0, 1).contiguous(),
            "filename": filename,
        }
