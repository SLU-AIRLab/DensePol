from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from densepol.stage1.data import IMAGE_EXTENSIONS, _read_three_channel, _to_minus_one_one


def _model_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return _to_minus_one_one(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


class CachedCascadeDataset(Dataset):
    """Aligned RGB, target, and one or more cached polarization predictions."""

    def __init__(
        self,
        data_root: str,
        split: str,
        coarse_dirs: Sequence[str],
        resolution: int = 768,
        crop_mode: str = "random",
        horizontal_flip: bool = False,
        limit: int = 0,
    ) -> None:
        if not coarse_dirs:
            raise ValueError("At least one coarse prediction directory is required")
        if crop_mode not in {"random", "center", "resize"}:
            raise ValueError(f"Unknown crop_mode={crop_mode!r}")
        self.rgb_dir = Path(data_root) / split / "RGB"
        self.target_dir = Path(data_root) / split / "Polarized_encoded"
        self.coarse_dirs = [Path(path) for path in coarse_dirs]
        self.resolution = int(resolution)
        self.crop_mode = crop_mode
        self.horizontal_flip = horizontal_flip
        directories = [self.rgb_dir, self.target_dir, *self.coarse_dirs]
        for directory in directories:
            if not directory.is_dir():
                raise FileNotFoundError(f"Required directory not found: {directory}")
        name_sets = [
            {
                path.name
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            }
            for directory in directories
        ]
        self.filenames = sorted(set.intersection(*name_sets))
        if limit > 0:
            self.filenames = self.filenames[:limit]
        if not self.filenames:
            raise RuntimeError("No filenames common to RGB, target, and every coarse cache")

    def __len__(self) -> int:
        return len(self.filenames)

    def _spatial_transform(self, images: list[np.ndarray]) -> tuple[list[np.ndarray], bool]:
        shapes = {image.shape[:2] for image in images}
        if len(shapes) != 1:
            raise ValueError(f"Native cache shape mismatch: {sorted(shapes)}")
        height, width = images[0].shape[:2]
        size = self.resolution
        if self.crop_mode == "resize":
            interpolation = cv2.INTER_AREA if max(height, width) > size else cv2.INTER_CUBIC
            images = [cv2.resize(image, (size, size), interpolation=interpolation) for image in images]
        else:
            if height < size or width < size:
                scale = max(size / height, size / width)
                new_height, new_width = max(size, round(height * scale)), max(size, round(width * scale))
                images = [
                    cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
                    for image in images
                ]
                height, width = new_height, new_width
            if self.crop_mode == "random":
                top, left = random.randint(0, height - size), random.randint(0, width - size)
            else:
                top, left = (height - size) // 2, (width - size) // 2
            images = [image[top : top + size, left : left + size] for image in images]
        do_flip = self.horizontal_flip and random.random() < 0.5
        if do_flip:
            images = [np.ascontiguousarray(image[:, ::-1]) for image in images]
        return images, do_flip

    def __getitem__(self, index: int) -> dict[str, object]:
        filename = self.filenames[index]
        images = [
            _read_three_channel(self.rgb_dir / filename),
            _read_three_channel(self.target_dir / filename),
            *[_read_three_channel(directory / filename) for directory in self.coarse_dirs],
        ]
        images, do_flip = self._spatial_transform(images)
        rgb = _model_rgb(images[0])
        target = _model_rgb(images[1])
        coarse = [_model_rgb(image) for image in images[2:]]
        if do_flip:
            # Model RGB channel 2 is sin(2*AoLP), which changes sign under x reflection.
            target[..., 2] *= -1.0
            for prediction in coarse:
                prediction[..., 2] *= -1.0
        to_tensor = lambda value: torch.from_numpy(value).permute(2, 0, 1).contiguous()
        return {
            "rgb": to_tensor(rgb),
            "target": to_tensor(target),
            "coarse": torch.cat([to_tensor(value) for value in coarse], dim=0),
            "filename": filename,
        }
