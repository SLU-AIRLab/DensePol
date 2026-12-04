# SPDX-License-Identifier: MIT
# Copyright (c) 2020 Yunhao Ba
"""Modern, dependency-free PyTorch definition of the official DeepSfP network.

This module reproduces the architecture released by UCLA-VMG for
"Deep Shape from Polarization" (ECCV 2020).  The original MIT-licensed source
is at https://github.com/UCLA-VMG/DeepSfP (``models/``; license text in
``LICENSE-DeepSfP`` next to this file).

Specifically, this file follows ``models.py``, ``blocks.py``,
``normalization.py``, and ``experiments/deepsfp.yaml`` from official commit
``a754aca4ae78f67964ee08013f5ea4736f8d0f12``.  It removes only the legacy
YACS/factory dependency; layer names and tensor operations are retained so
official ``state_dict`` checkpoints remain compatible.

DeepSfP consumes:

* ``polar``: ``(B, 4, H, W)`` analyzer images ordered 0/45/90/135 degrees.
* ``prior``: ``(B, 9, H, W)`` classical SfP normal candidates, ordered as
  diffuse XYZ, first specular XYZ, and second specular XYZ.

It returns unit-length camera-space normals with shape ``(B, 3, H, W)``.
Spatial dimensions must be at least 64 and divisible by 32 because the network has five
encoder downsampling stages and skip-connected decoder stages.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


OFFICIAL_PARAMETER_COUNT = 10_932_171


class SPADE(nn.Module):
    """Polarization-conditioned spatially adaptive normalization."""

    def __init__(self, inplanes: int, mlp_inplanes: int = 4, nhidden: int = 128) -> None:
        super().__init__()
        self.mlp_conv = nn.Conv2d(mlp_inplanes, nhidden, kernel_size=3, padding=1)
        self.mlp_act = nn.ReLU(inplace=True)
        self.mlp_gamma = nn.Conv2d(nhidden, inplanes, kernel_size=3, padding=1)
        self.mlp_beta = nn.Conv2d(nhidden, inplanes, kernel_size=3, padding=1)
        self.norm = nn.BatchNorm2d(inplanes, affine=False)

    def forward(self, x: Tensor, polar: Tensor) -> Tensor:
        polar = F.interpolate(
            polar,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        polar = self.mlp_act(self.mlp_conv(polar))
        gamma = self.mlp_gamma(polar)
        beta = self.mlp_beta(polar)
        return (1.0 + gamma) * self.norm(x) + beta


class SfPEncoderBlock(nn.Module):
    """Official residual stride-two DeepSfP encoder block."""

    def __init__(self, inplanes: int, planes: int) -> None:
        super().__init__()
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, padding=1, stride=2)
        self.norm1 = nn.InstanceNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1)
        self.norm2 = nn.InstanceNorm2d(planes)
        self.downsample = nn.Conv2d(inplanes, planes, kernel_size=1, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        identity = self.downsample(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + identity)


class SfPDecoderBlock(nn.Module):
    """Official SPADE-conditioned residual DeepSfP decoder block."""

    def __init__(self, inplanes: int, planes: int) -> None:
        super().__init__()
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.bottleneck = nn.Conv2d(inplanes, planes, kernel_size=1)
        self.norm1 = SPADE(inplanes, mlp_inplanes=4, nhidden=128)
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, padding=1)
        self.norm2 = SPADE(planes, mlp_inplanes=4, nhidden=128)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1)

    def forward(self, x: Tensor, polar: Tensor) -> Tensor:
        x = F.interpolate(
            x,
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )
        identity = self.bottleneck(x)
        out = self.conv1(self.act(self.norm1(x, polar)))
        out = self.conv2(self.act(self.norm2(out, polar)))
        return out + identity


class SfPHeadBlock(nn.Module):
    """Official residual normal-regression head."""

    def __init__(self, inplanes: int = 24, planes: int = 3) -> None:
        super().__init__()
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.conv1 = nn.Conv2d(inplanes, inplanes, kernel_size=3, padding=1)
        self.norm1 = nn.BatchNorm2d(inplanes)
        self.conv_out = nn.Conv2d(inplanes, planes, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.act(self.norm1(self.conv1(x)))
        out = self.conv_out(out + identity)
        return F.normalize(out, p=2.0, dim=1)


class SfPNet(nn.Module):
    """Exact DeepSfP encoder/decoder topology with modern input validation."""

    def __init__(self) -> None:
        super().__init__()
        self.enc1 = SfPEncoderBlock(13, 32)
        self.enc2 = SfPEncoderBlock(32, 64)
        self.enc3 = SfPEncoderBlock(64, 128)
        self.enc4 = SfPEncoderBlock(128, 256)
        self.enc5 = SfPEncoderBlock(256, 512)

        self.dec1 = SfPDecoderBlock(512, 256)
        self.dec2 = SfPDecoderBlock(256, 128)
        self.dec3 = SfPDecoderBlock(128, 64)
        self.dec4 = SfPDecoderBlock(64, 32)
        self.dec5 = SfPDecoderBlock(32, 24)

        self.head = SfPHeadBlock(24, 3)

    @staticmethod
    def _validate_inputs(polar: Tensor, prior: Tensor) -> None:
        if not isinstance(polar, Tensor) or not isinstance(prior, Tensor):
            raise TypeError("polar and prior must both be torch.Tensor instances")
        if polar.ndim != 4 or prior.ndim != 4:
            raise ValueError(
                "Expected NCHW tensors: polar (B,4,H,W), prior (B,9,H,W); "
                f"got {tuple(polar.shape)} and {tuple(prior.shape)}"
            )
        if polar.shape[1] != 4:
            raise ValueError(f"polar must have 4 analyzer channels; got {polar.shape[1]}")
        if prior.shape[1] != 9:
            raise ValueError(f"prior must have 9 normal-candidate channels; got {prior.shape[1]}")
        if polar.shape[0] != prior.shape[0] or polar.shape[-2:] != prior.shape[-2:]:
            raise ValueError(
                "polar and prior must have identical batch/spatial dimensions; "
                f"got {tuple(polar.shape)} and {tuple(prior.shape)}"
            )
        if polar.device != prior.device:
            raise ValueError(f"polar and prior must share a device; got {polar.device} and {prior.device}")
        if polar.dtype != prior.dtype:
            raise ValueError(f"polar and prior must share a dtype; got {polar.dtype} and {prior.dtype}")
        if not polar.is_floating_point() or not prior.is_floating_point():
            raise TypeError(f"polar and prior must be floating point; got {polar.dtype} and {prior.dtype}")

        height, width = polar.shape[-2:]
        # InstanceNorm at the fifth encoder scale needs more than one spatial
        # element, so 32x32 (which becomes 1x1) is not a valid runtime input.
        if height < 64 or width < 64 or height % 32 or width % 32:
            raise ValueError(
                "H and W must each be at least 64 and divisible by 32 for the "
                f"five skip-connected scales; got H={height}, W={width}"
            )

    def init_weights(self) -> None:
        """Apply the Xavier/BatchNorm initialization used by the official factory."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, polar: Tensor, prior: Tensor) -> Tensor:
        self._validate_inputs(polar, prior)
        x = torch.cat((prior, polar), dim=1)

        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)
        x5 = self.enc5(x4)

        # ``x5 + x5`` is intentional and matches the official implementation.
        out = self.dec1(x5 + x5, polar)
        out = self.dec2(out + x4, polar)
        out = self.dec3(out + x3, polar)
        out = self.dec4(out + x2, polar)
        out = self.dec5(out + x1, polar)
        return self.head(out)


def _checkpoint_state_dict(payload: Any) -> Mapping[str, Tensor]:
    if not isinstance(payload, Mapping):
        raise TypeError(f"Checkpoint must contain a mapping, got {type(payload).__name__}")
    for key in ("state_dict", "model"):
        value = payload.get(key)
        if isinstance(value, Mapping):
            payload = value
            break
    if not all(isinstance(key, str) and isinstance(value, Tensor) for key, value in payload.items()):
        raise ValueError("Could not identify a tensor state_dict in the checkpoint")
    if payload and all(key.startswith("module.") for key in payload):
        payload = {key.removeprefix("module."): value for key, value in payload.items()}
    return payload


def build_deepsfp_model(
    checkpoint: str | Path | Mapping[str, Any] | None = None,
    *,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> SfPNet:
    """Build DeepSfP and optionally load an official-format checkpoint."""
    model = SfPNet()
    model.init_weights()

    if checkpoint is not None:
        if isinstance(checkpoint, (str, Path)):
            try:
                payload = torch.load(checkpoint, map_location=map_location, weights_only=True)
            except TypeError:  # PyTorch < 2.0 compatibility
                payload = torch.load(checkpoint, map_location=map_location)
        else:
            payload = checkpoint
        model.load_state_dict(_checkpoint_state_dict(payload), strict=strict)

    return model


def count_parameters(model: nn.Module) -> int:
    """Return the total number of trainable and frozen scalar parameters."""
    return sum(parameter.numel() for parameter in model.parameters())


def _smoke_main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test the standalone DeepSfP model")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = build_deepsfp_model(args.checkpoint, map_location=device).to(device).eval()
    n_params = count_parameters(model)
    if n_params != OFFICIAL_PARAMETER_COUNT:
        raise RuntimeError(
            f"Architecture mismatch: got {n_params:,} parameters, "
            f"expected {OFFICIAL_PARAMETER_COUNT:,}"
        )

    polar = torch.rand(args.batch_size, 4, args.height, args.width, device=device)
    prior = torch.rand(args.batch_size, 9, args.height, args.width, device=device)
    with torch.inference_mode():
        normals = model(polar, prior)

    lengths = torch.linalg.vector_norm(normals, dim=1)
    print(f"parameters={n_params:,}")
    print(f"polar={tuple(polar.shape)} prior={tuple(prior.shape)} output={tuple(normals.shape)}")
    print(
        "output_norm="
        f"mean:{lengths.mean().item():.6f} "
        f"min:{lengths.min().item():.6f} "
        f"max:{lengths.max().item():.6f}"
    )


if __name__ == "__main__":
    _smoke_main()
