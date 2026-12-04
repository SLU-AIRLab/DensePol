from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels: int, maximum: int = 16) -> int:
    groups = min(maximum, channels)
    while channels % groups:
        groups -= 1
    return groups


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _group_count(channels)
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.block(value)


class DilatedResidualBlock(nn.Module):
    """Full-resolution residual block with a configurable receptive field."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        groups = _group_count(channels)
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(
                channels, channels, 3, padding=dilation, dilation=dilation
            ),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.block(value)


class CascadePolarizationRefiner(nn.Module):
    """Fully convolutional residual U-Net over one chosen diffusion prediction."""

    def __init__(
        self,
        num_coarse: int,
        base_index: int = 0,
        base_channels: int = 48,
        residual_scale: float = 0.75,
        gated: bool = False,
        refine_components: str = "both",
    ) -> None:
        super().__init__()
        if num_coarse < 1:
            raise ValueError("num_coarse must be at least one")
        if not 0 <= base_index < num_coarse:
            raise ValueError("base_index must select one of the coarse predictions")
        if refine_components not in {"both", "dolp", "aolp"}:
            raise ValueError(f"Unknown refine_components={refine_components!r}")
        widths = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        self.input = nn.Conv2d(3 + 3 * num_coarse, widths[0], 3, padding=1)
        self.encoders = nn.ModuleList([ResidualBlock(width) for width in widths])
        self.downsamples = nn.ModuleList(
            [nn.Conv2d(widths[i], widths[i + 1], 3, stride=2, padding=1) for i in range(3)]
        )
        self.upsamples = nn.ModuleList(
            [nn.Conv2d(widths[i], widths[i - 1], 3, padding=1) for i in range(3, 0, -1)]
        )
        self.decoders = nn.ModuleList(
            [ResidualBlock(widths[i - 1] * 2) for i in range(3, 0, -1)]
        )
        self.reductions = nn.ModuleList(
            [nn.Conv2d(widths[i - 1] * 2, widths[i - 1], 1) for i in range(3, 0, -1)]
        )
        self.output_norm = nn.GroupNorm(_group_count(widths[0]), widths[0])
        self.output_conv = nn.Conv2d(widths[0], 3, 3, padding=1)
        self.gate_conv = nn.Conv2d(widths[0], 2, 3, padding=1) if gated else None
        # Begin as the unchanged diffusion predictor. This prevents a random
        # refiner initialization from destroying an already-useful coarse map.
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)
        if self.gate_conv is not None:
            nn.init.zeros_(self.gate_conv.weight)
            nn.init.zeros_(self.gate_conv.bias)
        self.num_coarse = int(num_coarse)
        self.base_index = int(base_index)
        self.residual_scale = float(residual_scale)
        self.gated = bool(gated)
        self.refine_components = refine_components

    def forward(self, rgb: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        expected = 3 * self.num_coarse
        if coarse.shape[1] != expected:
            raise ValueError(f"Expected {expected} coarse channels, got {coarse.shape[1]}")
        base = coarse[:, 3 * self.base_index : 3 * (self.base_index + 1)]
        value = self.input(torch.cat((rgb, coarse), dim=1))
        skips = []
        for index, encoder in enumerate(self.encoders):
            value = encoder(value)
            skips.append(value)
            if index < len(self.downsamples):
                value = self.downsamples[index](value)
        for upsample, decoder, reduction, skip in zip(
            self.upsamples, self.decoders, self.reductions, reversed(skips[:-1])
        ):
            value = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            value = upsample(value)
            value = decoder(torch.cat((value, skip), dim=1))
            value = reduction(value)
        features = F.silu(self.output_norm(value))
        residual = torch.tanh(self.output_conv(features))
        if self.gate_conv is None:
            prediction = base + self.residual_scale * residual
        else:
            # Independent gates let the model accept a useful DoLP correction
            # without also disturbing the already-strong SD2.1 AoLP vector.
            gates = torch.sigmoid(self.gate_conv(features))
            dolp = base[:, :1] + self.residual_scale * gates[:, :1] * residual[:, :1]
            angle = base[:, 1:3] + self.residual_scale * gates[:, 1:2] * residual[:, 1:3]
            prediction = torch.cat((dolp, angle), dim=1)
        if self.refine_components == "dolp":
            return torch.cat((prediction[:, :1], base[:, 1:3]), dim=1)
        if self.refine_components == "aolp":
            return torch.cat((base[:, :1], prediction[:, 1:3]), dim=1)
        return prediction


class RotationCascadeRefiner(nn.Module):
    """U-Net refiner that predicts a cyclic AoLP rotation, not a raw vector offset."""

    def __init__(
        self,
        num_coarse: int,
        base_index: int = 0,
        base_channels: int = 32,
        residual_scale: float = 0.5,
        gated: bool = True,
        refine_components: str = "both",
    ) -> None:
        super().__init__()
        if num_coarse < 1:
            raise ValueError("num_coarse must be at least one")
        if not 0 <= base_index < num_coarse:
            raise ValueError("base_index must select one of the coarse predictions")
        if refine_components not in {"both", "dolp", "aolp"}:
            raise ValueError(f"Unknown refine_components={refine_components!r}")
        if not 0.0 < residual_scale <= 1.0:
            raise ValueError("rotation residual_scale must be in (0, 1]")

        widths = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        self.input = nn.Conv2d(3 + 3 * num_coarse, widths[0], 3, padding=1)
        self.encoders = nn.ModuleList([ResidualBlock(width) for width in widths])
        self.downsamples = nn.ModuleList(
            [nn.Conv2d(widths[i], widths[i + 1], 3, stride=2, padding=1) for i in range(3)]
        )
        self.upsamples = nn.ModuleList(
            [nn.Conv2d(widths[i], widths[i - 1], 3, padding=1) for i in range(3, 0, -1)]
        )
        self.decoders = nn.ModuleList(
            [ResidualBlock(widths[i - 1] * 2) for i in range(3, 0, -1)]
        )
        self.reductions = nn.ModuleList(
            [nn.Conv2d(widths[i - 1] * 2, widths[i - 1], 1) for i in range(3, 0, -1)]
        )
        self.output_norm = nn.GroupNorm(_group_count(widths[0]), widths[0])
        # Channel 0 is an encoded-DoLP residual. Channel 1 is a bounded
        # rotation of the double-angle AoLP vector.
        self.output_conv = nn.Conv2d(widths[0], 2, 3, padding=1)
        self.gate_conv = nn.Conv2d(widths[0], 2, 3, padding=1) if gated else None
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)
        if self.gate_conv is not None:
            nn.init.zeros_(self.gate_conv.weight)
            nn.init.zeros_(self.gate_conv.bias)

        self.num_coarse = int(num_coarse)
        self.base_index = int(base_index)
        self.residual_scale = float(residual_scale)
        self.gated = bool(gated)
        self.refine_components = refine_components

    def forward(self, rgb: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        expected = 3 * self.num_coarse
        if coarse.shape[1] != expected:
            raise ValueError(f"Expected {expected} coarse channels, got {coarse.shape[1]}")
        base = coarse[:, 3 * self.base_index : 3 * (self.base_index + 1)]
        value = self.input(torch.cat((rgb, coarse), dim=1))
        skips = []
        for index, encoder in enumerate(self.encoders):
            value = encoder(value)
            skips.append(value)
            if index < len(self.downsamples):
                value = self.downsamples[index](value)
        for upsample, decoder, reduction, skip in zip(
            self.upsamples, self.decoders, self.reductions, reversed(skips[:-1])
        ):
            value = F.interpolate(
                value, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            value = upsample(value)
            value = decoder(torch.cat((value, skip), dim=1))
            value = reduction(value)

        features = F.silu(self.output_norm(value))
        residual = torch.tanh(self.output_conv(features))
        if self.gate_conv is None:
            gates = torch.ones_like(residual)
        else:
            gates = torch.sigmoid(self.gate_conv(features))

        dolp = (
            base[:, :1]
            + self.residual_scale * gates[:, :1] * residual[:, :1]
        )
        base_vector = base[:, 1:3]
        base_vector = base_vector / torch.linalg.vector_norm(
            base_vector, dim=1, keepdim=True
        ).clamp_min(1e-6)
        # residual_scale=0.5 permits up to +/-45 degrees of AoLP correction:
        # the represented vector angle is 2*AoLP, hence the factor of pi here.
        delta = math.pi * self.residual_scale * gates[:, 1:2] * residual[:, 1:2]
        cos_delta, sin_delta = torch.cos(delta), torch.sin(delta)
        cos_base, sin_base = base_vector[:, :1], base_vector[:, 1:2]
        angle = torch.cat(
            (
                cos_base * cos_delta - sin_base * sin_delta,
                sin_base * cos_delta + cos_base * sin_delta,
            ),
            dim=1,
        )
        prediction = torch.cat((dolp, angle), dim=1)
        if self.refine_components == "dolp":
            return torch.cat((prediction[:, :1], base[:, 1:3]), dim=1)
        if self.refine_components == "aolp":
            return torch.cat((base[:, :1], prediction[:, 1:3]), dim=1)
        return prediction


class LocalPolarizationRefiner(nn.Module):
    """Compact full-resolution refiner that avoids U-Net down/up-sampling."""

    def __init__(
        self,
        num_coarse: int,
        base_index: int = 0,
        base_channels: int = 64,
        residual_scale: float = 0.5,
        gated: bool = True,
        num_blocks: int = 8,
        refine_components: str = "both",
    ) -> None:
        super().__init__()
        if num_coarse < 1:
            raise ValueError("num_coarse must be at least one")
        if not 0 <= base_index < num_coarse:
            raise ValueError("base_index must select one of the coarse predictions")
        if num_blocks < 1:
            raise ValueError("num_blocks must be positive")
        if refine_components not in {"both", "dolp", "aolp"}:
            raise ValueError(f"Unknown refine_components={refine_components!r}")
        self.input = nn.Conv2d(3 + 3 * num_coarse, base_channels, 3, padding=1)
        dilation_cycle = (1, 2, 4, 8, 4, 2)
        self.blocks = nn.ModuleList(
            [
                DilatedResidualBlock(
                    base_channels, dilation_cycle[index % len(dilation_cycle)]
                )
                for index in range(num_blocks)
            ]
        )
        self.output_norm = nn.GroupNorm(_group_count(base_channels), base_channels)
        self.output_conv = nn.Conv2d(base_channels, 3, 3, padding=1)
        self.gate_conv = (
            nn.Conv2d(base_channels, 2, 3, padding=1) if gated else None
        )
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)
        if self.gate_conv is not None:
            nn.init.zeros_(self.gate_conv.weight)
            nn.init.zeros_(self.gate_conv.bias)
        self.num_coarse = int(num_coarse)
        self.base_index = int(base_index)
        self.residual_scale = float(residual_scale)
        self.gated = bool(gated)
        self.num_blocks = int(num_blocks)
        self.refine_components = refine_components

    def forward(self, rgb: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        expected = 3 * self.num_coarse
        if coarse.shape[1] != expected:
            raise ValueError(f"Expected {expected} coarse channels, got {coarse.shape[1]}")
        base = coarse[:, 3 * self.base_index : 3 * (self.base_index + 1)]
        value = self.input(torch.cat((rgb, coarse), dim=1))
        for block in self.blocks:
            value = block(value)
        features = F.silu(self.output_norm(value))
        residual = torch.tanh(self.output_conv(features))
        if self.gate_conv is None:
            prediction = base + self.residual_scale * residual
        else:
            gates = torch.sigmoid(self.gate_conv(features))
            dolp = base[:, :1] + self.residual_scale * gates[:, :1] * residual[:, :1]
            angle = base[:, 1:3] + self.residual_scale * gates[:, 1:2] * residual[:, 1:3]
            prediction = torch.cat((dolp, angle), dim=1)
        if self.refine_components == "dolp":
            return torch.cat((prediction[:, :1], base[:, 1:3]), dim=1)
        if self.refine_components == "aolp":
            return torch.cat((base[:, :1], prediction[:, 1:3]), dim=1)
        return prediction


class LayerNorm2d(nn.Module):
    """Channel-wise layer normalization used by NAFNet restoration blocks."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = float(eps)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        mean = value.mean(dim=1, keepdim=True)
        variance = (value - mean).square().mean(dim=1, keepdim=True)
        normalized = (value - mean) * torch.rsqrt(variance + self.eps)
        return normalized * self.weight + self.bias


class SimpleGate(nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        first, second = value.chunk(2, dim=1)
        return first * second


class NAFBlock(nn.Module):
    """Nonlinear-activation-free image-restoration block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        expanded = channels * 2
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, expanded, 1)
        self.depthwise = nn.Conv2d(
            expanded, expanded, 3, padding=1, groups=expanded
        )
        self.gate1 = SimpleGate()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1),
        )
        self.conv2 = nn.Conv2d(channels, channels, 1)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

        self.norm2 = LayerNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, expanded, 1)
        self.gate2 = SimpleGate()
        self.conv4 = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        residual = self.norm1(value)
        residual = self.conv1(residual)
        residual = self.depthwise(residual)
        residual = self.gate1(residual)
        residual = residual * self.channel_attention(residual)
        residual = self.conv2(residual)
        value = value + self.beta * residual

        residual = self.norm2(value)
        residual = self.conv3(residual)
        residual = self.gate2(residual)
        residual = self.conv4(residual)
        return value + self.gamma * residual


class NAFPolarizationRefiner(nn.Module):
    """Multi-scale NAFNet-style refiner for restoration without dilation grids."""

    def __init__(
        self,
        num_coarse: int,
        base_index: int = 0,
        base_channels: int = 24,
        residual_scale: float = 0.5,
        gated: bool = True,
        refine_components: str = "both",
    ) -> None:
        super().__init__()
        if num_coarse < 1:
            raise ValueError("num_coarse must be at least one")
        if not 0 <= base_index < num_coarse:
            raise ValueError("base_index must select one of the coarse predictions")
        if base_channels < 8:
            raise ValueError("base_channels must be at least eight")
        if refine_components not in {"both", "dolp", "aolp"}:
            raise ValueError(f"Unknown refine_components={refine_components!r}")

        encoder_blocks = (2, 2, 4)
        decoder_blocks = (2, 2, 2)
        middle_blocks = 6
        self.intro = nn.Conv2d(3 + 3 * num_coarse, base_channels, 3, padding=1)
        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        channels = base_channels
        for count in encoder_blocks:
            self.encoders.append(
                nn.Sequential(*(NAFBlock(channels) for _ in range(count)))
            )
            self.downsamples.append(
                nn.Sequential(
                    nn.AvgPool2d(2, stride=2),
                    nn.Conv2d(channels, channels * 2, 1),
                )
            )
            channels *= 2
        self.middle = nn.Sequential(
            *(NAFBlock(channels) for _ in range(middle_blocks))
        )
        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for count in decoder_blocks:
            self.upsamples.append(
                nn.Conv2d(channels, channels // 2, 3, padding=1)
            )
            channels //= 2
            self.decoders.append(
                nn.Sequential(*(NAFBlock(channels) for _ in range(count)))
            )

        self.output_conv = nn.Conv2d(base_channels, 3, 3, padding=1)
        self.gate_conv = (
            nn.Conv2d(base_channels, 2, 3, padding=1) if gated else None
        )
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)
        if self.gate_conv is not None:
            nn.init.zeros_(self.gate_conv.weight)
            nn.init.constant_(self.gate_conv.bias, -2.0)

        self.num_coarse = int(num_coarse)
        self.base_index = int(base_index)
        self.residual_scale = float(residual_scale)
        self.gated = bool(gated)
        self.refine_components = refine_components
        self.padder_size = 2 ** len(encoder_blocks)

    def forward(self, rgb: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        expected = 3 * self.num_coarse
        if coarse.shape[1] != expected:
            raise ValueError(f"Expected {expected} coarse channels, got {coarse.shape[1]}")
        height, width = rgb.shape[-2:]
        pad_bottom = (self.padder_size - height % self.padder_size) % self.padder_size
        pad_right = (self.padder_size - width % self.padder_size) % self.padder_size
        if pad_bottom or pad_right:
            rgb = F.pad(rgb, (0, pad_right, 0, pad_bottom), mode="replicate")
            coarse = F.pad(coarse, (0, pad_right, 0, pad_bottom), mode="replicate")

        base = coarse[:, 3 * self.base_index : 3 * (self.base_index + 1)]
        value = self.intro(torch.cat((rgb, coarse), dim=1))
        skips = []
        for encoder, downsample in zip(self.encoders, self.downsamples):
            value = encoder(value)
            skips.append(value)
            value = downsample(value)
        value = self.middle(value)
        for upsample, decoder, skip in zip(
            self.upsamples, self.decoders, reversed(skips)
        ):
            value = F.interpolate(
                value, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            value = decoder(upsample(value) + skip)

        residual = torch.tanh(self.output_conv(value))
        if self.gate_conv is None:
            gates = torch.ones(
                value.shape[0], 2, *value.shape[-2:],
                dtype=value.dtype, device=value.device,
            )
        else:
            gates = torch.sigmoid(self.gate_conv(value))

        # Apply the DoLP correction in tanh/logit space. This remains bounded
        # and differentiable instead of relying on a hard clamp after an
        # additive residual.
        base_dolp_latent = torch.atanh(base[:, :1].clamp(-0.999999, 0.999999))
        dolp = torch.tanh(
            base_dolp_latent
            + self.residual_scale * gates[:, :1] * residual[:, :1]
        )
        angle = (
            base[:, 1:3]
            + self.residual_scale * gates[:, 1:2] * residual[:, 1:3]
        )
        prediction = torch.cat((dolp, angle), dim=1)
        if self.refine_components == "dolp":
            prediction = torch.cat((prediction[:, :1], base[:, 1:3]), dim=1)
        elif self.refine_components == "aolp":
            prediction = torch.cat((base[:, :1], prediction[:, 1:3]), dim=1)
        return prediction[..., :height, :width]


def build_cascade_refiner(
    architecture: str,
    num_coarse: int,
    base_index: int,
    base_channels: int,
    residual_scale: float,
    gated: bool,
    local_blocks: int = 8,
    refine_components: str = "both",
) -> nn.Module:
    if architecture == "unet":
        return CascadePolarizationRefiner(
            num_coarse,
            base_index,
            base_channels,
            residual_scale,
            gated=gated,
            refine_components=refine_components,
        )
    if architecture == "rotation_unet":
        return RotationCascadeRefiner(
            num_coarse,
            base_index,
            base_channels,
            residual_scale,
            gated=gated,
            refine_components=refine_components,
        )
    if architecture == "local":
        return LocalPolarizationRefiner(
            num_coarse,
            base_index,
            base_channels,
            residual_scale,
            gated=gated,
            num_blocks=local_blocks,
            refine_components=refine_components,
        )
    if architecture == "nafnet":
        return NAFPolarizationRefiner(
            num_coarse,
            base_index,
            base_channels,
            residual_scale,
            gated=gated,
            refine_components=refine_components,
        )
    raise ValueError(f"Unknown refiner architecture: {architecture!r}")


def project_model_encoding(prediction: torch.Tensor) -> torch.Tensor:
    dolp = prediction[:, :1].clamp(-1.0, 1.0)
    vector = prediction[:, 1:3]
    vector = vector / torch.linalg.vector_norm(vector, dim=1, keepdim=True).clamp_min(1e-6)
    return torch.cat((dolp, vector), dim=1)
