"""Restormer (Zamir et al., CVPR 2022), vendored & adapted for RGB->Stokes.

Faithful re-implementation of the official architecture (MDTA + GDFN
transformer blocks in a 4-level U-Net with pixel-(un)shuffle resampling),
written without the einops dependency. The final layer is widened to
out_channels and there is NO residual add to the input (input is 3-ch RGB,
output is 2-ch Stokes). Returns RAW channels; the shared wrapper normalizes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint_sequential


class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class Attention(nn.Module):
    """Multi-Dconv Head Transposed Attention (channel attention)."""

    def __init__(self, dim, num_heads, bias):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, 1, 1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        hd = self.num_heads
        q = q.reshape(b, hd, c // hd, h * w)
        k = k.reshape(b, hd, c // hd, h * w)
        v = v.reshape(b, hd, c // hd, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = out.reshape(b, c, h, w)
        return self.project_out(out)


class FeedForward(nn.Module):
    """Gated-Dconv Feed-Forward Network."""

    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


def Downsample(n):
    return nn.Sequential(nn.Conv2d(n, n // 2, 3, 1, 1, bias=False), nn.PixelUnshuffle(2))


def Upsample(n):
    return nn.Sequential(nn.Conv2d(n, n * 2, 3, 1, 1, bias=False), nn.PixelShuffle(2))


class Restormer(nn.Module):
    def __init__(self, inp_channels=3, out_channels=2, dim=48,
                 num_blocks=(4, 6, 6, 8), num_refinement_blocks=4,
                 heads=(1, 2, 4, 8), ffn_expansion_factor=2.66, bias=False,
                 use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.patch_embed = nn.Conv2d(inp_channels, dim, 3, 1, 1, bias=bias)

        def stage(d, h, n):
            return nn.Sequential(*[TransformerBlock(d, h, ffn_expansion_factor, bias) for _ in range(n)])

        self.encoder_level1 = stage(dim, heads[0], num_blocks[0])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = stage(dim * 2, heads[1], num_blocks[1])
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = stage(dim * 4, heads[2], num_blocks[2])
        self.down3_4 = Downsample(dim * 4)
        self.latent = stage(dim * 8, heads[3], num_blocks[3])

        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.decoder_level3 = stage(dim * 4, heads[2], num_blocks[2])
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = stage(dim * 2, heads[1], num_blocks[1])
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = stage(dim * 2, heads[0], num_blocks[0])
        self.refinement = stage(dim * 2, heads[0], num_refinement_blocks)
        self.output = nn.Conv2d(dim * 2, out_channels, 3, 1, 1, bias=bias)

    def _run(self, stage, x):
        if self.use_checkpoint and self.training and x.requires_grad:
            return checkpoint_sequential(stage, len(stage), x, use_reentrant=False)
        return stage(x)

    def forward(self, inp):
        e1 = self._run(self.encoder_level1, self.patch_embed(inp))
        e2 = self._run(self.encoder_level2, self.down1_2(e1))
        e3 = self._run(self.encoder_level3, self.down2_3(e2))
        latent = self._run(self.latent, self.down3_4(e3))

        d3 = self.up4_3(latent)
        d3 = self._run(self.decoder_level3, self.reduce_chan_level3(torch.cat([d3, e3], 1)))
        d2 = self.up3_2(d3)
        d2 = self._run(self.decoder_level2, self.reduce_chan_level2(torch.cat([d2, e2], 1)))
        d1 = self.up2_1(d2)
        d1 = self._run(self.decoder_level1, torch.cat([d1, e1], 1))
        d1 = self._run(self.refinement, d1)
        return self.output(d1)   # raw out_channels, no input residual
