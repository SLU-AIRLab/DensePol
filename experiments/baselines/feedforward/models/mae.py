"""MAE-ViT backbone, vendored & adapted for RGB->Stokes (paper's MAE baseline).

A ViT-Base/16 encoder (optionally initialized from MAE self-supervised or
ImageNet weights via timm) followed by a lightweight transformer decoder that
predicts patch*patch*out_channels and unpatchifies to a dense Stokes map. This
mirrors the paper's recipe: take the pretrained MAE encoder/decoder and widen
the final predictor projection to the desired output channels. The whole net is
fine-tuned end-to-end. Returns RAW channels (shared wrapper normalizes).

Requires inputs sized to a multiple of patch (16); 256x256 -> 16x16=256 tokens.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    from timm.models.vision_transformer import Block
    _HAS_TIMM = True
except Exception:                                       # pragma: no cover
    _HAS_TIMM = False


class MAEStokes(nn.Module):
    def __init__(self, in_chans=3, out_chans=2, img_size=256, patch=16, vit="base",
                 pretrained=True, mae_ckpt=None, use_checkpoint=False,
                 dec_dim=512, dec_depth=8, dec_heads=16):
        super().__init__()
        if not _HAS_TIMM:
            raise ImportError("MAE backbone needs timm (pip install timm).")
        self.patch, self.out_chans, self.img_size = patch, out_chans, img_size

        # ViT-{base,large}/16 encoder. The paper uses ViT-Large (24 enc blocks,
        # ~330M) initialized from MAE self-supervised weights. pretrained=True
        # pulls ImageNet weights; pass --mae_ckpt for official MAE weights.
        self.vit = timm.create_model(
            f"vit_{vit}_patch16_224", pretrained=(pretrained and mae_ckpt is None),
            img_size=img_size, num_classes=0)
        enc_dim = self.vit.embed_dim
        if mae_ckpt:
            self._load_mae(mae_ckpt)

        # ViT-L at 512 (1024 tokens) does not fit an L40S without this: timm
        # recomputes block activations in the backward pass instead of storing them.
        if use_checkpoint:
            self.vit.set_grad_checkpointing(True)
        n = (img_size // patch) ** 2
        self.decoder_embed = nn.Linear(enc_dim, dec_dim)
        self.decoder_pos = nn.Parameter(torch.zeros(1, n, dec_dim))
        self.decoder_blocks = nn.ModuleList(
            [Block(dec_dim, dec_heads, 4.0, qkv_bias=True) for _ in range(dec_depth)])
        self.decoder_norm = nn.LayerNorm(dec_dim)
        self.pred = nn.Linear(dec_dim, patch * patch * out_chans)
        nn.init.trunc_normal_(self.decoder_pos, std=0.02)

    def _interp_pos_embed(self, sd):
        """Bicubic-resize a 224-res checkpoint pos_embed to this model's grid."""
        if "pos_embed" not in sd:
            return
        pe = sd["pos_embed"]
        dim = pe.shape[-1]
        num_patches = self.vit.patch_embed.num_patches
        extra = self.vit.pos_embed.shape[-2] - num_patches          # cls tokens
        orig = int(round((pe.shape[-2] - extra) ** 0.5))
        new = int(round(num_patches ** 0.5))
        if orig == new:
            return
        cls = pe[:, :extra]
        grid = pe[:, extra:].reshape(1, orig, orig, dim).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(new, new), mode="bicubic", align_corners=False)
        grid = grid.permute(0, 2, 3, 1).reshape(1, new * new, dim)
        sd["pos_embed"] = torch.cat([cls, grid], dim=1)

    def _load_mae(self, path):
        sd = torch.load(path, map_location="cpu")
        sd = sd.get("model", sd)
        sd = {k: v for k, v in sd.items()
              if not k.startswith("decoder") and k != "mask_token"}   # encoder only
        self._interp_pos_embed(sd)
        model_sd = self.vit.state_dict()
        clean = {k: v for k, v in sd.items() if k in model_sd and v.shape == model_sd[k].shape}
        dropped = [k for k in sd if k not in clean]
        missing, unexpected = self.vit.load_state_dict(clean, strict=False)
        print(f"[MAE] loaded encoder from {path} | matched={len(clean)} "
              f"shape_dropped={dropped} missing={len(missing)} unexpected={len(unexpected)}")

    def _encode(self, x):
        v = self.vit
        x = v.patch_embed(x)
        cls = v.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], 1)
        x = v.pos_drop(x + v.pos_embed)
        x = v.blocks(x)
        x = v.norm(x)
        return x[:, 1:]                                   # drop cls -> (B,N,D)

    def _unpatchify(self, x):
        B, N, _ = x.shape
        p, oc = self.patch, self.out_chans
        h = w = int(N ** 0.5)
        x = x.reshape(B, h, w, p, p, oc)
        x = torch.einsum("bhwpqc->bchpwq", x)
        return x.reshape(B, oc, h * p, w * p)

    def forward(self, inp):
        x = self._encode(inp)
        x = self.decoder_embed(x) + self.decoder_pos
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.pred(self.decoder_norm(x))
        return self._unpatchify(x)                        # raw out_channels
