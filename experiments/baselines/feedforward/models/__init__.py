"""Model registry for the RGB->Stokes benchmark.

Every backbone outputs RAW `out_ch` channels; ModelWrapper applies a single
shared Stokes head (tanh + DoLP<=1 magnitude clamp) so all models are compared
under an identical output parameterization. Add a model by registering a
builder in MODELS.
"""

import torch
import torch.nn as nn

from .nafnet import NAFNet
from .restormer import Restormer


def normalize_stokes(x):
    """Map raw channels to a physically valid normalized Stokes vector.

    tanh bounds each channel to [-1, 1]; the magnitude clamp enforces
    DoLP = sqrt(S1^2 + S2^2) <= 1. Generalizes to >2 channels (extra channels,
    e.g. S3, are only tanh-bounded).
    """
    x = torch.tanh(x)
    s = x[:, :2]
    mag = torch.sqrt(s[:, 0:1] ** 2 + s[:, 1:2] ** 2 + 1e-8)
    s = s / torch.clamp(mag, min=1.0)
    if x.shape[1] > 2:
        return torch.cat([s, x[:, 2:]], dim=1)
    return s


class ModelWrapper(nn.Module):
    """Wraps a backbone. `stokes_head=False` (default) returns RAW channels —
    matching the paper's main benchmark ("minimal modifications, avoiding
    additional priors", App. C). `stokes_head=True` applies the DensePol-style
    tanh + DoLP<=1 constraint."""

    def __init__(self, backbone, stokes_head=False):
        super().__init__()
        self.backbone = backbone
        self.stokes_head = stokes_head

    def forward(self, x):
        y = self.backbone(x)
        return normalize_stokes(y) if self.stokes_head else y


def _nafnet(out_ch, **kw):
    return NAFNet(in_channels=3, out_channels=out_ch, width=kw.get("width", 32))


def _restormer(out_ch, **kw):
    return Restormer(inp_channels=3, out_channels=out_ch, dim=kw.get("dim", 48),
                     use_checkpoint=kw.get("use_checkpoint", False))


def _uformer_official(out_ch, **kw):
    from .uformer_official import UformerStokes
    return UformerStokes(out_chans=out_ch, img_size=kw.get("img_size", 256),
                         embed_dim=kw.get("embed_dim", 16),
                         modulator=kw.get("modulator", True),
                         use_checkpoint=kw.get("use_checkpoint", False))


def _mae(out_ch, **kw):
    from .mae import MAEStokes
    return MAEStokes(in_chans=3, out_chans=out_ch, img_size=kw.get("img_size", 256),
                     vit=kw.get("vit", "base"),  # paper uses "large" (24 enc blocks, 330M)
                     pretrained=kw.get("pretrained", True), mae_ckpt=kw.get("mae_ckpt"),
                     use_checkpoint=kw.get("use_checkpoint", False))


MODELS = {
    "nafnet": _nafnet,
    "restormer": _restormer,
    "uformer_official": _uformer_official,  # official Uformer-T (5.3M, paper-faithful)
    "mae": _mae,
}


def build_model(name, out_ch=2, stokes_head=False, **kw):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Choices: {list(MODELS)}")
    return ModelWrapper(MODELS[name](out_ch, **kw), stokes_head=stokes_head)
