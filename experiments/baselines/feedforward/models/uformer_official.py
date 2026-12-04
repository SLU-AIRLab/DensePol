"""Official Uformer (Wang et al., CVPR 2022) — RGB->Stokes adapter.

The full official architecture is vendored verbatim in _uformer_official_src.py.
This thin subclass keeps it byte-for-byte intact (so param counts match the
paper's Table 4) and only:
  - sets input channels = 3 (RGB) via dd_in, output channels = out_chans (2)
    via in_chans (the official model decouples these),
  - disables the official input residual `x + y` (which assumes in==out
    channels) by zeroing self.dd_in after construction.

Default config = paper's Uformer (Table 4 = 5.3M): embed_dim=16 + modulator,
i.e. the official "Uformer-T". Returns RAW channels; the shared ModelWrapper in
models/__init__.py applies the (raw, by default) output head.
"""

from ._uformer_official_src import Uformer


class UformerStokes(Uformer):
    def __init__(self, out_chans=2, img_size=256, embed_dim=16,
                 depths=(2, 2, 2, 2, 2, 2, 2, 2, 2),
                 num_heads=(1, 2, 4, 8, 16, 16, 8, 4, 2),
                 win_size=8, modulator=True, use_checkpoint=False):
        super().__init__(
            img_size=img_size, dd_in=3, in_chans=out_chans,
            embed_dim=embed_dim, depths=list(depths), num_heads=list(num_heads),
            win_size=win_size, mlp_ratio=4.0, token_projection="linear",
            token_mlp="leff", modulator=modulator, shift_flag=True,
            use_checkpoint=use_checkpoint)
        self.dd_in = 0   # disable RGB residual: input is 3-ch, output is out_chans
