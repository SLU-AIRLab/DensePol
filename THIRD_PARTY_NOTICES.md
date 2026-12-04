# Third-party notices

DensePol's own code is released under the MIT License (see `LICENSE`). The
files listed below come from other projects. They keep their original licenses
and attributions, and DensePol's MIT License does not relicense them. Each
upstream license text ships next to the code it covers. Please cite the
original papers alongside DensePol when you use these files.

## `third_party/cleandift/src/` (from CleanDIFT, via D³-Predictor)

`layers.py`, `min_sd21.py` and `utils.py` are byte-identical to `src/` in
[CleanDIFT](https://github.com/CompVis/cleandift) (Stracke et al.), which
[D³-Predictor](https://github.com/X-GenGroup/D3-Predictor) (Xia et al.) also
ships. Neither repository includes a license file, so these three files are
**not** covered by DensePol's MIT License and remain under their authors'
terms. They are included unchanged, with attribution, so that the released
model can be run and reproduced.

- `min_sd21.py` is a minimal Stable Diffusion U-Net by Simo Ryu, adapted for
  SD2.1 by Nick Stracke and derived from Hugging Face diffusers. Its header
  states the Apache-2.0 license; a copy is in
  `third_party/cleandift/LICENSE-diffusers-Apache-2.0`.
- `layers.py` is largely derived from the hourglass diffusion transformer
  layers of [k-diffusion](https://github.com/crowsonkb/k-diffusion) (MIT
  License, Copyright (c) 2022 Katherine Crowson; copy in
  `third_party/cleandift/LICENSE-k-diffusion`), with modifications by the
  CleanDIFT authors.
- `utils.py` contains small helper functions from CleanDIFT.

If the CleanDIFT or D³-Predictor authors publish a license, or ask for these
files to be removed, this notice and the repository will be updated.

## Baselines and downstream experiment

| File | Origin | License | License text |
|---|---|---|---|
| `experiments/baselines/feedforward/models/_uformer_official_src.py` (verbatim) and `uformer_official.py` (adapter) | Uformer, Wang et al., CVPR 2022, [ZhendongWang6/Uformer](https://github.com/ZhendongWang6/Uformer) | MIT | `experiments/baselines/feedforward/models/LICENSE-Uformer` |
| `experiments/baselines/feedforward/models/restormer.py` | Restormer, Zamir et al., CVPR 2022, [swz30/Restormer](https://github.com/swz30/Restormer) | MIT | `experiments/baselines/feedforward/models/LICENSE-Restormer` |
| `experiments/baselines/feedforward/models/nafnet.py` | NAFNet, Chen et al., ECCV 2022, [megvii-research/NAFNet](https://github.com/megvii-research/NAFNet) | MIT | `experiments/baselines/feedforward/models/LICENSE-NAFNet` |
| `experiments/deepsfp/deepsfp_model.py` | Deep Shape from Polarization, Ba et al., ECCV 2020, [UCLA-VMG/DeepSfP](https://github.com/UCLA-VMG/DeepSfP) | MIT | `experiments/deepsfp/LICENSE-DeepSfP` |

These files were adapted to predict polarization from RGB.

`experiments/baselines/feedforward/models/mae.py` is DensePol's own code (MIT). It builds
the encoder from [timm](https://github.com/huggingface/pytorch-image-models)
(Apache-2.0, installed separately) and follows the MAE recipe of He et al.,
CVPR 2022, without vendoring code from
[facebookresearch/mae](https://github.com/facebookresearch/mae). The official
MAE pretrained weights, which `--mae_ckpt` can load, are released under
CC BY-NC 4.0 and may not be used commercially.

## Pretrained models and libraries

- Stable Diffusion 2.1 base is obtained separately and is not redistributed
  here. It is licensed under the CreativeML Open RAIL++-M License. DensePol's
  fine-tuned weights derive from it and are released under the same terms,
  including its use restrictions.
- diffusers, transformers, timm, PyTorch and the other dependencies in
  `requirements*.txt` are installed separately under their own licenses.

## Not included

No pretrained backbone weights and no third-party datasets are distributed
here. The DeepSfP dataset, PolarAnything and GenPolar must be obtained from
their original sources under their own terms.
