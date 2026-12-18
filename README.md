<div align="center">

# DensePol: Dense-Angle Polarization Dataset for Learning-Based Polarimetric Vision

**WACV 2027 · Evaluation & Dataset Track**

Param Sangani<sup>1</sup> &nbsp; Ahmad Moori<sup>1</sup> &nbsp; Erik Blasch<sup>2</sup> &nbsp; Guna Seetharaman<sup>3</sup> &nbsp; Hadi AliAkbarpour<sup>1</sup>

<sup>1</sup>Saint Louis University &nbsp; <sup>2</sup>MOVEJ Analytics &nbsp; <sup>3</sup>U.S. Naval Research Laboratory

[![Project page](https://img.shields.io/badge/Project-Page-2ea44f.svg)](https://slu-airlab.github.io/DensePol/)
[![Paper](https://img.shields.io/badge/arXiv-2609.09359-b31b1b.svg)](https://arxiv.org/abs/2609.09359)
[![Dataset](https://img.shields.io/badge/Dataset-v1.0-blue.svg)](https://github.com/SLU-AIRLab/DensePol/releases/tag/dataset-v1.0)
[![Weights](https://img.shields.io/badge/Weights-v1.0.0-blue.svg)](https://github.com/SLU-AIRLab/DensePol/releases/tag/v1.0.0)
[![Code license: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)

<img src="assets/teaser.jpg" width="85%" alt="The DensePol capture rig, a stack of 180 polarizer views taken one degree apart, and the resulting RGB image with dense DoLP and AoLP maps">

</div>

## Overview

DensePol pairs ordinary RGB photos with polarization references measured at
**180 polarizer angles**, one every degree. Most polarization datasets use
four angles. Sampling this densely makes the reference far more stable. The
AoLP deviation drops from 13.36° with four angles to 2.21°.

The dataset has **2,018 RGB and polarization pairs** at 1250 × 1250 pixels.
This repository holds the dataset tools and the two-stage model from the
paper. Stage I is a one-step diffusion predictor built on Stable Diffusion 2.1
that turns an RGB image into DoLP and AoLP maps. Stage II is a small refiner
that sharpens DoLP and leaves AoLP unchanged.

## Installation

You need Python 3.10 or 3.11 and an NVIDIA GPU with CUDA for inference and
training. The dataset tools and unit tests also run on a CPU.

```bash
git clone https://github.com/SLU-AIRLab/DensePol.git
cd DensePol

conda create -n densepol python=3.10 -y
conda activate densepol

# Install PyTorch 2.6 for your CUDA version first (see pytorch.org), then:
pip install -r requirements.txt
```

The model also needs the **Stable Diffusion 2.1 base** weights, which you
download separately under their own license. The official
`stabilityai/stable-diffusion-2-1-base` repository is no longer public on
Hugging Face. DensePol was trained from the mirror
[`Manojb/stable-diffusion-2-1-base`](https://huggingface.co/Manojb/stable-diffusion-2-1-base)
at the revision pinned below. Point `BASE_MODEL` at the downloaded folder. It
must contain `vae/`, `unet/`, `scheduler/`, `tokenizer/` and `text_encoder/`.
The depth-conditioned SD2 checkpoint will not work.

```bash
huggingface-cli download Manojb/stable-diffusion-2-1-base \
  --revision 0094d483a120f3f33dafbd187ea4aa60d10de75c \
  --include "model_index.json" "scheduler/*" "tokenizer/*" "*/config.json" \
            "text_encoder/model.safetensors" "unet/diffusion_pytorch_model.safetensors" \
            "vae/diffusion_pytorch_model.safetensors" \
  --local-dir stable-diffusion-2-1-base
export BASE_MODEL=$PWD/stable-diffusion-2-1-base
```

## Download

| Resource | Link |
|---|---|
| Paper | [arXiv:2609.09359](https://arxiv.org/abs/2609.09359) |
| Dataset: 2,018 image pairs (about 11.7 GB) and their 180-angle sweeps (about 367 GB) | [GitHub release dataset-v1.0](https://github.com/SLU-AIRLab/DensePol/releases/tag/dataset-v1.0) |
| Pretrained weights (Stage I and Stage II) | [GitHub release v1.0.0](https://github.com/SLU-AIRLab/DensePol/releases/tag/v1.0.0) |

Put the downloads in these folders inside the repository:

```text
data/processed/
├── train/  RGB/  Polarized_encoded/
├── val/    RGB/  Polarized_encoded/
├── test/   RGB/  Polarized_encoded/
└── manifest.csv
checkpoints/
├── base_step075000.pt     Stage I
└── dolp_step010000.pt     Stage II
```

To fetch the weights:

```bash
mkdir -p checkpoints
for f in base_step075000.pt dolp_step010000.pt; do
  curl -L -o checkpoints/$f https://github.com/SLU-AIRLab/DensePol/releases/download/v1.0.0/$f
done
```

To fetch the image pairs (training and evaluation do not need the sweeps):

```bash
mkdir -p data/downloads data/processed
cd data/downloads
base=https://github.com/SLU-AIRLab/DensePol/releases/download/dataset-v1.0
curl -LO $base/SHA256SUMS
for f in $(awk '{print $2}' SHA256SUMS | grep '^densepol-pairs-.*\.tar$'); do curl -LO $base/$f; done
sha256sum -c --ignore-missing SHA256SUMS
for f in densepol-pairs-*.tar; do tar -xf $f -C ../processed; done
cd ../..
```

The [release notes](https://github.com/SLU-AIRLab/DensePol/releases/tag/dataset-v1.0) explain how to get the sweeps.

## Quick start

Run both stages on the example image that ships with the repository:

```bash
bash scripts/predict.sh examples/train_sample/RGB outputs/demo
```

Stage I results go to `outputs/demo/base/` and the refined results go to
`outputs/demo/refined/`. To use your own photos, pass any folder of `.png`
images instead of `examples/train_sample/RGB`.

## Reading the polarization files

Each target and prediction is a PNG that stores polarization in its color
channels: red is DoLP, green is `(cos 2φ + 1) / 2` and blue is `(sin 2φ + 1) / 2`,
where φ is the AoLP. OpenCV loads channels in BGR order, so decode like this:

```python
import cv2
import numpy as np

bgr = cv2.imread("Polarized_encoded/example.png").astype(np.float32) / 255.0
dolp = bgr[..., 2]                                   # 0 to 1
cos2, sin2 = 2 * bgr[..., 1] - 1, 2 * bgr[..., 0] - 1
aolp = (0.5 * np.arctan2(sin2, cos2)) % np.pi        # radians, 0 to π
```

The [data card](docs/DATASET.md) covers the encoding in full.

## Evaluate on the test set

```bash
bash scripts/predict.sh data/processed/test/RGB outputs/test
bash scripts/evaluate_test.sh data/processed outputs/test/refined outputs/evaluation
```

This reports DoLP and AoLP error at full resolution. The comparison table in
the paper (25.24 dB PSNR, 0.618 SSIM, 19.71° AoLP MAE) uses a different
protocol at 256 × 256 on Stage I output, implemented in `scripts/evaluate_paper256.py`.
Numbers from the two protocols should not be compared with each other.
[REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) explains both.

## Training

```bash
# Stage I: diffusion predictor (selected checkpoint is step 75k)
python tools/train_stage1_history.py --data-root data/processed \
  --output-dir outputs/stage1 --base-model "$BASE_MODEL"

# Cache Stage I predictions for the refiner
bash scripts/cache_training_predictions.sh data/processed outputs/coarse_cache \
  outputs/stage1/checkpoints/model_step075000.pt

# Stage II: DoLP refiner
python tools/run_recipe.py stage2_dolp --data-root data/processed \
  --output-dir outputs/stage2_dolp --coarse-root outputs/coarse_cache
```

Stage I replays the learning-rate schedule of the original run, which was
resumed several times. Checkpoints are chosen on the 226 validation images
and never on the test set. The full recipes live in `configs/`.

## Method

<p align="center">
  <img src="assets/architecture.png" width="95%" alt="DensePol Stage I architecture: an RGB image is encoded, passed through a fine-tuned SD2.1 U-Net with a timestep-conditioned adapter aligned to a frozen teacher U-Net, and decoded into dense DoLP and AoLP maps">
</p>

Stage I fine-tunes a Stable Diffusion 2.1 U-Net to predict encoded
polarization in a single step. A timestep-conditioned adapter aligns its
features with a frozen teacher U-Net during training. Stage II feeds the RGB
image and the Stage I prediction through a lightweight full-resolution network
that adds a gated correction to DoLP. Details are in the
[paper](https://arxiv.org/abs/2609.09359).

## Repository layout

```text
densepol/               Model code: stage1/ (SD2.1 predictor), stage2/ (DoLP refiner)
scripts/                Training, prediction and evaluation entry points
configs/                Training recipes for both stages and ablations
tools/                  Dataset preparation, polarization fitting and small utilities
experiments/            Paper experiments: angular/, label_density/, baselines/, deepsfp/
third_party/cleandift/  SD2.1 U-Net and adapter layers from CleanDIFT (not MIT)
manifests/              Capture and sample metadata
results/                Saved metrics behind the paper's tables
examples/               One sample image pair for a quick test
docs/                   Dataset card, schema, acquisition notes, reproducibility
assets/                 Figures used in this README
```

## More documentation

- [Dataset card](docs/DATASET.md) covers splits, encoding and known limits.
- [Manifest schema](docs/SCHEMA.md) describes every column in the CSV files.
- [Acquisition notes](docs/ACQUISITION.md) describe the capture rig, timing and the angular study.
- [Reproducibility](docs/REPRODUCIBILITY.md) gives the exact training settings and evaluation protocols.
- [Baselines](experiments/baselines/README.md) and [DeepSfP](experiments/deepsfp/README.md) explain the comparison experiments.

To rerun the angular-sampling analysis on raw captures:

```bash
python experiments/angular/analyze.py --run-root /path/to/pose_dataset_run \
  --dome-root /path/to/additional_dataset_dome --source both --out outputs/angular
python experiments/angular/aggregate.py --results outputs/angular --bootstrap 5000
```

## Citation

If DensePol helps your work, please cite:

```bibtex
@inproceedings{sangani2027densepol,
  title     = {DensePol: Dense-Angle Polarization Dataset for Learning-Based Polarimetric Vision},
  author    = {Sangani, Param and Moori, Ahmad and Blasch, Erik and Seetharaman, Guna and AliAkbarpour, Hadi},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## License

DensePol's own code is released under the [MIT License](LICENSE). Files from
other projects keep their original licenses, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). In particular, the three
files in `third_party/cleandift/src/` come unchanged from CleanDIFT, which has
no license, so they are not covered by the MIT License. The pretrained DensePol
weights are fine-tuned from Stable Diffusion 2.1 and released under the
CreativeML Open RAIL++-M License, including its use restrictions; the license
text is attached to the release. The Stable Diffusion 2.1 base weights are not
included and come with their own license.

## Acknowledgments

This work was supported by the Air Force Office of Scientific Research under
award FA9550-22-1-0406. It used the TGI RAILs compute and data resources,
supported by the National Science Foundation (Award OAC-2232860) and the
Taylor Geospatial Institute.
