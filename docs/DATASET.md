# DensePol data card

## Contents

Each DensePol pair is an RGB image of a static scene, taken with the polarizer
removed, and a linear polarization reference fitted from a 180-angle polarizer
sweep of the same scene. The dataset is meant for RGB-to-polarization research.

| Source | Train | Validation | Test | Total pairs | Split grouping |
|---|---:|---:|---:|---:|---|
| Tabletop (`pool`) | 830 | 108 | 93 | 1,031 | Full-frame capture/pose |
| Multi-pose objects (`dome`) | 608 | 70 | 75 | 753 | Physical object |
| Outdoor (`additional`) | 130 | 45 | 29 | 204 | Timestamp-derived burst |
| Synthetic (`synth`) | 24 | 3 | 3 | 30 | Rendered scene |
| Total | 1,592 | 226 | 200 | 2,018 | 385 groups |

The indoor pairs come from 524 full captures (325 tabletop and 199
multi-pose). Each 2500×2500 capture is cut into 1250×1250 quadrants, and 521
captures contribute quadrants to the release: 322 tabletop and all 199
multi-pose. Each of the 204 outdoor pairs has its own 180-frame sweep, and the
30 synthetic pairs are renderings. So 2,018 counts image pairs, not
independent scenes or sweeps.

## Storage and encoding

All images are 1250×1250, three-channel, 8-bit PNGs: 4,036 files and about
11.73 GB. Indoor pairs are non-overlapping quadrants of 2500×2500 captures.
The dataset package lists every file with its checksum (see `SCHEMA.md`).

In RGB order, the target PNG channels are `[DoLP, (cos(2*AoLP)+1)/2,
(sin(2*AoLP)+1)/2]`; divide the integer values by 255. OpenCV reads the same
files in **BGR** order, so its channels are sine, cosine, DoLP.

The model works with `[2*DoLP-1, cos(2*AoLP), sin(2*AoLP)]`. Decode AoLP as
`0.5*atan2(sine, cosine)`. It is defined modulo π (180°), and negative values
can be wrapped into `[0, π)`. DoLP is dimensionless and lies in `[0, 1]`.
Because the cosine and sine channels are quantized, they may not lie exactly
on the unit circle, so use only their direction.

The reference is the **green channel** of the per-color polarization fit.
Luminance-weighted or color-averaged Stokes parameters give a different
reference, so say so if you use them.

## Splits and coverage

Splits hold out whole groups (see the table above). Test images therefore come
from captures not used in training, and the multi-pose test objects are
physically unseen. Tabletop props can reappear across different captures,
and outdoor test bursts may share locations, weather or lighting with
training bursts. The synthetic test set has only 3 images.

The metadata records each pair's source collection and its object and pose
groups. Material, roughness, refractive index, illumination geometry, light
spectrum and incident polarization are not annotated.

## Quality and limitations

The split is fixed and includes difficult examples. No image was removed
based on test error, relabeled, or moved between splits. Low-signal,
saturated and high-residual cases are documented rather than removed.

AoLP is poorly defined where DoLP is close to zero, so AoLP metrics are
masked: reference DoLP `>0.05` for the native evaluation and reconstructed
DoLP `>=0.05` for the paper's 256×256 comparison.

Agreement between angle subsets of the same sweep cannot detect a constant
angle offset or confirm that exposures were synchronized with the rotation
stage, so it does not establish absolute angular accuracy. For outdoor
scenes, the delay between the sweep and the RGB image was not recorded, and
there are no recorded criteria for rejecting captures because of lighting
changes. See `ACQUISITION.md` for details.

## Synthetic scenes

The 30 synthetic pairs were rendered with the polarized spectral mode of
Mitsuba 3. Their objects use a mix of Mitsuba's analytic materials and
measured polarimetric materials from the
[KAIST pBRDF dataset](http://vclab.kaist.ac.kr/siggraph2020/pbrdfdataset/kaistdataset.html)
(Baek et al., SIGGRAPH 2020). The 3D models and environment maps are from
[Poly Haven](https://polyhaven.com) (CC0) or are procedural. If you use the
synthetic pairs, please also cite the KAIST dataset:

```bibtex
@article{PolarimetricBRDF:SIG:2020,
  author  = {Seung-Hwan Baek and Tizian Zeltner and Hyun Jin Ku and
             Inseung Hwang and Xin Tong and Wenzel Jakob and Min H. Kim},
  title   = {Image-Based Acquisition and Modeling of Polarimetric Reflectance},
  journal = {ACM Transactions on Graphics (Proc. SIGGRAPH 2020)},
  year    = {2020}
}
```

## Sweeps and raw data

The dataset release includes the 180-angle sweep behind every pair, one
archive per capture (`densepol-sweeps-<split>-<capture>.tar`, about 367 GB in
all). A pair's frames are the raw Bayer frames (BG pattern) cropped to its
1250×1250 region without resampling. Synthetic frames are 16-bit linear
intensity. Outdoor and synthetic sweeps have no angle log, so frame *i* is
taken to be at *i* degrees.

`tools/fit_polarization.py` fits Stokes parameters to a sweep. The refit
matches the released targets exactly at green sensor pixels. At red and blue
pixels, where green has to be interpolated, the original labels used a
different interpolation than OpenCV, so the values there differ.

The full 2500×2500 raw captures are indexed in `manifests/`, with angle,
timing and pose metadata where it exists.

Download links for the dataset and weights are in the main README.
