# Reproducing the results

## Data

`tools/prepare_dataset.py` builds `data/processed/` from the source manifest
(SHA-256 `17a7456d005a056b8dc1aedfec81b7fb8a2c90985d6e22dbe4811150ac3396d9`).
It keeps every sample name and split assignment, verifies the stored file
bytes and decoded-RGB fingerprints, and writes a portable manifest with
checksums. No test image was removed because of model performance.

## Stage I training

Stage I uses SD2.1 base, the circular target encoding, the original loss
(`loss_mode: legacy` in `configs/stage1.json`), seed 42, 512-pixel random
crops, micro-batch 1 with gradient accumulation 4, BF16, and AdamW at 1e-5.

The original run was trained in four consecutive stages, each resuming from
the last: to 1k steps with a 1k-step learning-rate schedule, to 10k with a 10k
schedule, to 30k with a 30k schedule, and then onward with a 150k schedule.
The logged learning rate therefore reaches zero at 1k, 10k and 30k and rises
again after each resume. `tools/train_stage1_history.py` replays these stages,
including their milestone checks and seed resets. Its `--through-step 75000`
option stops at the selected step while keeping the final 150k schedule. A
single fresh 150k run is a different recipe.

Step 75k was selected by full-resolution validation on all 226 validation
images. The 16-image diagnostic subset is only a quick check and does not
replace this selection.

## Stage II training

Stage II uses one cached Stage I prediction, 32 base channels, six local
blocks, DoLP-only refinement, residual scale 0.2, 768-pixel crops, horizontal
flips with the matching doubled-angle transform, seed 42, and the 10k-step
recipe in `configs/stage2_dolp.json`. Full validation selects step 10k.

Pretrained weights go in `checkpoints/` (see the README). The SD2.1 base model
is supplied through `BASE_MODEL`.

## Evaluation protocols

| Property | Native evaluation | Paper comparison table |
|---|---|---|
| Script | `scripts/evaluate.py` | `scripts/evaluate_paper256.py` |
| Resolution | Native, usually 1250×1250 | 256×256 |
| Representation | Decode DoLP and AoLP directly | Resize encoded maps, reconstruct normalized q/u, derive DoLP/AoLP |
| AoLP mask | Reference DoLP >0.05 | Reconstructed reference DoLP >=0.05 |
| Aggregation | Macro mean over images | Macro mean over images |
| DensePol Stage I | `results/paper/stage1_test_native/` | 25.23916 dB / 0.617671 / 19.71241° |

The 256×256 protocol multiplies DoLP by the resized cosine and sine channels
without renormalizing them, so its reconstructed DoLP differs slightly from
the stored DoLP channel. Keep this order of operations to reproduce the
paper's table, and name the protocol when you report numbers from it.

For predictions saved under the dataset's file names:

```bash
python scripts/evaluate_paper256.py \
  --target-dir data/processed/test/Polarized_encoded \
  --prepared-manifest manifests/paper256_test.csv \
  --pred-dir outputs/demo/base --format densepol \
  --output outputs/paper256_base
```

The `results/paper/historical_fused_*` reports also include a separately
trained AoLP model in addition to the DoLP refiner, so they are not DoLP-only
results. `scripts/predict.sh` uses only the DoLP refiner
described in the paper.

`results/paper/stage1_test_paper256_rescored/` re-scores the saved Stage I
test predictions with `scripts/evaluate_paper256.py`. It matches
`stage1_test_paper256/` to floating-point precision; only the row order
differs.

## Label-density studies

We study label density in two ways. For reference density, the predictions
stay fixed and only the angular density of the reference changes, with one
common mask (`results/paper/reference_density.json`). For training density,
separate models are trained on labels of different density and scored
against the same reference. Each study uses a single seed.

The first training-density runs (`results/paper/training_label_density_75k.csv`)
used a single 75k learning-rate schedule for N ≤ 90 angles, while the main
N = 180 model followed the four-stage schedule above, so that table does not
compare identical optimization. The schedule-matched runs
(`results/paper/training_label_density_matched_schedule.csv`) replay the same
four stages, seed resets, milestones and final 150k schedule, stopping at
75k. Use these for like-for-like comparisons, and report the two tables
separately.

These studies compare angle counts within the same captures. They do not
measure absolute angular accuracy or show an advantage over real DoFP sensor
measurements. The release has no seed repeats and no iterative-diffusion or
joint-refinement results.

## Ablation configs

`configs/ablations/stage1_no_alignment.json` sets the feature-alignment loss
weight to zero. It is still a one-step model, not an iterative diffusion
model. `configs/ablations/stage2_joint.json` uses the same local refiner to
refine DoLP and AoLP jointly, with angular and unit-vector losses. Run either
through `tools/run_recipe.py` with `--config`, and select checkpoints on
validation only. Both need a CUDA GPU.

## Utility scripts

| Script | Purpose |
|---|---|
| `tools/validate_cascade_cache.py` | Check that cached Stage I predictions match the RGB images in name and size before Stage II training |
| `tools/select_best_refiner_checkpoint.py` | Select a checkpoint from validation metrics only |
| `tools/fuse_polarization_components.py` | Combine the AoLP channels of one encoded prediction with the DoLP of another |
| `tools/evaluate_dolp_artifacts.py` | Measure low-frequency DoLP fidelity and grid artifacts introduced by the refiner |
| `tools/summarize_metrics_by_manifest.py` | Break an evaluation's per-image metrics down by acquisition origin |

## Tests

```bash
python experiments/angular/test_analysis.py
python -m unittest discover -s tests -v
python tools/verify_release.py   # needs the dataset in data/processed/
```

These checks run on a CPU. The refiner check in `tests/test_tiling.py` is
skipped until the Stage II weights are in `checkpoints/`. Inference and
training need a CUDA GPU.
