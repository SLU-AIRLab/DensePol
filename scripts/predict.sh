#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${BASE_MODEL:?Set BASE_MODEL to your local SD2.1 base snapshot}"
PYTHON=${PYTHON:-python}
INPUT=${1:?Usage: predict.sh INPUT_DIRECTORY OUTPUT_DIRECTORY}
OUT=${2:?Usage: predict.sh INPUT_DIRECTORY OUTPUT_DIRECTORY}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-$ROOT/checkpoints}
"$PYTHON" "$ROOT/scripts/predict_stage1.py" \
  --checkpoint "$CHECKPOINT_ROOT/base_step075000.pt" --base-model "$BASE_MODEL" \
  --input-dir "$INPUT" --output-dir "$OUT/base" \
  --mode tile --resolution 1024 --overlap 256 --precision bf16 --local-files-only
"$PYTHON" "$ROOT/scripts/predict_stage2.py" \
  --checkpoint "$CHECKPOINT_ROOT/dolp_step010000.pt" \
  --rgb-dir "$INPUT" --coarse-dir "$OUT/base" --output-dir "$OUT/refined" \
  --mode tile --resolution 1024 --overlap 256 --precision bf16
