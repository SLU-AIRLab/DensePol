#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${BASE_MODEL:?Set BASE_MODEL to your local SD2.1 base snapshot}"
PYTHON=${PYTHON:-python}
DATA=${1:?Usage: cache_training_predictions.sh DATA_ROOT CACHE_ROOT BASE_CHECKPOINT}
CACHE=${2:?Usage: cache_training_predictions.sh DATA_ROOT CACHE_ROOT BASE_CHECKPOINT}
CHECKPOINT=${3:?Usage: cache_training_predictions.sh DATA_ROOT CACHE_ROOT BASE_CHECKPOINT}
for SPLIT in train val; do
  "$PYTHON" "$ROOT/scripts/predict_stage1.py" \
    --checkpoint "$CHECKPOINT" --base-model "$BASE_MODEL" \
    --input-dir "$DATA/$SPLIT/RGB" --output-dir "$CACHE/$SPLIT" \
    --mode tile --resolution 1024 --overlap 256 --precision bf16 --local-files-only
done
