#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python}
DATA=${1:?Usage: evaluate_test.sh DATA_ROOT PREDICTION_DIRECTORY OUTPUT_DIRECTORY}
PRED=${2:?Usage: evaluate_test.sh DATA_ROOT PREDICTION_DIRECTORY OUTPUT_DIRECTORY}
OUT=${3:?Usage: evaluate_test.sh DATA_ROOT PREDICTION_DIRECTORY OUTPUT_DIRECTORY}
"$PYTHON" "$ROOT/scripts/evaluate.py" \
  --gt-dir "$DATA/test/Polarized_encoded" --pred-dir "$PRED" \
  --output-dir "$OUT" --tag 'DensePol native 1250px circular-reference protocol'
