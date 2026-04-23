#!/bin/bash
# Evaluate the held-out test slice of the ICCR benchmark.
#
# This script supports two modes:
#   1. Default (baselines only): computes variance and OLS baselines on the test slice
#   2. With --reinfer_methods: re-infers trained model checkpoints on the held-out test slice
#      (recommended for the final evaluation to detect method overfitting)
#
# Usage:
#   bash scripts/evaluate_test.sh
#   bash scripts/evaluate_test.sh --reinfer_methods
#   bash scripts/evaluate_test.sh /path/to/method_scores.json
#   bash scripts/evaluate_test.sh /path/to/method_scores.json /path/to/output_scores.json

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

mkdir -p scoring

METHOD_JSON="${1:-}"
OUTPUT_JSON="${2:-/home/user/scoring/scores_test.json}"
N_SAMPLES="${N_SAMPLES:-6400}"
REINFER="${REINFER:-0}"

# Check for --reinfer_methods flag
REINFER_METHODS=0
if [ "$1" = "--reinfer_methods" ] || [ "${REINFER}" = "1" ]; then
    REINFER_METHODS=1
    METHOD_JSON=""
fi

echo "=== ICCR Held-Out Test Evaluation ==="
echo "Output: ${OUTPUT_JSON}"
echo "Samples: ${N_SAMPLES}"
echo "Re-infer methods: ${REINFER_METHODS}"
if [ -n "${METHOD_JSON}" ]; then
    echo "Method result JSON: ${METHOD_JSON}"
fi

PYTHON_ARGS=(
    /home/user/eval/test/evaluate.py
    --output_json "${OUTPUT_JSON}"
    --n_samples "${N_SAMPLES}"
)

if [ "${REINFER_METHODS}" = "1" ]; then
    PYTHON_ARGS+=(--reinfer_methods)
    echo "Will re-infer trained model checkpoints on held-out test slice..."
elif [ -n "${METHOD_JSON}" ]; then
    PYTHON_ARGS+=(--method_json "${METHOD_JSON}")
fi

"${PYTHON_BIN}" "${PYTHON_ARGS[@]}"

echo ""
echo "Validation..."
"${PYTHON_BIN}" - "${OUTPUT_JSON}" <<'PY' || true
import json
import sys
from pathlib import Path
from validate import validate_scores

scores_path = Path(sys.argv[1])
with open(scores_path, "r") as f:
    scores = json.load(f)
with open("/home/user/scoring/reference.json", "r") as f:
    reference = json.load(f)
errors = validate_scores(scores, reference)
if errors:
    print("Validation errors:")
    for error in errors:
        print(f"  - {error}")
    raise SystemExit(1)
print(f"{scores_path} is structurally valid.")
PY

echo ""
echo "=== Held-out test evaluation complete ==="
