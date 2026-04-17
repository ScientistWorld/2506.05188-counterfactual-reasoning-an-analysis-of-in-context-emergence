#!/bin/bash
# Evaluate the visible train slice of the ICCR benchmark.
#
# Usage:
#   bash scripts/evaluate_train.sh
#   bash scripts/evaluate_train.sh /path/to/method_scores.json
#   bash scripts/evaluate_train.sh /path/to/method_scores.json /path/to/output_scores.json

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

mkdir -p scoring

METHOD_JSON="${1:-}"
OUTPUT_JSON="${2:-/home/user/scoring/scores_train.json}"
N_SAMPLES="${N_SAMPLES:-6400}"

echo "=== ICCR Train-Slice Evaluation ==="
echo "Output: ${OUTPUT_JSON}"
echo "Samples: ${N_SAMPLES}"
if [ -n "${METHOD_JSON}" ]; then
    echo "Method result JSON: ${METHOD_JSON}"
fi

if [ -n "${METHOD_JSON}" ]; then
    "${PYTHON_BIN}" /home/user/eval/train/evaluate.py \
        --method_json "${METHOD_JSON}" \
        --output_json "${OUTPUT_JSON}" \
        --n_samples "${N_SAMPLES}"
else
    "${PYTHON_BIN}" /home/user/eval/train/evaluate.py \
        --output_json "${OUTPUT_JSON}" \
        --n_samples "${N_SAMPLES}"
fi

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
echo "=== Train-slice evaluation complete ==="
