#!/bin/bash
# Evaluate the held-out ICCR test slice.
#
# This script mirrors scripts/evaluate.sh's contract: it computes the
# method-agnostic test-slice baselines in eval/test/ and optionally merges a
# caller-provided method score JSON. It does not retrain models or assume the
# paper's checkpoint layout.
#
# Usage:
#   bash scripts/evaluate_test.sh
#   bash scripts/evaluate_test.sh /path/to/test_method_scores.json
#   bash scripts/evaluate_test.sh /path/to/test_method_scores.json /path/to/output_scores_test.json

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

mkdir -p /home/user/scoring /home/user/tmp

METHOD_JSON="${1:-${METHOD_JSON:-}}"
OUTPUT_JSON="${2:-${OUTPUT_JSON:-/home/user/scoring/scores_test.json}}"
N_SAMPLES="${N_SAMPLES:-6400}"

echo "=== ICCR Held-Out Test Evaluation ==="
echo "Output: ${OUTPUT_JSON}"
if [[ -n "${METHOD_JSON}" ]]; then
    echo "Method JSON: ${METHOD_JSON}"
else
    echo "Method JSON: <none>"
fi
echo "Samples: ${N_SAMPLES}"

args=(
    /home/user/eval/test/evaluate.py
    --output_json "${OUTPUT_JSON}"
    --n_samples "${N_SAMPLES}"
)
if [[ -n "${METHOD_JSON}" ]]; then
    args+=(--method_json "${METHOD_JSON}")
fi

"${PYTHON_BIN}" "${args[@]}"

echo ""
echo "Validation..."
"${PYTHON_BIN}" - "${OUTPUT_JSON}" <<'PY'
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
