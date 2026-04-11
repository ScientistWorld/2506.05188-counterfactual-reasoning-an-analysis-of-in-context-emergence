#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment -> method -> metrics, e.g.:
#   {"counterfactual_regression_main": {"gpt2_standard": {"mse": 0.05}}}
# Experiment, method, and metric names must match the keys used in
# scoring/reference.json whenever the reproduction covers the same item.
# This file is read by the system for automated comparison.
#
# Usage:
#   ./evaluate.sh
#   ./evaluate.sh /path/to/checkpoint.pt /path/to/output.json 128
#   ./evaluate.sh /path/to/external_scores.json /path/to/output.json
#
# No arguments:
#   Aggregates whatever reproduced checkpoints are currently available into the
#   canonical score file. This is intentionally limited to the subset covered by
#   the shipped aggregation code and saved checkpoints.
#
# With a checkpoint path:
#   Evaluates one compatible checkpoint into a standalone output file.
#
# With a JSON path:
#   Copies an externally produced score file into the standard location.
#   This keeps the gym entrypoint usable for future methods that do not
#   share the shipped checkpoint format, as long as they emit the required
#   experiment -> method -> metrics JSON structure.

set -e

cd /home/user
source /home/user/scripts/python_env.sh

mkdir -p scoring

CHECKPOINT="${1:-}"
OUTPUT_JSON="${2:-/home/user/scoring/scores.json}"
N_SAMPLES="${3:-6400}"

if [ -n "$CHECKPOINT" ]; then
    if [[ "$CHECKPOINT" == *.json ]]; then
        echo "External score import"
        echo "  Input: $CHECKPOINT"
        echo "  Output: $OUTPUT_JSON"

        if [ ! -f "$CHECKPOINT" ]; then
            echo "ERROR: Score file not found: $CHECKPOINT"
            exit 1
        fi

        "${PYTHON_BIN}" - <<'PY' "$CHECKPOINT" "$OUTPUT_JSON"
import json
import os
import shutil
import sys

src, dst = sys.argv[1], sys.argv[2]
with open(src, "r") as f:
    payload = json.load(f)
if not isinstance(payload, dict):
    raise TypeError("Expected a top-level JSON object for score import.")
os.makedirs(os.path.dirname(dst), exist_ok=True)
shutil.copyfile(src, dst)
print(f"Imported scores from {src} to {dst}")
PY
        echo "Evaluation complete."
        exit 0
    fi

    echo "Single-checkpoint evaluation"
    echo "  Checkpoint: $CHECKPOINT"
    echo "  Output: $OUTPUT_JSON"
    echo "  Samples: $N_SAMPLES"

    if [ ! -f "$CHECKPOINT" ]; then
        echo "ERROR: Checkpoint not found: $CHECKPOINT"
        exit 1
    fi

    "${PYTHON_BIN}" eval/evaluate.py \
        --checkpoint "$CHECKPOINT" \
        --n_eval_samples "$N_SAMPLES" \
        --batch_size 64 \
        --n_dims 5 \
        --theta_dist uniform \
        --constant_z -1 \
        --output_json "$OUTPUT_JSON" \
        --seed 42
else
    echo "Aggregate evaluation from available checkpoints"
    echo "  Output: $OUTPUT_JSON"
    echo "  Samples per model: $N_SAMPLES"

    "${PYTHON_BIN}" eval/aggregate_scores.py \
        --output_json "$OUTPUT_JSON" \
        --detail_json /home/user/scoring/scores_detailed.json \
        --n_eval_samples "$N_SAMPLES" \
        --batch_size 64 \
        --primary_n_points 35 \
        --constant_z -1 \
        --seed 42
fi

echo "Evaluation complete."
