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
import sys

src, dst = sys.argv[1], sys.argv[2]
with open(src, "r") as f:
    incoming = json.load(f)
if not isinstance(incoming, dict):
    raise TypeError("Expected a top-level JSON object for score import.")

def normalize(payload):
    if "experiments" in payload and isinstance(payload["experiments"], dict):
        return payload["experiments"]
    return payload

def merge_scores(base, inc):
    base_exp = normalize(base)
    inc_exp = normalize(inc)
    merged = {}
    for exp_name, exp_payload in base_exp.items():
        merged[exp_name] = exp_payload
    for exp_name, exp_payload in inc_exp.items():
        if exp_name not in merged or not isinstance(merged[exp_name], dict) or not isinstance(exp_payload, dict):
            merged[exp_name] = exp_payload
            continue
        current = dict(merged[exp_name])
        current_results = current.get("results")
        incoming_results = exp_payload.get("results")
        if isinstance(current_results, dict) and isinstance(incoming_results, dict):
            current["results"] = {**current_results, **incoming_results}
        else:
            current.update(exp_payload)
        merged[exp_name] = current
    return merged

existing = {}
if os.path.exists(dst):
    with open(dst, "r") as f:
        existing = json.load(f)

payload = merge_scores(existing, incoming)
os.makedirs(os.path.dirname(dst), exist_ok=True)
with open(dst, "w") as f:
    json.dump(payload, f, indent=2)
print(f"Merged scores from {src} into {dst}")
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
