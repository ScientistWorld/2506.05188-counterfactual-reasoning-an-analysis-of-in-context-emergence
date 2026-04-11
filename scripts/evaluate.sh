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
#
# No arguments:
#   Regenerates the full published score table from all saved checkpoints.
#
# With a checkpoint path:
#   Evaluates one checkpoint into a standalone output file.

set -e

cd /home/user

mkdir -p scoring

CHECKPOINT="${1:-}"
OUTPUT_JSON="${2:-/home/user/scoring/scores.json}"
N_SAMPLES="${3:-6400}"

if [ -n "$CHECKPOINT" ]; then
    echo "Single-checkpoint evaluation"
    echo "  Checkpoint: $CHECKPOINT"
    echo "  Output: $OUTPUT_JSON"
    echo "  Samples: $N_SAMPLES"

    if [ ! -f "$CHECKPOINT" ]; then
        echo "ERROR: Checkpoint not found: $CHECKPOINT"
        exit 1
    fi

    python3 eval/evaluate.py \
        --checkpoint "$CHECKPOINT" \
        --n_eval_samples "$N_SAMPLES" \
        --batch_size 64 \
        --n_dims 5 \
        --theta_dist uniform \
        --constant_z -1 \
        --output_json "$OUTPUT_JSON" \
        --seed 42
else
    echo "Full-suite evaluation"
    echo "  Output: $OUTPUT_JSON"
    echo "  Samples per model: $N_SAMPLES"

    python3 eval/aggregate_scores.py \
        --output_json "$OUTPUT_JSON" \
        --detail_json /home/user/scoring/scores_detailed.json \
        --n_eval_samples "$N_SAMPLES" \
        --batch_size 64 \
        --primary_n_points 35 \
        --constant_z -1 \
        --seed 42
fi

echo "Evaluation complete."
