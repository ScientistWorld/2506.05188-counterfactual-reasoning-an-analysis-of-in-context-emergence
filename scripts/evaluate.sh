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
# a JSON dict nested by experiment, e.g.:
#   {"counterfactual_regression_main": {"mse_35_examples": 0.05}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Usage:
#   ./evaluate.sh [checkpoint_path] [output_json]
#   ./evaluate.sh                                     # evaluate with defaults
#   ./evaluate.sh checkpoints/model.pt                 # evaluate specific checkpoint
#   ./evaluate.sh checkpoints/model.pt scores.json   # custom output path

set -e

cd /home/user

# Add Python packages to PYTHONPATH
export PYTHONPATH=/home/user/packages:/home/user:$PYTHONPATH

mkdir -p scoring

# Default values
CHECKPOINT="${1:-/home/user/checkpoints/gpt2_standard_6l_4h/model_final.pt}"
OUTPUT_JSON="${2:-/home/user/scoring/scores.json}"
N_SAMPLES="${3:-6400}"

echo "Evaluation starting..."
echo "  Checkpoint: $CHECKPOINT"
echo "  Output: $OUTPUT_JSON"
echo "  Samples: $N_SAMPLES"

if [ ! -f "$CHECKPOINT" ]; then
    echo "ERROR: Checkpoint not found: $CHECKPOINT"
    echo "Available checkpoints:"
    ls -la /home/user/checkpoints/ 2>/dev/null || echo "  (none)"
    exit 1
fi

# Run evaluation
python3 eval/evaluate.py \
    --checkpoint "$CHECKPOINT" \
    --n_eval_samples "$N_SAMPLES" \
    --batch_size 64 \
    --n_dims 5 \
    --theta_dist uniform \
    --constant_z 14 \
    --output_json "$OUTPUT_JSON" \
    --seed 42

echo "Evaluation complete!"
echo "Results written to: $OUTPUT_JSON"
