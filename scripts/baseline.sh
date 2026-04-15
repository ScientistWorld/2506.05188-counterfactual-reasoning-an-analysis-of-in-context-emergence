#!/bin/bash
# Run benchmark baselines for comparison.
#
# The canonical shipped baseline is the closed-form OLS comparator on the main
# additive linear SCM. Learned architectural baselines from the paper are run
# through the vendored official ICCR code path in scripts/method.sh when those
# experiments are explicitly scheduled.
#
# Usage:
#   bash scripts/baseline.sh

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

TMP_JSON="${TMP_JSON:-/home/user/tmp/ols_baseline_scores.json}"
mkdir -p /home/user/tmp

echo "=== Evaluating closed-form OLS baseline ==="
"${PYTHON_BIN}" /home/user/baseline/ols.py \
    --n_points 35 \
    --n_eval_samples 6400 \
    --batch_size 64 \
    --n_dims 5 \
    --theta_dist uniform \
    --transformation addlin \
    --constant_z -1 \
    --seed 42 \
    --output_json "${TMP_JSON}"

# Start from the canonical evaluation output, then merge the explicit OLS file
# so the baseline path stays aligned with the same scoring contract used for
# learned methods.
bash /home/user/scripts/evaluate.sh
bash /home/user/scripts/evaluate.sh "${TMP_JSON}" /home/user/scoring/scores.json

echo "Baseline scoring complete."
