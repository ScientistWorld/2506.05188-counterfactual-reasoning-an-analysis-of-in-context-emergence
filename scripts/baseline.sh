#!/bin/bash
# Method-free baselines on the visible train slice: the best constant predictor
# (variance_baseline*) and per-prompt least squares with the noise abducted at
# the indexed example (ols_optimal). Both are computed by the evaluator itself
# and appear in every score file; this script prints them without needing a
# submission (the empty submission is a failed run, so every slot shows its
# worst value). Writes tmp/baselines_train.json only.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
source "${REPO_ROOT}/scripts/python_env.sh"
mkdir -p "${REPO_ROOT}/tmp/empty_submission"
env -u PYTHONPATH "${PYTHON_BIN}" -I "${REPO_ROOT}/eval/train/evaluate.py" \
    --submission_root "${REPO_ROOT}/tmp/empty_submission" --output_json "${REPO_ROOT}/tmp/baselines_train.json"
