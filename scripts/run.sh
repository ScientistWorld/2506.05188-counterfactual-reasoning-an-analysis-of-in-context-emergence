#!/bin/bash
# Smoke-test the paper's released SDE/cyclic-sequence path end-to-end.
#
# This first submission is intentionally small and resumable: it generates the
# official Lotka-Volterra SDE cache, trains the released GPT-2 SDE model for a
# short horizon, and evaluates masked MSE on held-out SDE prompts.

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

export RUN_ID="${RUN_ID:-official_gpt2_sde_smoke}"
export TRAIN_STEPS="${TRAIN_STEPS:-500}"
export SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-100}"
export EVAL_STEPS="${EVAL_STEPS:-8}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export POISSON="${POISSON:-0}"
export LAMB="${LAMB:-40}"
export MAX_TIME="${MAX_TIME:-0.5}"
export N_POINTS="${N_POINTS:-60}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-cyclic_sequential_sde_smoke}"
export MODEL_NAME="${MODEL_NAME:-gpt2_sde}"
export MERGE_INTO_CANONICAL="${MERGE_INTO_CANONICAL:-0}"
export OUTPUT_JSON="${OUTPUT_JSON:-/home/user/tmp/${RUN_ID}_validated_scores.json}"
export DETAIL_JSON="${DETAIL_JSON:-/home/user/tmp/${RUN_ID}_details.json}"

bash /home/user/scripts/method_sde.sh

if [[ ! -s "${OUTPUT_JSON}" ]]; then
    echo "Expected validated SDE score artifact was not written: ${OUTPUT_JSON}" >&2
    exit 1
fi

"${PYTHON_BIN}" - <<'PY'
import json
import os
from pathlib import Path

detail_path = Path(os.environ["DETAIL_JSON"])
if detail_path.exists():
    with open(detail_path, "r") as f:
        detail = json.load(f)
    metrics = detail.get("metrics", {})
    print("SDE smoke metrics:")
    print(json.dumps(metrics, indent=2))
PY
