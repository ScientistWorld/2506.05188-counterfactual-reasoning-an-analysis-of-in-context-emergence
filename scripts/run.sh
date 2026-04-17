#!/bin/bash
# Training/evaluation job for ICCR counterfactual reasoning.
# RUN_MODE=train_eval continues GPT-2 on the main linear regression
# counterfactual task before scoring. RUN_MODE=evaluate scores only the primary
# 35-example setting. RUN_MODE=sweep_eval scores the latest checkpoint across
# context lengths, which is useful after the core claim is established.

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

export PYTHONPATH="/home/user/method/vendor:/home/user/method/iccr/src:/home/user/method:/home/user:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_SILENT="${WANDB_SILENT:-true}"

echo "[$(date)] ICCR full training job starting..."
echo "[$(date)] Using Python: ${PYTHON_BIN}"

# Smoke test imports
"${PYTHON_BIN}" - <<'PYEOF'
import sys
for p in ["/home/user/method/vendor", "/home/user/method/iccr/src", "/home/user/method", "/home/user"]:
    if p not in sys.path:
        sys.path.insert(0, p)
import torch, numpy, yaml, munch
print(f"torch={torch.__version__}, numpy={numpy.__version__}, yaml ok, munch ok")
PYEOF

# Configuration
export CONFIG_PATH="${CONFIG_PATH:-/home/user/method/iccr/src/conf/counterfactual.yaml}"
export RUN_ID="${RUN_ID:-official_gpt2_standard_main}"
export RUN_ROOT="${RUN_ROOT:-/home/user/checkpoints/iccr_runs}"
export TRAIN_STEPS="${TRAIN_STEPS:-260000}"
export SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-1000}"
export BATCH_SIZE="${BATCH_SIZE:-64}"
export MODEL_N_DIMS="${MODEL_N_DIMS:-5}"
export RUN_MODE="${RUN_MODE:-sweep_eval}"
# The released dataset code asserts this identity for large diversity values.
# For the paper's 50k-step run this equals 16,000,000; for continuation runs it
# must scale with the active training horizon.
export DIVERSITY="${DIVERSITY:-$((TRAIN_STEPS * BATCH_SIZE * MODEL_N_DIMS))}"
export EVAL_STEPS="${EVAL_STEPS:-100}"

mkdir -p "${RUN_ROOT}" /home/user/tmp /home/user/scoring

if [ "${RUN_MODE}" = "train_eval" ]; then
    # Step 1: Training (resumes from existing partial checkpoint if available)
    echo "[$(date)] Starting/resuming training to ${TRAIN_STEPS} steps, batch_size=${BATCH_SIZE}, diversity=${DIVERSITY}"
    # Do not pass training.constant_z here: the released Quinine parser treats a
    # separate "-1" value as an unsupported abbreviated argument. The paper's
    # random-z setting is already the default in conf/base.yaml and counterfactual.yaml.
    "${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr/src/train.py \
        --config "${CONFIG_PATH}" \
        --out_dir "${RUN_ROOT}" \
        --training.resume_id "${RUN_ID}" \
        --wandb.name "${RUN_ID}" \
        --wandb.project "iccr-reproduction" \
        --wandb.entity "offline" \
        --wandb.notes "Extended ICCR training for counterfactual reasoning reproduction." \
        --wandb.log_every_steps 50 \
        --training.train_steps "${TRAIN_STEPS}" \
        --training.save_every_steps "${SAVE_EVERY_STEPS}" \
        --training.batch_size "${BATCH_SIZE}" \
        --training.eval_steps "${EVAL_STEPS}" \
        --training.diversity "${DIVERSITY}"

    echo "[$(date)] Training complete."
elif [ "${RUN_MODE}" = "evaluate" ]; then
    echo "[$(date)] RUN_MODE=evaluate: scoring the latest existing checkpoint without more training."
elif [ "${RUN_MODE}" = "sweep_eval" ]; then
    echo "[$(date)] RUN_MODE=sweep_eval: scoring the latest existing checkpoint across context lengths."
else
    echo "ERROR: RUN_MODE must be 'train_eval', 'evaluate', or 'sweep_eval', got '${RUN_MODE}'" >&2
    exit 2
fi

# Verify checkpoint
STATE_FILE="${RUN_ROOT}/${RUN_ID}/state.pt"
if [ ! -f "${STATE_FILE}" ]; then
    echo "ERROR: No checkpoint at ${STATE_FILE}" >&2
    exit 1
fi
ls -lh "${STATE_FILE}"

# Step 2: Evaluate and merge with method-agnostic baselines.
if [ "${RUN_MODE}" = "sweep_eval" ]; then
    METHOD_JSON="/home/user/tmp/${RUN_ID}_context_sweep.json"
    DETAIL_JSON="/home/user/tmp/${RUN_ID}_context_sweep_detail.json"

    echo "[$(date)] Running context-length sweep at n_points=20,35,50..."
    "${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr_eval_context_sweep.py \
        --run_dir "${RUN_ROOT}/${RUN_ID}" \
        --model_name "gpt2_standard" \
        --eval_steps 100 \
        --batch_size 64 \
        --output_json "${METHOD_JSON}" \
        --detail_json "${DETAIL_JSON}"
else
    METHOD_JSON="/home/user/tmp/${RUN_ID}_primary_35pts.json"
    DETAIL_JSON="/home/user/tmp/${RUN_ID}_primary_35pts_detail.json"

    echo "[$(date)] Running primary evaluation at n_points=35..."
    "${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr_eval_official.py \
        --run_dir "${RUN_ROOT}/${RUN_ID}" \
        --experiment "counterfactual_regression_main" \
        --model_name "gpt2_standard" \
        --n_points 35 \
        --eval_steps 100 \
        --batch_size 64 \
        --output_json "${METHOD_JSON}" \
        --detail_json "${DETAIL_JSON}"
fi

echo "[$(date)] Building final scores.json from method-agnostic baselines plus ${METHOD_JSON}..."
bash /home/user/scripts/evaluate.sh "${METHOD_JSON}" /home/user/scoring/scores.json

echo "[$(date)] Job complete."
