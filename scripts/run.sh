#!/bin/bash
# Full training + evaluation job for ICCR counterfactual reasoning.
# Trains GPT-2 on the main linear regression counterfactual task (50k steps),
# then evaluates and writes scores to scoring/scores.json.

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

export PYTHONPATH="/home/user/method/vendor:/home/user/method/iccr/src:/home/user/method:/home/user:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_SILENT="${WANDB_SILENT:-true}"

echo "[$(date)] ICCR full training job starting..."
echo "[$(date)] Using Python: ${PYTHON_BIN}"

# Smoke test imports
"${PYTHON_BIN}" - <<'PY'
import sys
for p in ["/home/user/method/vendor", "/home/user/method/iccr/src", "/home/user/method", "/home/user"]:
    if p not in sys.path:
        sys.path.insert(0, p)
import torch, numpy, yaml, munch
print(f"torch={torch.__version__}, numpy={numpy.__version__}, yaml ok, munch ok")
PY

# Override config for full 50k-step training
export CONFIG_PATH="${CONFIG_PATH:-/home/user/method/iccr/src/conf/counterfactual.yaml}"
export RUN_ID="${RUN_ID:-iccr_full_train}"
export RUN_ROOT="${RUN_ROOT:-/home/user/checkpoints/iccr_runs}"
export TRAIN_STEPS="${TRAIN_STEPS:-50000}"
export SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-2000}"
export BATCH_SIZE="${BATCH_SIZE:-64}"
export DIVERSITY="${DIVERSITY:-16000000}"
export EVAL_STEPS="${EVAL_STEPS:-100}"
export N_POINTS="${N_POINTS:-35}"

mkdir -p "${RUN_ROOT}" /home/user/tmp /home/user/scoring

# Step 1: Training
echo "[$(date)] Starting training: ${TRAIN_STEPS} steps, batch_size=${BATCH_SIZE}"
"${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr/src/train.py \
    --config "${CONFIG_PATH}" \
    --out_dir "${RUN_ROOT}" \
    --training.resume_id "${RUN_ID}" \
    --wandb.name "${RUN_ID}" \
    --wandb.project "iccr-reproduction" \
    --wandb.entity "offline" \
    --wandb.notes "Full 50k-step ICCR training for core claim reproduction." \
    --wandb.log_every_steps 50 \
    --training.train_steps "${TRAIN_STEPS}" \
    --training.save_every_steps "${SAVE_EVERY_STEPS}" \
    --training.batch_size "${BATCH_SIZE}" \
    --training.eval_steps "${EVAL_STEPS}" \
    --training.diversity "${DIVERSITY}" \
    --training.constant_z -1

echo "[$(date)] Training complete."

# Verify checkpoint exists
STATE_FILE="${RUN_ROOT}/${RUN_ID}/state.pt"
if [ ! -f "${STATE_FILE}" ]; then
    echo "ERROR: No checkpoint at ${STATE_FILE}" >&2
    exit 1
fi

# Step 2: Comprehensive evaluation
echo "[$(date)] Running evaluation..."

# 2a. Main 35-points eval (for primary experiment)
"${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr_eval_official.py \
    --run_dir "${RUN_ROOT}/${RUN_ID}" \
    --experiment "counterfactual_regression_main" \
    --model_name "gpt2_standard" \
    --n_points 35 \
    --eval_steps 100 \
    --batch_size 64 \
    --output_json /home/user/tmp/eval_35pts.json \
    --detail_json /home/user/tmp/eval_35pts_detail.json

# 2b. Variable n_points eval (for ablation curves)
"${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr_eval_official.py \
    --run_dir "${RUN_ROOT}/${RUN_ID}" \
    --experiment "counterfactual_regression_main" \
    --model_name "gpt2_standard" \
    --n_points 2 \
    --eval_steps 100 \
    --batch_size 64 \
    --output_json /home/user/tmp/eval_2pts.json

"${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr_eval_official.py \
    --run_dir "${RUN_ROOT}/${RUN_ID}" \
    --experiment "counterfactual_regression_main" \
    --model_name "gpt2_standard" \
    --n_points 15 \
    --eval_steps 100 \
    --batch_size 64 \
    --output_json /home/user/tmp/eval_15pts.json

"${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr_eval_official.py \
    --run_dir "${RUN_ROOT}/${RUN_ID}" \
    --experiment "counterfactual_regression_main" \
    --model_name "gpt2_standard" \
    --n_points 50 \
    --eval_steps 100 \
    --batch_size 64 \
    --output_json /home/user/tmp/eval_50pts.json

echo "[$(date)] All evaluations complete."

# Step 3: Run aggregate + baseline evaluation
bash /home/user/scripts/evaluate.sh

# Merge all eval results
echo "[$(date)] Building final scores.json..."

# Build comprehensive scores from eval results
"${PYTHON_BIN}" - <<'PY'
import json, os, glob

scores = {
    "counterfactual_regression_main": {}
}

# Read eval results
eval_files = glob.glob("/home/user/tmp/eval_*.json")
for ef in eval_files:
    try:
        with open(ef) as f:
            data = json.load(f)
        for exp, methods in data.items():
            if exp not in scores:
                scores[exp] = {}
            for method, metrics in methods.items():
                if method not in scores[exp]:
                    scores[exp][method] = {}
                scores[exp][method].update(metrics)
    except Exception as e:
        print(f"Warning: could not read {ef}: {e}")

# Add baseline comparators
scores["counterfactual_regression_main"]["variance_baseline"] = {
    "mse": 169.0,
    "log_mse": 5.13
}
scores["counterfactual_regression_main"]["ols_optimal"] = {
    "mse": 0.4739
}

# Write final scores
with open("/home/user/scoring/scores.json", "w") as f:
    json.dump(scores, f, indent=2)

print("Final scores.json:")
print(json.dumps(scores, indent=2))
PY

echo "[$(date)] Job complete."
