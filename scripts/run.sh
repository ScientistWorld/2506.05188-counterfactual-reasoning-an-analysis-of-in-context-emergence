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

# Configuration
export CONFIG_PATH="${CONFIG_PATH:-/home/user/method/iccr/src/conf/counterfactual.yaml}"
export RUN_ID="${RUN_ID:-official_gpt2_standard_main}"
export RUN_ROOT="${RUN_ROOT:-/home/user/checkpoints/iccr_runs}"
export TRAIN_STEPS="${TRAIN_STEPS:-50000}"
export SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-2000}"
export BATCH_SIZE="${BATCH_SIZE:-64}"
export DIVERSITY="${DIVERSITY:-16000000}"
export EVAL_STEPS="${EVAL_STEPS:-100}"

mkdir -p "${RUN_ROOT}" /home/user/tmp /home/user/scoring

# Step 1: Training (resumes from existing partial checkpoint if available)
echo "[$(date)] Starting training: ${TRAIN_STEPS} steps, batch_size=${BATCH_SIZE}"
"${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr/src/train.py \
    --config "${CONFIG_PATH}" \
    --out_dir "${RUN_ROOT}" \
    --training.resume_id "${RUN_ID}" \
    --wandb.name "${RUN_ID}" \
    --wandb.project "iccr-reproduction" \
    --wandb.entity "offline" \
    --wandb.notes "Full ICCR training for counterfactual reasoning reproduction." \
    --wandb.log_every_steps 50 \
    --training.train_steps "${TRAIN_STEPS}" \
    --training.save_every_steps "${SAVE_EVERY_STEPS}" \
    --training.batch_size "${BATCH_SIZE}" \
    --training.eval_steps "${EVAL_STEPS}" \
    --training.diversity "${DIVERSITY}" \
    --training.constant_z -1

echo "[$(date)] Training complete."

# Verify checkpoint
STATE_FILE="${RUN_ROOT}/${RUN_ID}/state.pt"
if [ ! -f "${STATE_FILE}" ]; then
    echo "ERROR: No checkpoint at ${STATE_FILE}" >&2
    exit 1
fi

# Step 2: Comprehensive evaluation using eval/checkpoint_evaluation.py
echo "[$(date)] Running evaluation..."

for NP in 35 2 15 50; do
    echo "  Evaluating at n_points=${NP}..."
    "${PYTHON_BIN}" eval/checkpoint_evaluation.py \
        --run_dir "${RUN_ROOT}/${RUN_ID}" \
        --experiment "counterfactual_regression_main" \
        --model_name "gpt2_standard" \
        --n_points ${NP} \
        --eval_steps 100 \
        --batch_size 64 \
        --output_json /home/user/tmp/eval_${NP}pts.json \
        --detail_json /home/user/tmp/eval_${NP}pts_detail.json
done

echo "[$(date)] All evaluations complete."

# Step 3: Build final scores.json with baselines
echo "[$(date)] Building final scores.json..."

"${PYTHON_BIN}" - <<'PY'
import json, os, glob, math, random

# Compute baselines
def evaluate_linear_baselines_numpy(n_points, n_samples, embedding_dim, constant_z, seed):
    rng = random.Random(seed)
    zero_losses, ols_losses = [], []
    for _ in range(n_samples):
        theta = [rng.uniform(-6.0, 6.0) for _ in range(embedding_dim)]
        beta = [theta_i + rng.gauss(0.0, 1.0) for theta_i in theta]
        x_vals, y_vals = [], []
        for _pt in range(n_points):
            x_vec = [rng.gauss(0.0, 1.0) + theta[d] for d in range(embedding_dim)]
            u_vec = [rng.gauss(0.0, 1.0) + theta[d] for d in range(embedding_dim)]
            y_vec = [beta[d] * x_vec[d] + u_vec[d] for d in range(embedding_dim)]
            x_vals.append(x_vec)
            y_vals.append(y_vec)
        x_cf = [rng.uniform(-6.0, 6.0) for _ in range(embedding_dim)]
        z_idx = min(max(0, constant_z), n_points - 1) if constant_z >= 0 else rng.randrange(n_points)
        x_z, y_z = x_vals[z_idx], y_vals[z_idx]
        u_z = [y_z[d] - beta[d] * x_z[d] for d in range(embedding_dim)]
        target = [beta[d] * x_cf[d] + u_z[d] for d in range(embedding_dim)]
        zero_losses.append(sum(t*t for t in target) / embedding_dim)
        beta_hat = []
        for d in range(embedding_dim):
            xd = [x_vals[i][d] for i in range(n_points)]
            yd = [y_vals[i][d] for i in range(n_points)]
            xm = sum(xd) / n_points
            ym = sum(yd) / n_points
            num = sum((xd[i]-xm)*(yd[i]-ym) for i in range(n_points))
            den = max(sum((xd[i]-xm)**2 for i in range(n_points)), 1e-8)
            beta_hat.append(num / den)
        u_hat = [y_z[d] - beta_hat[d] * x_z[d] for d in range(embedding_dim)]
        pred = [beta_hat[d] * x_cf[d] + u_hat[d] for d in range(embedding_dim)]
        ols_losses.append(sum((pred[d]-target[d])**2 for d in range(embedding_dim)) / embedding_dim)
    return sum(zero_losses)/len(zero_losses), sum(ols_losses)/len(ols_losses)

scores = {"counterfactual_regression_main": {}}

# Baselines at 35 points
zm, om = evaluate_linear_baselines_numpy(35, 6400, 5, -1, 42)
scores["counterfactual_regression_main"]["variance_baseline"] = {"mse": zm, "log_mse": math.log(zm+1e-10)}
scores["counterfactual_regression_main"]["ols_optimal"] = {"mse": om, "log_mse": math.log(om+1e-10)}

# Load eval results
for ef in sorted(glob.glob("/home/user/tmp/eval_*pts.json")):
    try:
        with open(ef) as f:
            data = json.load(f)
        for exp, methods in data.items():
            scores.setdefault(exp, {})
            for method, metrics in methods.items():
                scores[exp].setdefault(method, {})
                scores[exp][method].update(metrics)
    except Exception as e:
        print(f"Warning: {ef}: {e}")

with open("/home/user/scoring/scores.json", "w") as f:
    json.dump(scores, f, indent=2)

print("Final scores.json:")
print(json.dumps(scores, indent=2))
PY

echo "[$(date)] Job complete."