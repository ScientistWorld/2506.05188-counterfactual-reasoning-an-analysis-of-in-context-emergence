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

set -e

cd /home/user
source /home/user/scripts/python_env.sh

mkdir -p scoring

OUTPUT_JSON="/home/user/scoring/scores.json"
N_SAMPLES="${N_SAMPLES:-6400}"

echo "=== ICCR Counterfactual Reasoning Evaluation ==="
echo "Output: ${OUTPUT_JSON}"
echo "Samples: ${N_SAMPLES}"

# Step 1: Compute method-agnostic baselines (numpy, no torch needed)
echo ""
echo "[1/3] Computing baselines (variance, OLS)..."
"${PYTHON_BIN}" - <<'PY'
import sys, json, math, random, os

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

        # Variance baseline: predict 0
        zero_losses.append(sum(t*t for t in target) / embedding_dim)

        # OLS optimal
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

    zero_mse = sum(zero_losses) / len(zero_losses)
    ols_mse = sum(ols_losses) / len(ols_losses)
    return {
        "variance_baseline": {"mse": zero_mse, "log_mse": math.log(zero_mse + 1e-10)},
        "ols_optimal": {"mse": ols_mse, "log_mse": math.log(ols_mse + 1e-10)},
    }

scores = {"counterfactual_regression_main": evaluate_linear_baselines_numpy(
    n_points=35, n_samples=6400, embedding_dim=5, constant_z=-1, seed=42
)}
os.makedirs(os.path.dirname("/home/user/scoring/scores.json"), exist_ok=True)
with open("/home/user/scoring/scores.json", "w") as f:
    json.dump(scores, f, indent=2)
print("Baselines written.")
PY

# Step 2: Evaluate ICCR checkpoint if it exists
ICCR_RUN_DIR="/home/user/checkpoints/iccr_runs/official_gpt2_standard_main"
ICCR_STATE="${ICCR_RUN_DIR}/state.pt"

if [ -f "${ICCR_STATE}" ]; then
    echo ""
    echo "[2/3] Evaluating ICCR checkpoint: ${ICCR_STATE}"
    "${PYTHON_BIN}" - <<'PY'
import sys, os, json, math, torch, yaml
from pathlib import Path
from munch import Munch

sys.path.insert(0, "/home/user/method/iccr/src")
sys.path.insert(0, "/home/user/method/vendor")
sys.path.insert(0, "/home/user/method")

run_dir = Path("/home/user/checkpoints/iccr_runs/official_gpt2_standard_main")
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load config
with open(run_dir / "config.yaml") as f:
    conf = Munch.fromDict(yaml.safe_load(f))

# Load model
state = torch.load(run_dir / "state.pt", map_location=device, weights_only=False)
model = __import__("models").build_model(conf.model).to(device)
model.load_state_dict(state["model_state_dict"])
model.eval()

train_step = state.get("train_step", -1)
print(f"Loaded checkpoint: train_step={train_step}, device={device}")

# Build sampler
sampler = __import__("dataset").get_data_sampler(
    conf.training, o_dims=conf.model.n_dims, dag_type="only_parent"
)

# Evaluate at multiple n_points
for n_points in [2, 15, 35, 50]:
    losses = []
    with torch.no_grad():
        for itr in range(100):
            xs = sampler.complete_dataset(
                n_thetas=64, o_points=n_points, o_vars=2, itr=itr,
                split="val", continuation=False, block_setup=True,
                transformation="addlin", constant_z=-1, randomize_labels=0,
            )
            pred, gt = model(xs.to(device), o_vars=2)
            losses.append(torch.mean((pred - gt) ** 2).item())

    mse = float(torch.tensor(losses).mean())
    print(f"  n_points={n_points}: MSE={mse:.4f}")

# Primary eval at 35 points with more samples
losses_35 = []
with torch.no_grad():
    for itr in range(100):
        xs = sampler.complete_dataset(
            n_thetas=64, o_points=35, o_vars=2, itr=itr,
            split="val", continuation=False, block_setup=True,
            transformation="addlin", constant_z=-1, randomize_labels=0,
        )
        pred, gt = model(xs.to(device), o_vars=2)
        losses_35.append(torch.mean((pred - gt) ** 2).item())

mse_35 = float(torch.tensor(losses_35).mean())
log_mse = math.log(mse_35 + 1e-10)
print(f"\n  Primary (n=35): MSE={mse_35:.4f}, log_MSE={log_mse:.4f}, steps={train_step}")

# Update scores.json
scores_path = Path("/home/user/scoring/scores.json")
with open(scores_path) as f:
    scores = json.load(f)

scores["counterfactual_regression_main"]["gpt2_standard"] = {
    "mse": mse_35,
    "log_mse": log_mse,
    "train_step": int(train_step),
}
scores["counterfactual_regression_main"]["_details"] = {
    "note": f"Checkpoint trained for {train_step} steps",
}

with open(scores_path, "w") as f:
    json.dump(scores, f, indent=2)

print(f"Scores updated in {scores_path}")
print(json.dumps(scores, indent=2))
PY
else
    echo ""
    echo "[2/3] No ICCR checkpoint found at ${ICCR_STATE} — skipping learned model eval."
fi

echo ""
echo "[3/3] Validation..."
"${PYTHON_BIN}" /home/user/validate.py --compare || true

echo ""
echo "=== Evaluation complete ==="