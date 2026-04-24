#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script is method-agnostic. It computes benchmark baselines using only
# the task definition, then optionally merges a method result JSON produced by
# any implementation that follows either score contract:
#   experiments -> experiment -> results -> method -> metric -> value
#   experiment -> method -> metric -> value
#
# Usage:
#   bash scripts/evaluate.sh
#   bash scripts/evaluate.sh /path/to/method_scores.json
#   bash scripts/evaluate.sh /path/to/method_scores.json /path/to/output_scores.json

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${REPO_ROOT}"
source "${REPO_ROOT}/scripts/python_env.sh"

mkdir -p scoring

METHOD_JSON="${1:-}"
OUTPUT_JSON="${2:-${REPO_ROOT}/scoring/scores.json}"
N_SAMPLES="${N_SAMPLES:-6400}"

echo "=== ICCR Counterfactual Reasoning Evaluation ==="
echo "Output: ${OUTPUT_JSON}"
echo "Samples: ${N_SAMPLES}"
if [ -n "${METHOD_JSON}" ]; then
    echo "Method result JSON: ${METHOD_JSON}"
fi

"${PYTHON_BIN}" - "${METHOD_JSON}" "${OUTPUT_JSON}" "${N_SAMPLES}" <<'PY'
import json
import math
import os
import random
import sys
from pathlib import Path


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

        zero_losses.append(sum(t * t for t in target) / embedding_dim)

        beta_hat = []
        for d in range(embedding_dim):
            xd = [x_vals[i][d] for i in range(n_points)]
            yd = [y_vals[i][d] for i in range(n_points)]
            xm = sum(xd) / n_points
            ym = sum(yd) / n_points
            num = sum((xd[i] - xm) * (yd[i] - ym) for i in range(n_points))
            den = max(sum((xd[i] - xm) ** 2 for i in range(n_points)), 1e-8)
            beta_hat.append(num / den)

        u_hat = [y_z[d] - beta_hat[d] * x_z[d] for d in range(embedding_dim)]
        pred = [beta_hat[d] * x_cf[d] + u_hat[d] for d in range(embedding_dim)]
        ols_losses.append(sum((pred[d] - target[d]) ** 2 for d in range(embedding_dim)) / embedding_dim)

    zero_mse = sum(zero_losses) / len(zero_losses)
    ols_mse = sum(ols_losses) / len(ols_losses)
    return {
        "variance_baseline": {"mse": zero_mse, "log_mse": math.log(zero_mse + 1e-10)},
        "ols_optimal": {"mse": ols_mse, "log_mse": math.log(ols_mse + 1e-10)},
    }


def normalize_experiments(payload):
    """Return {experiment: {method: metrics}} from either accepted score shape."""
    raw = payload.get("experiments", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw, dict):
        raise ValueError("Score payload must be a dictionary")
    normalized = {}
    for experiment, exp_data in raw.items():
        if str(experiment).startswith("_"):
            continue
        if not isinstance(exp_data, dict):
            raise ValueError(f"Experiment {experiment!r} must map to a dictionary")
        methods = exp_data.get("results", exp_data)
        if not isinstance(methods, dict):
            raise ValueError(f"Experiment {experiment!r} results must map to a method dictionary")
        normalized[experiment] = methods
    return normalized


def wrap_scores(scores):
    """Write scores in the same top-level structure as scoring/reference.json."""
    return {
        "experiments": {
            experiment: {"results": methods}
            for experiment, methods in scores.items()
        }
    }


def deep_merge_scores(base, extra):
    for experiment, methods in normalize_experiments(extra).items():
        if not isinstance(methods, dict):
            raise ValueError(f"Experiment {experiment!r} must map to a method dictionary")
        base.setdefault(experiment, {})
        for method, metrics in methods.items():
            if not isinstance(metrics, dict):
                raise ValueError(f"Method {experiment}/{method!r} must map to a metric dictionary")
            base[experiment].setdefault(method, {})
            base[experiment][method].update(metrics)
    return base


def add_relative_ols_metrics(scores):
    """Add MSE ratios against the OLS reference where that baseline is present."""
    for experiment, methods in scores.items():
        ols = methods.get("ols_optimal", {})
        ols_mse = ols.get("mse")
        if not isinstance(ols_mse, (int, float)) or ols_mse <= 0:
            continue
        for metrics in methods.values():
            mse = metrics.get("mse")
            if isinstance(mse, (int, float)):
                metrics["relative_mse_to_ols"] = mse / ols_mse
    return scores


method_json = sys.argv[1]
output_json = Path(sys.argv[2])
n_samples = int(sys.argv[3])

EXPERIMENTS = {
    "counterfactual_regression_20pt": 20,
    "counterfactual_regression_main": 35,
    "counterfactual_regression_50pt": 50,
}

scores = {
    experiment: evaluate_linear_baselines_numpy(
        n_points=n_points,
        n_samples=n_samples,
        embedding_dim=5,
        constant_z=-1,
        seed=42 if experiment == "counterfactual_regression_main" else 42 + n_points,
    )
    for experiment, n_points in EXPERIMENTS.items()
}

if method_json:
    method_path = Path(method_json)
    if not method_path.exists():
        raise FileNotFoundError(f"Method result JSON not found: {method_path}")
    with open(method_path, "r") as f:
        method_scores = json.load(f)
    scores = deep_merge_scores(scores, method_scores)

output_json.parent.mkdir(parents=True, exist_ok=True)
scores = add_relative_ols_metrics(scores)
wrapped_scores = wrap_scores(scores)
with open(output_json, "w") as f:
    json.dump(wrapped_scores, f, indent=2)
    f.write("\n")

print(json.dumps(wrapped_scores, indent=2))
PY

echo ""
echo "Validation..."
"${PYTHON_BIN}" "${REPO_ROOT}/validate.py" --compare || true

echo ""
echo "=== Evaluation complete ==="
