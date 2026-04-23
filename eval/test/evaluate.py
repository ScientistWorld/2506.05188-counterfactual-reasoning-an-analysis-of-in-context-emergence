#!/usr/bin/env python3
"""Held-out test-slice evaluator for the ICCR benchmark.

The script mirrors eval/train/evaluate.py's method-score contract while using a
different deterministic sample seed for the hidden slice. It remains
method-agnostic: baselines are computed here, and learned-method scores are
merged from a numeric JSON produced by scripts/evaluate_test.sh.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

EXPERIMENTS = {
    "counterfactual_regression_20pt": 20,
    "counterfactual_regression_main": 35,
    "counterfactual_regression_50pt": 50,
}
TEST_SEED = 92653


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the held-out ICCR test slice")
    parser.add_argument("--method_json", type=Path, default=None)
    parser.add_argument("--output_json", type=Path, required=True)
    parser.add_argument("--n_samples", type=int, default=6400)
    return parser.parse_args()


def evaluate_linear_baselines_numpy(
    n_points: int,
    n_samples: int,
    embedding_dim: int,
    constant_z: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    rng = random.Random(seed)
    zero_losses: list[float] = []
    ols_losses: list[float] = []

    for _ in range(n_samples):
        theta = [rng.uniform(-6.0, 6.0) for _ in range(embedding_dim)]
        beta = [theta_i + rng.gauss(0.0, 1.0) for theta_i in theta]

        x_vals: list[list[float]] = []
        y_vals: list[list[float]] = []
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

        beta_hat: list[float] = []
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


def normalize_experiments(payload: dict) -> dict[str, dict[str, dict[str, float]]]:
    raw = payload.get("experiments", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw, dict):
        raise ValueError("Score payload must be a dictionary")
    normalized: dict[str, dict[str, dict[str, float]]] = {}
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


def deep_merge_scores(
    base: dict[str, dict[str, dict[str, float]]],
    extra: dict,
) -> dict[str, dict[str, dict[str, float]]]:
    for experiment, methods in normalize_experiments(extra).items():
        base.setdefault(experiment, {})
        for method, metrics in methods.items():
            if not isinstance(metrics, dict):
                raise ValueError(f"Method {experiment}/{method!r} must map to a method dictionary")
            base[experiment].setdefault(method, {})
            for metric, value in metrics.items():
                if not isinstance(value, (int, float)):
                    raise ValueError(f"Metric {experiment}/{method}/{metric} must be numeric")
                base[experiment][method][metric] = float(value)
    return base


def add_relative_mse(scores: dict[str, dict[str, dict[str, float]]]) -> None:
    for experiment, exp_data in scores.items():
        methods = exp_data if isinstance(exp_data, dict) else {}
        ols_mse = methods.get("ols_optimal", {}).get("mse")
        if not isinstance(ols_mse, (int, float)) or ols_mse <= 0:
            continue
        for metrics in methods.values():
            mse = metrics.get("mse")
            if isinstance(mse, (int, float)):
                metrics["relative_mse_to_ols"] = float(mse / ols_mse)


def wrap_scores(scores: dict[str, dict[str, dict[str, float]]]) -> dict:
    return {"experiments": {experiment: {"results": methods} for experiment, methods in scores.items()}}


def main() -> None:
    args = parse_args()
    scores = {
        experiment: evaluate_linear_baselines_numpy(
            n_points=n_points,
            n_samples=args.n_samples,
            embedding_dim=5,
            constant_z=-1,
            seed=TEST_SEED + n_points,
        )
        for experiment, n_points in EXPERIMENTS.items()
    }

    if args.method_json is not None:
        if not args.method_json.exists():
            raise FileNotFoundError(f"Method result JSON not found: {args.method_json}")
        with open(args.method_json, "r") as f:
            scores = deep_merge_scores(scores, json.load(f))

    add_relative_mse(scores)
    wrapped = wrap_scores(scores)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(wrapped, f, indent=2)
        f.write("\n")
    print(json.dumps(wrapped, indent=2))


if __name__ == "__main__":
    main()
