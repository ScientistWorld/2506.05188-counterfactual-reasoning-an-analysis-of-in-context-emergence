#!/usr/bin/env python3
"""Closed-form OLS baseline for the additive counterfactual regression task."""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, "/home/user")
from data.dataset import evaluate_linear_baselines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the OLS counterfactual baseline")
    parser.add_argument("--n_points", type=int, default=35)
    parser.add_argument("--n_eval_samples", type=int, default=6400)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_dims", type=int, default=5)
    parser.add_argument("--theta_dist", type=str, default="uniform")
    parser.add_argument("--transformation", type=str, default="addlin")
    parser.add_argument("--constant_z", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_json", type=str, default="/home/user/tmp/ols_baseline_scores.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_linear_baselines(
        n_points=args.n_points,
        n_samples=args.n_eval_samples,
        batch_size=args.batch_size,
        embedding_dim=args.n_dims,
        theta_dist=args.theta_dist,
        transformation=args.transformation,
        constant_z=args.constant_z,
        seed=args.seed,
    )

    payload = {
        "counterfactual_regression_main": {
            "variance_baseline": metrics["variance_baseline"],
            "ols_optimal": metrics["ols_optimal"],
        }
    }
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
