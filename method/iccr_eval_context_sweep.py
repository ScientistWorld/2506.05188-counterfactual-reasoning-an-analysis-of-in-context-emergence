#!/usr/bin/env python3
"""Evaluate one official ICCR checkpoint across multiple context lengths."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from iccr_eval_official import evaluate, load_config, load_model, set_seed


SWEEP = (
    ("counterfactual_regression_20pt", 20),
    ("counterfactual_regression_main", 35),
    ("counterfactual_regression_50pt", 50),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ICCR context-length sweep")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="gpt2_standard")
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--detail_json", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    run_dir = Path(args.run_dir)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    conf = load_config(run_dir)
    model, state = load_model(run_dir, conf, device)

    payload = {}
    details = {
        "model_name": args.model_name,
        "train_step": int(state.get("train_step", -1)),
        "device": device,
        "run_dir": str(run_dir),
        "experiments": {},
    }

    for experiment, n_points in SWEEP:
        eval_args = argparse.Namespace(
            n_points=n_points,
            eval_steps=args.eval_steps,
            batch_size=args.batch_size,
        )
        metrics = evaluate(run_dir, conf, model, eval_args, device)
        payload[experiment] = {
            args.model_name: {
                "mse": metrics["mse"],
                "log_mse": metrics["log_mse"],
            }
        }
        details["experiments"][experiment] = metrics

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(payload, f, indent=2)

    if args.detail_json:
        with open(args.detail_json, "w") as f:
            json.dump(details, f, indent=2)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
