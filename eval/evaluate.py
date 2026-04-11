#!/usr/bin/env python3
"""Standalone single-checkpoint evaluation using only eval/ code."""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime

import torch

from eval.dataset import compute_theoretical_variance, run_full_evaluation
from eval.model import build_model


def set_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate one checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n_eval_samples", type=int, default=6400)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_dims", type=int, default=5)
    parser.add_argument("--theta_dist", type=str, default="uniform")
    parser.add_argument("--transformation", type=str, default="addlin")
    parser.add_argument("--constant_z", type=int, default=-1)
    parser.add_argument("--model_variant", type=str, default="standard")
    parser.add_argument("--model_type", type=str, default="proposed")
    parser.add_argument("--model_name", type=str, default="gpt2_standard")
    parser.add_argument("--experiment", type=str, default="counterfactual_regression_main")
    parser.add_argument("--output_json", type=str, default="/home/user/scoring/scores.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--primary_n_points", type=int, default=35)
    return parser.parse_args()


def load_model(checkpoint_path: str, device: str, variant_override: str | None = None):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = checkpoint.get("config", {})
    variant = variant_override or model_config.get("variant", "standard")
    model = build_model(
        n_dims=model_config.get("n_dims", 5),
        n_positions=model_config.get("n_positions", 50),
        n_vars=2,
        d_model=model_config.get("d_model", 128),
        n_layer=model_config.get("n_layer", 6),
        n_head=model_config.get("n_head", 4),
        block_setup=True,
        variant=variant,
        resid_dropout=model_config.get("resid_dropout", 0.0),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint, model


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = args.device or ("cuda" if os.path.exists("/dev/nvidia0") else "cpu")
    print(f"[{datetime.now()}] Evaluation starting on device: {device}")
    print(f"Loading checkpoint: {args.checkpoint}")

    checkpoint, model = load_model(args.checkpoint, device, args.model_variant)
    model_config = checkpoint.get("config", {})

    config = {
        "n_dims": args.n_dims or model_config.get("n_dims", 5),
        "theta_dist": args.theta_dist or model_config.get("theta_dist", "uniform"),
        "transformation": args.transformation or model_config.get("transformation", "addlin"),
        "constant_z": args.constant_z if args.constant_z >= 0 else model_config.get("constant_z", -1),
    }

    results = run_full_evaluation(
        model=model,
        config=config,
        n_samples=args.n_eval_samples,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
    )
    chosen = results[f"n_points_{args.primary_n_points}"]
    theoretical_variance = compute_theoretical_variance(config["theta_dist"])

    output = {
        args.experiment: {
            args.model_name: {
                "mse": chosen["mse"],
                "log_mse": chosen["log_mse"],
            }
        }
    }
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(output, f, indent=2)

    detail_path = args.output_json.replace(".json", "_detailed.json")
    with open(detail_path, "w") as f:
        json.dump(
            {
                "checkpoint": args.checkpoint,
                "experiment": args.experiment,
                "model_name": args.model_name,
                "model_type": args.model_type,
                "config": config,
                "model_config": model_config,
                "primary_n_points": args.primary_n_points,
                "results": results,
                "theoretical_variance": theoretical_variance,
                "derived_metrics": {
                    "primary_log_mse": math.log(chosen["mse"] + 1e-10),
                },
                "timestamp": str(datetime.now()),
            },
            f,
            indent=2,
            default=str,
        )
    print(f"Wrote scores to {args.output_json}")
    print(f"Wrote details to {detail_path}")


if __name__ == "__main__":
    main()
