#!/usr/bin/env python3
"""
Standalone evaluation script — uses only code in eval/, not method/.

Reference: Miller et al. 2025, "Counterfactual reasoning: an analysis of in-context emergence"
"""

import os
import sys
sys.path.insert(0, "/home/user")

import json
import argparse
from datetime import datetime

import torch

# Ensure eval module is importable
sys.path.insert(0, "/home/user")

from eval.dataset import (
    CounterfactualDataGenerator,
    compute_theoretical_variance,
    evaluate_model,
    run_full_evaluation,
    build_scores_json,
)
from eval.model import build_model


def set_seed(seed: int):
    import random
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate counterfactual regression model")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pt file)")
    parser.add_argument("--n_eval_samples", type=int, default=6400)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_dims", type=int, default=5)
    parser.add_argument("--theta_dist", type=str, default="uniform")
    parser.add_argument("--transformation", type=str, default="addlin")
    parser.add_argument("--constant_z", type=int, default=14)
    parser.add_argument("--model_variant", type=str, default="standard")
    parser.add_argument("--model_type", type=str, default="proposed",
                        help="Type: proposed or baseline")
    parser.add_argument("--model_name", type=str, default="gpt2_standard")
    parser.add_argument("--experiment", type=str, default="counterfactual_regression_main",
                        help="Experiment name in scores.json")
    parser.add_argument("--output_json", type=str, default="/home/user/scoring/scores.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = args.device or ("cuda" if os.path.exists("/dev/nvidia0") else "cpu")
    print(f"[{datetime.now()}] Evaluation starting on device: {device}")

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

    model_config = checkpoint.get("config", {})
    variant = args.model_variant or model_config.get("variant", "standard")
    d_model = model_config.get("d_model", 128)
    n_layer = model_config.get("n_layer", 6)
    n_head = model_config.get("n_head", 4)
    n_dims = args.n_dims or model_config.get("n_dims", 5)
    theta_dist = args.theta_dist or model_config.get("theta_dist", "uniform")
    transformation = args.transformation or model_config.get("transformation", "addlin")
    constant_z = args.constant_z if args.constant_z > 0 else model_config.get("constant_z", 14)

    print(f"Model: variant={variant}, n_dims={n_dims}, d_model={d_model}, "
          f"n_layer={n_layer}, n_head={n_head}, theta_dist={theta_dist}")

    # Build and load model
    model = build_model(
        n_dims=n_dims,
        n_positions=50,
        n_vars=2,
        d_model=d_model,
        n_layer=n_layer,
        n_head=n_head,
        block_setup=True,
        variant=variant,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Config for data generator
    config = {
        "n_dims": n_dims,
        "theta_dist": theta_dist,
        "transformation": transformation,
        "constant_z": constant_z,
    }

    # Theoretical variance
    theoretical_var = compute_theoretical_variance(theta_dist)
    print(f"Theoretical variance: {theoretical_var}")

    # Run evaluation
    results = run_full_evaluation(
        model=model,
        config=config,
        n_samples=args.n_eval_samples,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
    )

    # Build scores.json
    scores = build_scores_json(
        eval_results=results,
        model_name=args.model_name,
        model_type=args.model_type,
        primary_n_points=35,
        experiment=args.experiment,
    )

    # Write scores.json
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"\nWrote scores to {args.output_json}")

    # Write detailed results
    detail_path = args.output_json.replace(".json", "_detailed.json")
    with open(detail_path, "w") as f:
        json.dump({
            "config": config,
            "model_config": model_config,
            "args": vars(args),
            "results": results,
            "theoretical_variance": theoretical_var,
            "timestamp": str(datetime.now()),
        }, f, indent=2, default=str)
    print(f"Wrote detailed results to {detail_path}")


if __name__ == "__main__":
    main()
