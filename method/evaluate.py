#!/usr/bin/env python3
"""
Evaluation script for In-Context Counterfactual Reasoning.

Evaluates trained models on counterfactual regression benchmarks.

Reference: Miller et al. 2025, "Counterfactual reasoning: an analysis of in-context emergence"
"""

import os
import json
import argparse
import random
from datetime import datetime

import numpy as np
import torch

from method.dataset import CounterfactualDataGenerator
from method.model import build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate counterfactual regression model")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pt file)")
    parser.add_argument("--n_eval_samples", type=int, default=6400,
                        help="Number of evaluation sequences")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_dims", type=int, default=5)
    parser.add_argument("--theta_dist", type=str, default="uniform")
    parser.add_argument("--constant_z", type=int, default=14)
    parser.add_argument("--output_json", type=str, default="/home/user/scoring/scores.json",
                        help="Path to write scores.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    # Optional: evaluate at specific n_points values
    parser.add_argument("--eval_n_points", type=int, nargs="+", default=None,
                        help="Specific n_points values to evaluate at")
    return parser.parse_args()


def evaluate_at_n_points(model, data_gen, n_points: int, n_samples: int, batch_size: int, device: str):
    """Evaluate model at a specific number of in-context examples."""
    model.eval()
    losses = []
    z_for_gen = data_gen.constant_z

    n_batches = (n_samples + batch_size - 1) // batch_size

    with torch.no_grad():
        for _ in range(n_batches):
            seq, target, z_indices = data_gen.sample_sequence(
                n_points=n_points,
                block_setup=True,
                constant_z=z_for_gen,
            )
            seq = seq.to(device)
            target = target.to(device)

            pred, loss = model(seq)
            losses.append(loss.item())

    mse = np.mean(losses)
    mse_std = np.std(losses)
    log_mse = np.log(mse + 1e-10)
    return mse, mse_std, log_mse


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.device:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[{datetime.now()}] Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    # Build model from checkpoint config
    config = checkpoint.get("config", {})
    n_dims = args.n_dims if args.n_dims else config.get("n_dims", 5)
    variant = config.get("variant", "standard")
    d_model = config.get("d_model", 128)
    n_layer = config.get("n_layer", 6)
    n_head = config.get("n_head", 4)
    n_positions = config.get("n_positions", 50)
    theta_dist = args.theta_dist if args.theta_dist else config.get("theta_dist", "uniform")
    transformation = config.get("transformation", "addlin")
    constant_z = args.constant_z if args.constant_z > 0 else config.get("constant_z", 14)

    print(f"Model config: variant={variant}, n_dims={n_dims}, d_model={d_model}, "
          f"n_layer={n_layer}, n_head={n_head}, theta_dist={theta_dist}")

    model = build_model(
        n_dims=n_dims,
        n_positions=n_positions,
        n_vars=2,
        d_model=d_model,
        n_layer=n_layer,
        n_head=n_head,
        block_setup=True,
        variant=variant,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Data generator
    data_gen = CounterfactualDataGenerator(
        embedding_dim=n_dims,
        batch_size=args.batch_size,
        seed=args.seed,
        theta_dist=theta_dist,
        transformation=transformation,
    )
    data_gen.constant_z = constant_z if constant_z > 0 else None

    # Determine n_points values to evaluate
    if args.eval_n_points:
        n_points_list = args.eval_n_points
    else:
        # Evaluate at key points as in the paper
        n_points_list = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]

    # Compute theoretical variance
    # For linear: Var(Y^CF) = (1 + Var(θ)) * (Var(X^CF) + 1)
    # With X^CF ~ U([-6,6]^E), Var(X^CF) = 12, and Var(θ) = 12 for uniform
    # So Var(Y^CF) = (1+12)*(12+1) = 13*13 = 169
    theoretical_var = 169.0
    print(f"Theoretical variance: {theoretical_var}")
    print(f"log(Var): {np.log(theoretical_var):.4f}")

    # Evaluate
    results = {}
    for n_points in n_points_list:
        mse, mse_std, log_mse = evaluate_at_n_points(
            model, data_gen, n_points, args.n_eval_samples, args.batch_size, device
        )
        ratio_to_var = mse / theoretical_var
        print(f"  n_points={n_points:2d}: MSE={mse:.6f} ± {mse_std:.6f}, "
              f"log_MSE={log_mse:.4f}, ratio={ratio_to_var:.4f}")
        results[f"mse_{n_points}"] = mse
        results[f"mse_std_{n_points}"] = mse_std
        results[f"log_mse_{n_points}"] = log_mse

    # Primary result: 35 examples (main paper figure)
    primary_mse = results.get("mse_35", results.get("mse_50", None))
    primary_log_mse = results.get("log_mse_35", results.get("log_mse_50", None))

    # Write scores.json
    scores = {
        "counterfactual_regression_main": {
            f"{variant}_standard": {
                "mse_35_examples": results.get("mse_35", primary_mse),
                "log_mse_35_examples": results.get("log_mse_35", primary_log_mse),
            }
        }
    }

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"\nWrote scores to {args.output_json}")

    # Also save detailed results
    detail_path = args.output_json.replace(".json", "_detailed.json")
    with open(detail_path, "w") as f:
        json.dump({
            "config": config,
            "args": vars(args),
            "results": results,
            "theoretical_variance": theoretical_var,
            "timestamp": str(datetime.now()),
        }, f, indent=2, default=str)
    print(f"Wrote detailed results to {detail_path}")


if __name__ == "__main__":
    main()
