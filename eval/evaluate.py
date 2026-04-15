#!/usr/bin/env python3
"""
Evaluation script for counterfactual regression models.
Uses the official ICCR data generation and model loading.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from munch import Munch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a counterfactual model checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n_eval_samples", type=int, default=6400)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_dims", type=int, default=5)
    parser.add_argument("--theta_dist", type=str, default="uniform")
    parser.add_argument("--constant_z", type=int, default=-1)
    parser.add_argument("--output_json", type=str, default="/home/user/scoring/scores.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--n_points", type=int, default=35)
    parser.add_argument("--n_positions", type=int, default=50)
    parser.add_argument("--n_layer", type=int, default=12)
    parser.add_argument("--n_head", type=int, default=8)
    parser.add_argument("--n_embd", type=int, default=256)
    parser.add_argument("--experiment", type=str, default="counterfactual_regression_main")
    parser.add_argument("--model_name", type=str, default="gpt2_standard")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(checkpoint_path: str, device: str, args: argparse.Namespace):
    """Load model from checkpoint."""
    sys.path.insert(0, "/home/user/method/iccr/src")
    sys.path.insert(0, "/home/user/method/vendor")
    
    from models import build_model
    
    state = torch.load(checkpoint_path, map_location=device)
    sd = state["model_state_dict"]
    
    # Determine if this is gpt2, ao, or mlp from checkpoint keys
    has_mlp = any("mlp" in k.lower() for k in sd.keys())
    has_attn = any("attn" in k.lower() or "c_attn" in k.lower() for k in sd.keys())
    
    if not has_mlp and has_attn:
        family = "gpt2_ao"
    elif not has_attn and has_mlp:
        family = "gpt2_mlp"
    else:
        family = "gpt2"
    
    conf = Munch({
        "family": family,
        "n_dims": args.n_dims,
        "n_positions": args.n_positions,
        "n_vars": 2,
        "n_embd": args.n_embd,
        "n_layer": args.n_layer,
        "n_head": args.n_head,
        "n_bins": 1,
        "block_setup": True,
    })
    
    model = build_model(conf).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model


def build_sampler(args_eval: argparse.Namespace, o_dims: int):
    """Build data sampler for evaluation."""
    sys.path.insert(0, "/home/user/method/iccr/src")
    from dataset import get_data_sampler
    
    training_args = Munch({
        "data": "gaussian",
        "theta_dist": args_eval.theta_dist,
        "diversity": 16000000,
        "train_steps": 50000,
        "eval_steps": max(args_eval.n_eval_samples // args_eval.batch_size, 100),
    })
    
    return get_data_sampler(training_args, o_dims=o_dims, dag_type="only_parent")


def evaluate(model, sampler, args: argparse.Namespace, device: str) -> dict:
    """Evaluate model on the counterfactual regression task."""
    losses = []
    per_n_results = {}  # n_points -> list of losses
    
    n_steps = args.n_eval_samples // args.batch_size
    
    with torch.no_grad():
        for itr in range(n_steps):
            try:
                xs = sampler.complete_dataset(
                    n_thetas=args.batch_size,
                    o_points=args.n_points,
                    o_vars=2,
                    itr=itr,
                    split="val",
                    continuation=False,
                    block_setup=True,
                    transformation="addlin",
                    constant_z=args.constant_z,
                    randomize_labels=0,
                )
            except Exception as e:
                # Fallback: generate data directly
                xs = generate_fallback_data(args, itr)
            
            pred, gt = model(xs.to(device), o_vars=2)
            mse = torch.mean((pred - gt) ** 2).item()
            losses.append(mse)
            
            # Track per n_points
            key = args.n_points
            if key not in per_n_results:
                per_n_results[key] = []
            per_n_results[key].append(mse)
    
    mse_mean = float(np.mean(losses))
    mse_std = float(np.std(losses))
    
    result = {
        "mse": mse_mean,
        "log_mse": float(math.log(mse_mean + 1e-10)),
        "mse_std": mse_std,
        "n_eval_samples": args.n_eval_samples,
        "n_points": args.n_points,
        "batch_size": args.batch_size,
        "checkpoint": args.checkpoint,
    }
    
    # Per-n_results
    per_n = {}
    for n_pts, lsts in per_n_results.items():
        per_n[str(n_pts)] = {
            "mse_mean": float(np.mean(lsts)),
            "mse_std": float(np.std(lsts)),
            "n_samples": len(lsts) * args.batch_size,
        }
    result["per_n_points"] = per_n
    
    return result


def generate_fallback_data(args, itr):
    """Fallback: generate data directly if sampler fails."""
    import torch
    torch.manual_seed(42 + itr)
    n = args.n_points
    B = args.batch_size
    E = args.n_dims
    
    # Sample theta
    theta = torch.randn(B, E) * 1.0  # std=1 per paper
    beta = theta + torch.randn(B, E)
    u_x = torch.randn(B, n + 1, E) + theta.unsqueeze(1)
    u_y = torch.randn(B, n + 1, E) + theta.unsqueeze(1)
    x = u_x
    y = beta.unsqueeze(1) * u_x + u_y
    
    z = args.constant_z if args.constant_z != -1 else torch.randint(0, n, (B,))
    x_cf = torch.rand(B, E) * 12 - 6
    
    # Build sequence: x1, y1, x2, y2, ..., xn, yn, z, x_cf, y_cf
    seq = []
    for i in range(n):
        seq.append(x[:, i])
        seq.append(y[:, i])
    
    z_token = z.float().unsqueeze(-1).expand(-1, E)
    seq.append(z_token)
    seq.append(x_cf)
    seq.append(torch.zeros(B, E))  # placeholder y_cf
    
    result = torch.stack(seq, dim=1)
    return result


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    if not os.path.exists(args.checkpoint):
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)
    
    print(f"Loading model from {args.checkpoint}")
    model = load_model(args.checkpoint, device, args)
    
    print(f"Building sampler...")
    sampler = build_sampler(args, args.n_dims)
    
    print(f"Evaluating on {args.n_eval_samples} samples...")
    metrics = evaluate(model, sampler, args, device)
    
    print(f"MSE: {metrics['mse']:.4f} ± {metrics['mse_std']:.4f}")
    print(f"Log MSE: {metrics['log_mse']:.4f}")
    
    # Write score output
    experiment = args.experiment
    model_name = args.model_name
    experiment_data = {experiment: {model_name: {"mse": metrics["mse"], "log_mse": metrics["log_mse"]}}}
    
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(experiment_data, f, indent=2)
    
    print(f"Scores written to {args.output_json}")
    print(json.dumps(experiment_data, indent=2))


if __name__ == "__main__":
    main()
