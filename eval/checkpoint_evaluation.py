#!/usr/bin/env python3
"""Evaluate a directory of compatible checkpoints across all n_points values."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import torch

sys.path.insert(0, "/home/user")

from eval.dataset import run_full_evaluation
from eval.model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a directory of ICCR checkpoints")
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--variant", type=str, default="standard")
    parser.add_argument("--n_eval_samples", type=int, default=6400)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int = 42) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    ckpt_dir = args.ckpt_dir
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    device = "cuda" if (torch.cuda.is_available() or os.path.exists("/dev/nvidia0")) else "cpu"
    print(f"Device: {device}")

    config = {
        "n_dims": 5,
        "theta_dist": "uniform",
        "transformation": "addlin",
        "constant_z": -1,
    }

    checkpoints = sorted(
        f for f in os.listdir(ckpt_dir) if f.endswith(".pt") and f.startswith("model_step")
    )
    if not checkpoints:
        raise FileNotFoundError(f"No step checkpoints found in {ckpt_dir}")
    print(f"Found {len(checkpoints)} checkpoints: {checkpoints}")

    all_results: dict[str, dict[str, object]] = {}
    for ckpt_name in checkpoints:
        ckpt_path = os.path.join(ckpt_dir, ckpt_name)
        print(f"\n[{datetime.now()}] Loading {ckpt_name}...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt.get("config", {})

        model = build_model(
            n_dims=5,
            n_positions=50,
            n_vars=2,
            d_model=cfg.get("d_model", 128),
            n_layer=cfg.get("n_layer", 6),
            n_head=cfg.get("n_head", 4),
            block_setup=True,
            variant=args.variant,
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        results = run_full_evaluation(
            model,
            config,
            n_samples=args.n_eval_samples,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed,
        )

        best_n = 35
        best_mse = float("inf")
        for key, val in results.items():
            if val["mse"] < best_mse:
                best_mse = val["mse"]
                best_n = int(key.split("_")[-1])

        all_results[ckpt_name] = {"results": results, "best_n": best_n, "best_mse": best_mse}
        print(f"  Best: n={best_n}, MSE={best_mse:.6f}")
        print(f"  n=35: MSE={results.get('n_points_35', {}).get('mse', float('nan')):.6f}")

    print("\n" + "=" * 80)
    print(f"{'Checkpoint':<30} {'n=35 MSE':>12} {'Best MSE':>12} {'Best n':>7}")
    print("=" * 80)
    for ckpt_name, data in all_results.items():
        result_map = data["results"]
        print(
            f"{ckpt_name:<30} "
            f"{result_map.get('n_points_35', {}).get('mse', float('nan')):>12.6f} "
            f"{data['best_mse']:>12.6f} "
            f"{data['best_n']:>7}"
        )

    output_json = args.output_json or os.path.join(ckpt_dir, "checkpoint_evaluations.json")
    with open(output_json, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved to {output_json}")


if __name__ == "__main__":
    main()
