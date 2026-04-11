#!/usr/bin/env python3
"""Evaluate all checkpoints across all n_points values."""
import os, sys, json
sys.path.insert(0, "/home/user")
import torch
from datetime import datetime

from eval.dataset import CounterfactualDataGenerator, evaluate_model, run_full_evaluation
from eval.model import build_model

def set_seed(seed=42):
    import random, numpy as np
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

ckpt_dir = "/home/user/checkpoints/gpt2_standard_8l_1h_fixed"
device = "cuda" if (torch.cuda.is_available() or os.path.exists("/dev/nvidia0")) else "cpu"
print(f"Device: {device}")

config = {
    "n_dims": 5,
    "theta_dist": "uniform",
    "transformation": "addlin",
    "constant_z": -1,
}

checkpoints = sorted([f for f in os.listdir(ckpt_dir) if f.endswith(".pt") and f.startswith("model_step")])
print(f"Found {len(checkpoints)} checkpoints: {checkpoints}")

all_results = {}
for ckpt_name in checkpoints:
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    print(f"\n[{datetime.now()}] Loading {ckpt_name}...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})

    model = build_model(
        n_dims=5, n_positions=50, n_vars=2,
        d_model=cfg.get("d_model", 128),
        n_layer=cfg.get("n_layer", 6),
        n_head=cfg.get("n_head", 4),
        block_setup=True, variant="standard",
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    results = run_full_evaluation(model, config, n_samples=6400, batch_size=64, device=device, seed=42)

    # Find best n_points (lowest MSE)
    best_n, best_mse = 35, 999
    for key, val in results.items():
        if val["mse"] < best_mse:
            best_mse = val["mse"]
            best_n = int(key.split("_")[-1])

    all_results[ckpt_name] = {"results": results, "best_n": best_n, "best_mse": best_mse}
    print(f"  Best: n={best_n}, MSE={best_mse:.6f}")
    print(f"  n=35: MSE={results.get('n_points_35', {}).get('mse', 'N/A'):.6f}")

# Summary table
print("\n" + "="*80)
print(f"{'Checkpoint':<30} {'n=35 MSE':>12} {'Best MSE':>12} {'Best n':>7}")
print("="*80)
for ckpt_name, data in all_results.items():
    r = data["results"]
    print(f"{ckpt_name:<30} {r.get('n_points_35', {}).get('mse', float('nan')):>12.6f} {data['best_mse']:>12.6f} {data['best_n']:>7}")

# Save
out_path = "/home/user/checkpoints/all_checkpoint_evaluations.json"
with open(out_path, "w") as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"\nSaved to {out_path}")
