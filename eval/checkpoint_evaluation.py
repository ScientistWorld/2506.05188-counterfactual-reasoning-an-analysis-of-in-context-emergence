#!/usr/bin/env python3
"""
Evaluate a trained ICCR checkpoint on the counterfactual regression task.
Uses the official ICCR model/data code for correctness.
"""
from __future__ import annotations
import argparse, json, math, os, random, sys
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate ICCR checkpoint")
    p.add_argument("--run_dir", type=str, required=True)
    p.add_argument("--experiment", type=str, default="counterfactual_regression_main")
    p.add_argument("--model_name", type=str, default="gpt2_standard")
    p.add_argument("--n_points", type=int, default=35)
    p.add_argument("--eval_steps", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--output_json", type=str, required=True)
    p.add_argument("--detail_json", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def main():
    args = parse_args()
    set_seed(args.seed)

    # Import ICCR modules
    sys.path.insert(0, "/home/user/method/iccr/src")
    sys.path.insert(0, "/home/user/method/vendor")
    sys.path.insert(0, "/home/user/method")

    import torch
    import yaml
    from munch import Munch
    from models import build_model
    from dataset import get_data_sampler

    run_dir = Path(args.run_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load config
    with open(run_dir / "config.yaml") as f:
        conf = Munch.fromDict(yaml.safe_load(f))

    # Load model
    state = torch.load(run_dir / "state.pt", map_location=device, weights_only=False)
    model = build_model(conf.model).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    train_step = state.get("train_step", -1)
    print(f"Loaded checkpoint: train_step={train_step}, device={device}")

    # Build sampler
    sampler = get_data_sampler(
        conf.training,
        o_dims=conf.model.n_dims,
        dag_type="only_parent"
    )

    # Evaluate
    losses = []
    with torch.no_grad():
        for itr in range(args.eval_steps):
            xs = sampler.complete_dataset(
                n_thetas=args.batch_size,
                o_points=args.n_points,
                o_vars=2,
                itr=itr,
                split="val",
                continuation=False,
                block_setup=True,
                transformation="addlin",
                constant_z=-1,
                randomize_labels=0,
            )
            pred, gt = model(xs.to(device), o_vars=2)
            mse = torch.mean((pred - gt) ** 2).item()
            losses.append(mse)

    mse_mean = float(np.mean(losses))
    mse_std = float(np.std(losses))
    log_mse = float(math.log(mse_mean + 1e-10))

    print(f"MSE: {mse_mean:.4f} ± {mse_std:.4f} (log: {log_mse:.4f})")
    print(f"Trained for {train_step} steps")

    # Write output
    payload = {
        args.experiment: {
            args.model_name: {
                "mse": mse_mean,
                "log_mse": log_mse,
                "mse_std": mse_std,
            }
        }
    }

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(payload, f, indent=2)

    if args.detail_json:
        with open(args.detail_json, "w") as f:
            json.dump({
                "experiment": args.experiment,
                "model_name": args.model_name,
                "mse": mse_mean,
                "log_mse": log_mse,
                "mse_std": mse_std,
                "train_step": int(train_step),
                "device": device,
                "n_points": args.n_points,
                "eval_steps": args.eval_steps,
                "batch_size": args.batch_size,
                "run_dir": str(run_dir),
            }, f, indent=2)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
