#!/usr/bin/env python3
"""Evaluate an official ICCR checkpoint on the linear counterfactual task."""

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
    parser = argparse.ArgumentParser(description="Evaluate an official ICCR run directory")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--experiment", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--n_points", type=int, default=35)
    parser.add_argument("--eval_steps", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--detail_json", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(run_dir: Path) -> Munch:
    config_path = run_dir / "config.yaml"
    with open(config_path, "r") as f:
        payload = yaml.safe_load(f)
    return Munch.fromDict(payload)


def load_model(run_dir: Path, conf: Munch, device: str):
    src_dir = Path("/home/user/method/iccr/src")
    sys.path.insert(0, str(src_dir))

    from models import build_model

    state = torch.load(run_dir / "state.pt", map_location=device)
    model = build_model(conf.model).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model, state


def build_sampler(conf: Munch):
    src_dir = Path("/home/user/method/iccr/src")
    sys.path.insert(0, str(src_dir))

    from dataset import get_data_sampler

    return get_data_sampler(conf.training, o_dims=conf.model.n_dims, **conf.training.data_kwargs)


def evaluate(run_dir: Path, conf: Munch, model, args: argparse.Namespace, device: str) -> dict:
    losses = []
    sampler = build_sampler(conf)

    with torch.no_grad():
        for itr in range(args.eval_steps):
            xs = sampler.complete_dataset(
                n_thetas=args.batch_size,
                o_points=args.n_points,
                o_vars=conf.model.n_vars,
                itr=itr,
                split="val",
                continuation=bool(conf.training.continuation),
                block_setup=bool(conf.model.block_setup),
                transformation=conf.training.transformation,
                constant_z=conf.training.constant_z,
                randomize_labels=bool(conf.training.randomize_labels),
            )
            pred, gt = model(xs.to(device), o_vars=conf.model.n_vars)
            losses.append(torch.mean((pred - gt) ** 2).item())

    mse = float(np.mean(losses))
    return {
        "mse": mse,
        "log_mse": float(math.log(mse + 1e-10)),
        "mse_std": float(np.std(losses)),
        "n_points": args.n_points,
        "eval_steps": args.eval_steps,
        "batch_size": args.batch_size,
        "run_dir": str(run_dir),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    run_dir = Path(args.run_dir)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    conf = load_config(run_dir)
    model, state = load_model(run_dir, conf, device)
    metrics = evaluate(run_dir, conf, model, args, device)

    payload = {
        args.experiment: {
            args.model_name: {
                "mse": metrics["mse"],
                "log_mse": metrics["log_mse"],
            }
        }
    }

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(payload, f, indent=2)

    if args.detail_json:
        with open(args.detail_json, "w") as f:
            json.dump(
                {
                    "experiment": args.experiment,
                    "model_name": args.model_name,
                    "metrics": metrics,
                    "train_step": int(state.get("train_step", -1)),
                    "device": device,
                    "config": conf.toDict(),
                },
                f,
                indent=2,
            )

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
