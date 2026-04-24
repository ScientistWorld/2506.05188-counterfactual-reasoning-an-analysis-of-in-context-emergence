#!/usr/bin/env python3
"""Evaluate an official ICCR SDE checkpoint on held-out cyclic-sequence data."""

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

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "method" / "iccr" / "src"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an official ICCR SDE run directory")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--experiment", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--eval_steps", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_points", type=int, default=None)
    parser.add_argument("--poisson", type=int, default=None)
    parser.add_argument("--number_events", type=int, default=None)
    parser.add_argument("--lamb", type=float, default=None)
    parser.add_argument("--max_time", type=float, default=None)
    parser.add_argument("--diffusion", type=int, default=None)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--detail_json", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(run_dir: Path) -> Munch:
    config_path = run_dir / "config.yaml"
    with open(config_path, "r") as f:
        payload = yaml.safe_load(f)
    return Munch.fromDict(payload)


def load_model(run_dir: Path, conf: Munch, device: str):
    sys.path.insert(0, str(SRC_DIR))

    from models import build_model

    state = torch.load(run_dir / "state.pt", map_location=device)
    model = build_model(conf.model).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model, state


def build_sampler(conf: Munch, eval_steps: int):
    sys.path.insert(0, str(SRC_DIR))

    from sde import get_sde_data_sampler

    conf.training.eval_steps = max(int(conf.training.eval_steps), eval_steps)
    return get_sde_data_sampler(conf.training, o_dims=conf.model.n_dims, **conf.training.data_kwargs)


def evaluate(conf: Munch, model, args: argparse.Namespace, device: str) -> dict:
    sys.path.insert(0, str(SRC_DIR))

    from tasks import masked_mean_squared_error

    poisson = int(conf.training.poisson if args.poisson is None else args.poisson)
    number_events = conf.training.number_events if args.number_events is None else args.number_events
    lamb = float(conf.training.lamb if args.lamb is None else args.lamb)
    max_time = float(conf.training.max_time if args.max_time is None else args.max_time)
    diffusion = int(conf.training.diffusion if args.diffusion is None else args.diffusion)
    n_points = int(conf.model.n_positions if args.n_points is None else args.n_points)
    batch_size = int(args.batch_size or conf.training.batch_size)

    sampler = build_sampler(conf, args.eval_steps)
    losses = []
    observed_points = []

    with torch.no_grad():
        for itr in range(args.eval_steps):
            xs = sampler.complete_sde_dataset(
                n_thetas=batch_size,
                o_vars=conf.model.n_vars,
                lamb=lamb,
                max_time=max_time,
                n_points=n_points,
                itr=itr,
                split="val",
                poisson=bool(poisson),
                ode=bool(conf.training.ode),
                diffusion_parameter=diffusion,
                number_events=number_events,
            )
            pred, gt, mask = model(xs.to(device), o_vars=conf.model.n_vars)
            mse_thetas = torch.zeros(batch_size, dtype=torch.float32)
            for theta_idx in range(batch_size):
                mse_thetas[theta_idx] = masked_mean_squared_error(
                    pred[theta_idx].cpu(),
                    gt[theta_idx].cpu(),
                    mask[theta_idx].cpu(),
                )
            losses.append(torch.mean(mse_thetas).item())
            observed_points.append(int(getattr(sampler, "o_points", 0)))

    mse = float(np.mean(losses))
    return {
        "mse": mse,
        "log_mse": float(math.log(mse + 1e-10)),
        "mse_std": float(np.std(losses)),
        "mean_o_points": float(np.mean(observed_points)) if observed_points else 0.0,
        "eval_steps": args.eval_steps,
        "batch_size": batch_size,
        "n_points_cap": n_points,
        "poisson": poisson,
        "number_events": number_events,
        "lamb": lamb,
        "max_time": max_time,
        "diffusion": diffusion,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    run_dir = Path(args.run_dir)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    conf = load_config(run_dir)
    model, state = load_model(run_dir, conf, device)
    metrics = evaluate(conf, model, args, device)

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
