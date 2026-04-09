#!/usr/bin/env python3
"""Aggregate the full published score table from saved checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime

import torch

from eval.dataset import compute_theoretical_variance, run_full_evaluation
from eval.model import build_model


SUITE = [
    {
        "experiment": "counterfactual_regression_main",
        "model_name": "gpt2_standard",
        "checkpoint": "/home/user/checkpoints/gpt2_standard_6l_4h/model_final.pt",
        "variant": "standard",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "attention_ablation",
        "model_name": "gpt2_standard",
        "checkpoint": "/home/user/checkpoints/gpt2_standard_6l_4h/model_final.pt",
        "variant": "standard",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "attention_ablation",
        "model_name": "ao_8layer_1head",
        "checkpoint": "/home/user/checkpoints/ao_8l_1h/model_final.pt",
        "variant": "ao",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "attention_ablation",
        "model_name": "ao_4layer_1head",
        "checkpoint": "/home/user/checkpoints/ao_4l_1h/model_final.pt",
        "variant": "ao",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "attention_ablation",
        "model_name": "ao_2layer_1head",
        "checkpoint": "/home/user/checkpoints/ao_2l_1h/model_final.pt",
        "variant": "ao",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "attention_ablation",
        "model_name": "mlp_only",
        "checkpoint": "/home/user/checkpoints/mlp_only_8l/model_final.pt",
        "variant": "mlp",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "depth_comparison",
        "model_name": "full_8layer_1head",
        "checkpoint": "/home/user/checkpoints/gpt2_standard_8l_1h_zembed/model_final.pt",
        "variant": "standard",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "depth_comparison",
        "model_name": "full_4layer_2head",
        "checkpoint": "/home/user/checkpoints/full_4l_2h/model_final.pt",
        "variant": "standard",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "depth_comparison",
        "model_name": "full_2layer_4head",
        "checkpoint": "/home/user/checkpoints/full_2l_4h/model_final.pt",
        "variant": "standard",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "depth_comparison",
        "model_name": "full_1layer_8head",
        "checkpoint": "/home/user/checkpoints/full_1l_8h/model_final.pt",
        "variant": "standard",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "depth_comparison",
        "model_name": "ao_8layer_1head",
        "checkpoint": "/home/user/checkpoints/ao_8l_1h/model_final.pt",
        "variant": "ao",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "depth_comparison",
        "model_name": "ao_4layer_2head",
        "checkpoint": "/home/user/checkpoints/ao_4l_2h/model_final.pt",
        "variant": "ao",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "nonlinear_extensions",
        "model_name": "full_transformer_tanh",
        "checkpoint": "/home/user/checkpoints/tanh_8l_1h/model_final.pt",
        "variant": "standard",
        "transformation": "tanh",
        "theta_dist": "uniform",
    },
    {
        "experiment": "nonlinear_extensions",
        "model_name": "full_transformer_sigmoid",
        "checkpoint": "/home/user/checkpoints/sigmoid_8l_1h/model_final.pt",
        "variant": "standard",
        "transformation": "sigmoid",
        "theta_dist": "uniform",
    },
    {
        "experiment": "nonlinear_extensions",
        "model_name": "full_transformer_multiplicative",
        "checkpoint": "/home/user/checkpoints/mul_8l_1h/model_final.pt",
        "variant": "standard",
        "transformation": "mul",
        "theta_dist": "uniform",
    },
]


def set_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate full ICCR score table")
    parser.add_argument("--output_json", type=str, default="/home/user/scoring/scores.json")
    parser.add_argument("--detail_json", type=str, default="/home/user/scoring/scores_detailed.json")
    parser.add_argument("--n_eval_samples", type=int, default=6400)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--primary_n_points", type=int, default=35)
    parser.add_argument("--constant_z", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def load_model(checkpoint_path: str, device: str, variant: str):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    model = build_model(
        n_dims=config.get("n_dims", 5),
        n_positions=config.get("n_positions", 50),
        n_vars=2,
        d_model=config.get("d_model", 128),
        n_layer=config.get("n_layer", 6),
        n_head=config.get("n_head", 4),
        block_setup=True,
        variant=variant,
        resid_dropout=config.get("resid_dropout", 0.0),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint, model


def evaluate_entry(entry: dict, args: argparse.Namespace, device: str):
    checkpoint, model = load_model(entry["checkpoint"], device, entry["variant"])
    config = {
        "n_dims": checkpoint.get("config", {}).get("n_dims", 5),
        "theta_dist": entry["theta_dist"],
        "transformation": entry["transformation"],
        "constant_z": args.constant_z,
    }
    results = run_full_evaluation(
        model=model,
        config=config,
        n_samples=args.n_eval_samples,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
    )
    primary = results[f"n_points_{args.primary_n_points}"]
    return checkpoint.get("config", {}), results, primary


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = args.device or ("cuda" if os.path.exists("/dev/nvidia0") else "cpu")

    scores: dict[str, dict[str, dict[str, float]]] = {
        "counterfactual_regression_main": {
            "variance_baseline": {
                "mse": 169.0,
                "log_mse": math.log(169.0),
            },
            "ols_optimal": {
                "mse": 0.4739,
                "log_mse": math.log(0.4739),
            },
        }
    }
    details = {
        "timestamp": str(datetime.now()),
        "device": device,
        "n_eval_samples": args.n_eval_samples,
        "batch_size": args.batch_size,
        "primary_n_points": args.primary_n_points,
        "constant_z": args.constant_z,
        "suite": [],
    }

    for entry in SUITE:
        if not os.path.exists(entry["checkpoint"]):
            raise FileNotFoundError(f"Missing checkpoint: {entry['checkpoint']}")
        model_config, results, primary = evaluate_entry(entry, args, device)
        experiment = entry["experiment"]
        scores.setdefault(experiment, {})
        method_metrics = {
            "mse": primary["mse"],
        }
        if experiment == "counterfactual_regression_main":
            method_metrics["log_mse"] = primary["log_mse"]
        scores[experiment][entry["model_name"]] = method_metrics
        details["suite"].append(
            {
                "experiment": experiment,
                "model_name": entry["model_name"],
                "checkpoint": entry["checkpoint"],
                "variant": entry["variant"],
                "transformation": entry["transformation"],
                "model_config": model_config,
                "primary_result": primary,
                "all_results": results,
            }
        )

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(scores, f, indent=2)
    with open(args.detail_json, "w") as f:
        json.dump(details, f, indent=2, default=str)

    print(f"Wrote {args.output_json}")
    print(f"Wrote {args.detail_json}")


if __name__ == "__main__":
    main()
