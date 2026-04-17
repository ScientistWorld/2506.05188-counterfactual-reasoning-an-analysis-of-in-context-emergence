#!/usr/bin/env python3
"""Aggregate the currently reproduced score subset from saved checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from datetime import datetime


SUITE = [
    {
        "experiment": "counterfactual_regression_main",
        "model_name": "gpt2_standard",
        "checkpoint": "/home/user/checkpoints/gpt2_standard_12l_8h_main/model_final.pt",
        "variant": "standard",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "attention_ablation",
        "model_name": "gpt2_standard",
        "checkpoint": "/home/user/checkpoints/gpt2_standard_12l_8h_main/model_final.pt",
        "variant": "standard",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "attention_ablation",
        "model_name": "ao_8layer_1head",
        "checkpoint": "/home/user/checkpoints/ao_8l_1h_ablation/model_final.pt",
        "variant": "ao",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
    {
        "experiment": "attention_ablation",
        "model_name": "mlp_only",
        "checkpoint": "/home/user/checkpoints/mlp_only_8l_1h_ablation/model_final.pt",
        "variant": "mlp",
        "transformation": "addlin",
        "theta_dist": "uniform",
    },
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import torch
    except ModuleNotFoundError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate reproduced ICCR score subset")
    parser.add_argument("--output_json", type=str, default="/home/user/scoring/scores.json")
    parser.add_argument("--detail_json", type=str, default="/home/user/scoring/scores_detailed.json")
    parser.add_argument("--n_eval_samples", type=int, default=6400)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--primary_n_points", type=int, default=35)
    parser.add_argument("--constant_z", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def load_model(checkpoint_path: str, device: str, variant: str):
    import torch

    from method.reproduction_helpers.model import build_model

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
    from data.dataset import run_full_evaluation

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


def evaluate_linear_baselines_numpy(
    n_points: int,
    n_samples: int,
    batch_size: int,
    embedding_dim: int,
    theta_dist: str,
    transformation: str,
    constant_z: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    if theta_dist != "uniform":
        raise ValueError("Baseline-only NumPy evaluation currently supports uniform theta only.")
    if transformation != "addlin":
        raise ValueError("Baseline-only NumPy evaluation currently supports addlin only.")
    rng = random.Random(seed)
    zero_losses: list[float] = []
    ols_losses: list[float] = []

    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    def mean_square(values: list[float]) -> float:
        return sum(v * v for v in values) / len(values)

    for _ in range(n_samples):
        theta = [rng.uniform(-6.0, 6.0) for _ in range(embedding_dim)]
        beta = [theta_i + rng.gauss(0.0, 1.0) for theta_i in theta]

        x_vals: list[list[float]] = []
        y_vals: list[list[float]] = []
        for _point in range(n_points):
            x_vec = [rng.gauss(0.0, 1.0) + theta[d] for d in range(embedding_dim)]
            u_vec = [rng.gauss(0.0, 1.0) + theta[d] for d in range(embedding_dim)]
            y_vec = [beta[d] * x_vec[d] + u_vec[d] for d in range(embedding_dim)]
            x_vals.append(x_vec)
            y_vals.append(y_vec)

        x_cf = [rng.uniform(-6.0, 6.0) for _ in range(embedding_dim)]
        z_index = min(max(0, constant_z), n_points - 1) if constant_z >= 0 else rng.randrange(n_points)

        x_z = x_vals[z_index]
        y_z = y_vals[z_index]
        u_z = [y_z[d] - beta[d] * x_z[d] for d in range(embedding_dim)]
        target = [beta[d] * x_cf[d] + u_z[d] for d in range(embedding_dim)]

        zero_losses.append(mean_square(target))

        beta_hat: list[float] = []
        for d in range(embedding_dim):
            x_dim = [x_vals[i][d] for i in range(n_points)]
            y_dim = [y_vals[i][d] for i in range(n_points)]
            x_mean = mean(x_dim)
            y_mean = mean(y_dim)
            numerator = sum((x_dim[i] - x_mean) * (y_dim[i] - y_mean) for i in range(n_points))
            denominator = sum((x_dim[i] - x_mean) ** 2 for i in range(n_points))
            beta_hat.append(numerator / max(denominator, 1e-8))

        u_hat = [y_z[d] - beta_hat[d] * x_z[d] for d in range(embedding_dim)]
        ols_pred = [beta_hat[d] * x_cf[d] + u_hat[d] for d in range(embedding_dim)]
        ols_losses.append(mean_square([ols_pred[d] - target[d] for d in range(embedding_dim)]))

    zero_mse = mean(zero_losses)
    ols_mse = mean(ols_losses)
    return {
        "variance_baseline": {
            "mse": zero_mse,
            "log_mse": math.log(zero_mse + 1e-10),
        },
        "ols_optimal": {
            "mse": ols_mse,
            "log_mse": math.log(ols_mse + 1e-10),
        },
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    try:
        import torch
    except ModuleNotFoundError:
        torch = None
    device = args.device or ("cuda" if os.path.exists("/dev/nvidia0") else "cpu")

    scores: dict[str, dict[str, dict[str, float]]] = {
        "counterfactual_regression_main": evaluate_linear_baselines_numpy(
            n_points=args.primary_n_points,
            n_samples=args.n_eval_samples,
            batch_size=args.batch_size,
            embedding_dim=5,
            theta_dist="uniform",
            transformation="addlin",
            constant_z=args.constant_z,
            seed=args.seed,
        )
    }
    details = {
        "timestamp": str(datetime.now()),
        "device": device,
        "n_eval_samples": args.n_eval_samples,
        "batch_size": args.batch_size,
        "primary_n_points": args.primary_n_points,
        "constant_z": args.constant_z,
        "contains_proposed_method": False,
        "notes": [],
        "suite": [],
    }

    for entry in SUITE:
        if not os.path.exists(entry["checkpoint"]):
            print(f"Skipping missing checkpoint: {entry['checkpoint']}")
            continue
        if torch is None:
            raise ModuleNotFoundError(
                "torch is required to evaluate learned checkpoints, but it is not "
                "available in the current Python environment."
            )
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
        details["contains_proposed_method"] = True

    proposed_present = any(
        method_name not in {"variance_baseline", "ols_optimal"}
        for methods in scores.values()
        for method_name in methods
    )
    if not proposed_present:
        details["notes"].append(
            "No corrected learned checkpoints were found. The canonical "
            "scores file currently contains only method-agnostic benchmark "
            "comparators generated from the evaluation distribution."
        )
        print(
            "No corrected learned checkpoints were found; writing baseline-only "
            "scores.json."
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
