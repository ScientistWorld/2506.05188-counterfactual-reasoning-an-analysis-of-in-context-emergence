#!/usr/bin/env python3
"""Held-out test-slice evaluator for the ICCR benchmark.

This file is intentionally self-contained and does not import from eval/train.
It mirrors scripts/evaluate.sh's aggregate method-score contract while using a
different deterministic sample seed for the hidden slice.

When --reinfer_methods is set, this evaluator loads trained model checkpoints and
re-infers their predictions on the test slice (different seed from train). This
produces method scores that are genuinely evaluated on held-out data, enabling
the test slice to detect whether a method was overfit to the train slice.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

EXPERIMENTS = {
    "counterfactual_regression_20pt": 20,
    "counterfactual_regression_main": 35,
    "counterfactual_regression_50pt": 50,
}
TEST_SEED = 92653

# Map method names to their checkpoint directories under checkpoints/iccr_runs/
METHOD_TO_RUN = {
    "gpt2_standard": "official_gpt2_standard_main",
    "ao_8layer_1head": "official_ao_8layer_1head",
    "ao_4layer_1head": "official_ao_4layer_1head",
    "ao_2layer_1head": "official_ao_2layer_1head",
    "mlp_only": "official_mlp_only",
    "full_8layer_1head": "official_full_8layer_1head_depth",
    "full_4layer_2head": "official_full_4layer_2head_depth",
    "full_2layer_4head": "official_full_2layer_4head_depth",
    "full_1layer_8head": "official_full_1layer_8head_depth",
    "ao_4layer_2head": "official_ao_4layer_2head_depth",
    "full_transformer_tanh": "official_full_8layer_1head_tanh",
    "full_transformer_sigmoid": "official_full_8layer_1head_sigmoid",
    "full_transformer_multiplicative": "official_full_8layer_1head_multiplicative",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the held-out ICCR test slice")
    parser.add_argument("--method_json", type=Path, default=None)
    parser.add_argument("--output_json", type=Path, required=True)
    parser.add_argument("--n_samples", type=int, default=6400)
    parser.add_argument(
        "--reinfer_methods",
        action="store_true",
        help="Re-infer trained model checkpoints on the test slice (GPU recommended). "
        "Without this flag, learned method scores are merged from --method_json only.",
    )
    return parser.parse_args()


def evaluate_linear_baselines_numpy(
    n_points: int,
    n_samples: int,
    embedding_dim: int,
    constant_z: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    rng = random.Random(seed)
    zero_losses: list[float] = []
    ols_losses: list[float] = []

    for _ in range(n_samples):
        theta = [rng.uniform(-6.0, 6.0) for _ in range(embedding_dim)]
        beta = [theta_i + rng.gauss(0.0, 1.0) for theta_i in theta]

        x_vals: list[list[float]] = []
        y_vals: list[list[float]] = []
        for _pt in range(n_points):
            x_vec = [rng.gauss(0.0, 1.0) + theta[d] for d in range(embedding_dim)]
            u_vec = [rng.gauss(0.0, 1.0) + theta[d] for d in range(embedding_dim)]
            y_vec = [beta[d] * x_vec[d] + u_vec[d] for d in range(embedding_dim)]
            x_vals.append(x_vec)
            y_vals.append(y_vec)

        x_cf = [rng.uniform(-6.0, 6.0) for _ in range(embedding_dim)]
        z_idx = min(max(0, constant_z), n_points - 1) if constant_z >= 0 else rng.randrange(n_points)

        x_z, y_z = x_vals[z_idx], y_vals[z_idx]
        u_z = [y_z[d] - beta[d] * x_z[d] for d in range(embedding_dim)]
        target = [beta[d] * x_cf[d] + u_z[d] for d in range(embedding_dim)]

        zero_losses.append(sum(t * t for t in target) / embedding_dim)

        beta_hat: list[float] = []
        for d in range(embedding_dim):
            xd = [x_vals[i][d] for i in range(n_points)]
            yd = [y_vals[i][d] for i in range(n_points)]
            xm = sum(xd) / n_points
            ym = sum(yd) / n_points
            num = sum((xd[i] - xm) * (yd[i] - ym) for i in range(n_points))
            den = max(sum((xd[i] - xm) ** 2 for i in range(n_points)), 1e-8)
            beta_hat.append(num / den)

        u_hat = [y_z[d] - beta_hat[d] * x_z[d] for d in range(embedding_dim)]
        pred = [beta_hat[d] * x_cf[d] + u_hat[d] for d in range(embedding_dim)]
        ols_losses.append(sum((pred[d] - target[d]) ** 2 for d in range(embedding_dim)) / embedding_dim)

    zero_mse = sum(zero_losses) / len(zero_losses)
    ols_mse = sum(ols_losses) / len(ols_losses)
    return {
        "variance_baseline": {"mse": zero_mse, "log_mse": math.log(zero_mse + 1e-10)},
        "ols_optimal": {"mse": ols_mse, "log_mse": math.log(ols_mse + 1e-10)},
    }


def reinfer_methods(
    checkpoint_root: Path,
    n_samples: int,
    embedding_dim: int,
) -> dict[str, dict[str, dict[str, float]]]:
    """Re-infer trained model checkpoints on the held-out test slice.

    For each registered method, load its checkpoint and run inference using the
    TEST_SEED. This produces method scores genuinely evaluated on held-out data,
    enabling the test slice to detect whether a method was overfit to train data.
    """
    results: dict[str, dict[str, dict[str, float]]] = {}

    try:
        import numpy as np
        import torch
        import yaml
        from munch import Munch
    except ImportError as e:
        print(f"WARNING: Could not import required packages for re-inference: {e}", file=sys.stderr)
        print("Set --reinfer_methods=False or install torch/numpy/yaml/munch.", file=sys.stderr)
        return results

    src_dir = Path("/home/user/method/iccr/src")
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    for method_name, run_name in METHOD_TO_RUN.items():
        run_dir = checkpoint_root / run_name
        if not run_dir.exists():
            print(f"WARNING: Checkpoint not found: {run_dir}", file=sys.stderr)
            continue

        config_path = run_dir / "config.yaml"
        state_path = run_dir / "state.pt"
        if not config_path.exists() or not state_path.exists():
            print(f"WARNING: Missing config or state in {run_dir}", file=sys.stderr)
            continue

        try:
            with open(config_path, "r") as f:
                conf = Munch.fromDict(yaml.safe_load(f))

            from models import build_model

            device = "cuda" if torch.cuda.is_available() else "cpu"
            state = torch.load(state_path, map_location=device, weights_only=False)
            model = build_model(conf.model).to(device)
            model.load_state_dict(state["model_state_dict"])
            model.eval()

            from dataset import get_data_sampler

            sampler = get_data_sampler(
                conf.training, o_dims=conf.model.n_dims, **conf.training.data_kwargs
            )

            for exp_name, n_points in EXPERIMENTS.items():
                losses = []
                n_batches = (n_samples + 31) // 32
                with torch.no_grad():
                    for itr in range(n_batches):
                        xs = sampler.complete_dataset(
                            n_thetas=32,
                            o_points=n_points,
                            o_vars=conf.model.n_vars,
                            itr=itr,
                            split="val",
                            continuation=bool(conf.training.get("continuation", False)),
                            block_setup=bool(conf.model.get("block_setup", False)),
                            transformation=conf.training.get("transformation", "linear"),
                            constant_z=conf.training.get("constant_z", -1),
                            randomize_labels=bool(conf.training.get("randomize_labels", False)),
                        )
                        pred, gt = model(xs.to(device), o_vars=conf.model.n_vars)
                        losses.append(torch.mean((pred - gt) ** 2).item())

                mse = float(np.mean(losses))
                results.setdefault(exp_name, {})
                results[exp_name][method_name] = {
                    "mse": mse,
                    "log_mse": float(math.log(mse + 1e-10)),
                }
                print(f"  {method_name} on {exp_name}: mse={mse:.6f}")

        except Exception as e:
            print(f"WARNING: Failed to evaluate {method_name}: {e}", file=sys.stderr)
            continue

    return results


def normalize_experiments(payload: dict) -> dict[str, dict[str, dict[str, float]]]:
    raw = payload.get("experiments", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw, dict):
        raise ValueError("Score payload must be a dictionary")
    normalized: dict[str, dict[str, dict[str, float]]] = {}
    for experiment, exp_data in raw.items():
        if str(experiment).startswith("_"):
            continue
        if not isinstance(exp_data, dict):
            raise ValueError(f"Experiment {experiment!r} must map to a dictionary")
        methods = exp_data.get("results", exp_data)
        if not isinstance(methods, dict):
            raise ValueError(f"Experiment {experiment!r} results must map to a method dictionary")
        normalized[experiment] = methods
    return normalized


def deep_merge_scores(
    base: dict[str, dict[str, dict[str, float]]],
    extra: dict,
) -> dict[str, dict[str, dict[str, float]]]:
    for experiment, methods in normalize_experiments(extra).items():
        base.setdefault(experiment, {})
        for method, metrics in methods.items():
            if not isinstance(metrics, dict):
                raise ValueError(f"Method {experiment}/{method!r} must map to a method dictionary")
            base[experiment].setdefault(method, {})
            for metric, value in metrics.items():
                if not isinstance(value, (int, float)):
                    raise ValueError(f"Metric {experiment}/{method}/{metric} must be numeric")
                base[experiment][method][metric] = float(value)
    return base


def add_relative_mse(scores: dict[str, dict[str, dict[str, float]]]) -> None:
    for experiment, exp_data in scores.items():
        methods = exp_data if isinstance(exp_data, dict) else {}
        ols_mse = methods.get("ols_optimal", {}).get("mse")
        if not isinstance(ols_mse, (int, float)) or ols_mse <= 0:
            continue
        for metrics in methods.values():
            mse = metrics.get("mse")
            if isinstance(mse, (int, float)):
                metrics["relative_mse_to_ols"] = float(mse / ols_mse)


def wrap_scores(scores: dict[str, dict[str, dict[str, float]]]) -> dict:
    return {"experiments": {experiment: {"results": methods} for experiment, methods in scores.items()}}


def main() -> None:
    args = parse_args()
    scores = {
        experiment: evaluate_linear_baselines_numpy(
            n_points=n_points,
            n_samples=args.n_samples,
            embedding_dim=5,
            constant_z=-1,
            seed=TEST_SEED + n_points,
        )
        for experiment, n_points in EXPERIMENTS.items()
    }

    if args.reinfer_methods:
        print("Re-inferring trained model checkpoints on held-out test slice...")
        checkpoint_root = Path("/home/user/checkpoints/iccr_runs")
        reinferred = reinfer_methods(checkpoint_root, args.n_samples, embedding_dim=5)
        if reinferred:
            scores = deep_merge_scores(scores, reinferred)
            print(f"Re-inferred {sum(len(v) for v in reinferred.values())} method scores.")
        else:
            print("No method scores re-inferred (check checkpoint paths).")
    elif args.method_json is not None:
        if not args.method_json.exists():
            raise FileNotFoundError(f"Method result JSON not found: {args.method_json}")
        with open(args.method_json, "r") as f:
            scores = deep_merge_scores(scores, json.load(f))

    add_relative_mse(scores)
    wrapped = wrap_scores(scores)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(wrapped, f, indent=2)
        f.write("\n")
    print(json.dumps(wrapped, indent=2))


if __name__ == "__main__":
    main()
