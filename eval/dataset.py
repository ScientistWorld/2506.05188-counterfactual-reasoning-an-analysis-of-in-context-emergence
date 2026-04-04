#!/usr/bin/env python3
"""
Evaluation module for In-Context Counterfactual Reasoning.

This module is independent from method/ and contains only the evaluation
logic. It can evaluate any model that follows the expected format.

Reference: Miller et al. 2025, "Counterfactual reasoning: an analysis of in-context emergence"
"""

import os
import json
import random
from typing import Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn


class CounterfactualDataGenerator:
    """
    Generates sequences for in-context counterfactual reasoning evaluation.
    Must be identical to method/dataset.py for consistency.
    """

    def __init__(
        self,
        embedding_dim: int = 5,
        batch_size: int = 64,
        seed: Optional[int] = None,
        theta_dist: str = "uniform",
        transformation: str = "addlin",
    ):
        self.E = embedding_dim
        self.batch_size = batch_size
        self.seed = seed
        self.theta_dist = theta_dist
        self.transformation = transformation
        self.rng = np.random.default_rng(seed)
        self.constant_z = None
        self.tau = 1.0 / 13.0

    def _sample_theta(self, n: int) -> torch.Tensor:
        if self.theta_dist == "uniform":
            theta = self.rng.uniform(-6, 6, size=(n, self.E)).astype(np.float32)
        elif self.theta_dist == "normal":
            theta = self.rng.normal(0, np.sqrt(12), size=(n, self.E)).astype(np.float32)
        else:
            raise ValueError(f"Unknown theta_dist: {self.theta_dist}")
        return torch.from_numpy(theta)

    def _sample_weights(self, theta: torch.Tensor) -> torch.Tensor:
        return theta + torch.randn_like(theta)

    def _sample_noise(self, theta: torch.Tensor):
        return torch.randn_like(theta) + theta, torch.randn_like(theta) + theta

    def _transform(self, beta: torch.Tensor, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        if self.transformation == "addlin":
            return beta * x + u
        elif self.transformation == "mul":
            raw = beta * x * u
            raw_var = raw.var(dim=1, keepdim=True) + 1e-8
            return raw * torch.sqrt(1.0 / raw_var)
        elif self.transformation == "tanh":
            return torch.tanh(self.tau * (beta * x + u))
        elif self.transformation == "sigmoid":
            return torch.sigmoid(self.tau * (beta * x + u))
        return beta * x + u

    def sample_sequence(self, n_points: int, block_setup: bool = True, constant_z: Optional[int] = None):
        B = self.batch_size
        E = self.E

        theta = self._sample_theta(B)
        beta = self._sample_weights(theta)
        u_x, u_y = self._sample_noise(theta)

        x_vals = torch.randn(B, n_points, E) + theta.unsqueeze(1)
        y_vals = self._transform(beta.unsqueeze(1), x_vals, u_y.unsqueeze(1))

        x_cf = self.rng.uniform(-6, 6, size=(B, E)).astype(np.float32)
        x_cf = torch.from_numpy(x_cf)

        z_for_sample = constant_z if constant_z is not None else self.constant_z
        if z_for_sample is not None and z_for_sample > 0:
            z_indices = torch.full((B,), z_for_sample - 1, dtype=torch.long)
        else:
            z_indices = torch.randint(0, n_points, (B,))

        batch_idx = torch.arange(B)
        x_z = x_vals[batch_idx, z_indices]
        y_z = y_vals[batch_idx, z_indices]
        u_z = y_z - beta * x_z
        y_cf = self._transform(beta, x_cf, u_z)

        seq_parts = []
        for i in range(n_points):
            seq_parts.append(x_vals[:, i])
            seq_parts.append(y_vals[:, i])
        z_token = (z_indices.float().unsqueeze(1) + 1) * torch.ones(B, E)
        seq_parts.append(z_token)
        seq_parts.append(x_cf)

        data = torch.stack(seq_parts, dim=1)
        return data, y_cf, z_indices


def compute_theoretical_variance(theta_dist: str = "uniform") -> float:
    """Compute Var(Y^CF) for the standard linear setup."""
    if theta_dist == "uniform":
        # θ ~ U([-6,6]^E): Var(θ) = 12
        # X^CF ~ U([-6,6]^E): Var(X^CF) = 12
        # Y^CF = β*X^CF + U_Y, with β ~ N(θ, I), U_Y ~ N(θ, I)
        # E[β] = E[θ] = 0, Var(β) = Var(θ) + 1 = 13
        # Var(Y^CF) = E[β²] * Var(X^CF) + Var(U_Y) = 13 * 12 + 13 = 169
        return 169.0
    return 169.0


def evaluate_model(
    model: nn.Module,
    data_gen: CounterfactualDataGenerator,
    n_points: int,
    n_samples: int,
    batch_size: int,
    device: str,
) -> Dict[str, float]:
    """
    Evaluate a model at a specific number of in-context examples.
    Returns MSE, MSE std, and log MSE.
    """
    model.eval()
    losses = []
    n_batches = (n_samples + batch_size - 1) // batch_size

    with torch.no_grad():
        for _ in range(n_batches):
            seq, target, z_indices = data_gen.sample_sequence(
                n_points=n_points,
                block_setup=True,
            )
            seq = seq.to(device)
            target = target.to(device)

            pred, loss = model(seq)
            losses.append(loss.item())

    mse = float(np.mean(losses))
    mse_std = float(np.std(losses))
    log_mse = float(np.log(mse + 1e-10))
    theoretical_var = compute_theoretical_variance(data_gen.theta_dist)
    ratio = mse / theoretical_var

    return {
        "mse": mse,
        "mse_std": mse_std,
        "log_mse": log_mse,
        "ratio_to_variance": ratio,
        "theoretical_variance": theoretical_var,
    }


def run_full_evaluation(
    model: nn.Module,
    config: Dict[str, Any],
    n_samples: int = 6400,
    batch_size: int = 64,
    device: str = "cuda",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run full evaluation across multiple n_points values.
    Returns results in the format needed for scores.json.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    data_gen = CounterfactualDataGenerator(
        embedding_dim=config.get("n_dims", 5),
        batch_size=batch_size,
        seed=seed,
        theta_dist=config.get("theta_dist", "uniform"),
        transformation=config.get("transformation", "addlin"),
    )
    cz = config.get("constant_z", 14)
    data_gen.constant_z = cz if cz > 0 else None

    n_points_list = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    results = {}

    for n_points in n_points_list:
        r = evaluate_model(model, data_gen, n_points, n_samples, batch_size, device)
        results[f"n_points_{n_points}"] = r
        print(f"  n={n_points:2d}: MSE={r['mse']:.6f} ± {r['mse_std']:.6f}, "
              f"log_MSE={r['log_mse']:.4f}, ratio={r['ratio_to_variance']:.4f}")

    return results


def build_scores_json(
    eval_results: Dict[str, Any],
    model_name: str,
    model_type: str = "proposed",
    primary_n_points: int = 35,
) -> Dict[str, Any]:
    """
    Convert evaluation results to the scores.json format matching reference.json.
    """
    # Find results at primary n_points
    primary_key = f"n_points_{primary_n_points}"
    r = eval_results.get(primary_key, eval_results.get("n_points_50", {}))

    return {
        "counterfactual_regression_main": {
            model_name: {
                "type": model_type,
                "mse_35_examples": eval_results.get("n_points_35", {}).get("mse", r.get("mse")),
                "log_mse_35_examples": eval_results.get("n_points_35", {}).get("log_mse", r.get("log_mse")),
                "mse_50_examples": eval_results.get("n_points_50", {}).get("mse", r.get("mse")),
                "log_mse_50_examples": eval_results.get("n_points_50", {}).get("log_mse", r.get("log_mse")),
            }
        },
        "model_variance_ratio": r.get("ratio_to_variance", None),
        "theoretical_variance": r.get("theoretical_variance", 169.0),
    }
