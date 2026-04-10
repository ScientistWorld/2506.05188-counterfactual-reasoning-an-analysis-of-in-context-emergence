#!/usr/bin/env python3
"""Method-agnostic synthetic benchmark generator for ICCR."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class CounterfactualDataGenerator:
    """Generate block-form counterfactual regression sequences."""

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

    def _transform(self, beta: torch.Tensor, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        if self.transformation == "addlin":
            return beta * x + u
        if self.transformation == "mul":
            raw = beta * x * u
            raw_var = raw.var(dim=1, keepdim=True) + 1e-8
            return raw * torch.sqrt(1.0 / raw_var)
        if self.transformation == "tanh":
            return torch.tanh(self.tau * (beta * x + u))
        if self.transformation == "sigmoid":
            return torch.sigmoid(self.tau * (beta * x + u))
        raise ValueError(f"Unknown transformation: {self.transformation}")

    def sample_sequence(
        self,
        n_points: int,
        block_setup: bool = True,
        constant_z: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not block_setup:
            raise NotImplementedError("Only block setup is implemented in this workspace.")

        batch_size = self.batch_size
        emb_dim = self.E

        theta = self._sample_theta(batch_size)
        beta = self._sample_weights(theta)

        x_vals = torch.randn(batch_size, n_points, emb_dim) + theta.unsqueeze(1)
        u_y = torch.randn(batch_size, n_points, emb_dim) + theta.unsqueeze(1)
        y_vals = self._transform(beta.unsqueeze(1), x_vals, u_y)

        x_cf = self.rng.uniform(-6, 6, size=(batch_size, emb_dim)).astype(np.float32)
        x_cf = torch.from_numpy(x_cf)

        z_for_sample = constant_z if constant_z is not None else self.constant_z
        if z_for_sample is not None and z_for_sample > 0:
            z_val = min(z_for_sample - 1, n_points - 1)
            z_indices = torch.full((batch_size,), max(0, z_val), dtype=torch.long)
        else:
            z_indices = torch.randint(0, n_points, (batch_size,))

        batch_idx = torch.arange(batch_size)
        x_z = x_vals[batch_idx, z_indices]
        y_z = y_vals[batch_idx, z_indices]
        u_z = y_z - beta * x_z
        y_cf = self._transform(beta, x_cf, u_z)

        seq_parts = []
        for i in range(n_points):
            seq_parts.append(x_vals[:, i])
            seq_parts.append(y_vals[:, i])
        z_token = (z_indices.float().unsqueeze(1) + 1) * torch.ones(batch_size, emb_dim)
        seq_parts.append(z_token)
        seq_parts.append(x_cf)
        seq_parts.append(y_cf)
        data = torch.stack(seq_parts, dim=1)
        return data, y_cf, z_indices


def compute_theoretical_variance(theta_dist: str = "uniform") -> float:
    if theta_dist == "uniform":
        return 169.0
    return 169.0


def evaluate_linear_baselines(
    n_points: int = 35,
    n_samples: int = 6400,
    batch_size: int = 64,
    embedding_dim: int = 5,
    theta_dist: str = "uniform",
    transformation: str = "addlin",
    constant_z: int = -1,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compute method-agnostic baselines from generated counterfactual tasks.

    The variance baseline predicts the unconditional mean, zero. The OLS
    baseline estimates beta from each in-context sequence, abducts the indexed
    factual residual, and uses that residual for the counterfactual prediction.
    """
    if transformation != "addlin":
        raise ValueError("OLS baseline is only defined for the additive linear SCM.")

    gen = CounterfactualDataGenerator(
        embedding_dim=embedding_dim,
        batch_size=batch_size,
        seed=seed,
        theta_dist=theta_dist,
        transformation=transformation,
    )
    z_arg = constant_z if constant_z > 0 else None
    zero_losses = []
    ols_losses = []
    n_batches = (n_samples + batch_size - 1) // batch_size

    for _ in range(n_batches):
        seq, target, z_indices = gen.sample_sequence(
            n_points=n_points,
            block_setup=True,
            constant_z=z_arg,
        )
        x_vals = seq[:, : 2 * n_points : 2, :]
        y_vals = seq[:, 1 : 2 * n_points : 2, :]
        x_cf = seq[:, -2, :]

        zero_losses.append(torch.mean(target.square()).item())

        x_centered = x_vals - x_vals.mean(dim=1, keepdim=True)
        y_centered = y_vals - y_vals.mean(dim=1, keepdim=True)
        numerator = torch.sum(x_centered * y_centered, dim=1)
        denominator = torch.sum(x_centered.square(), dim=1).clamp_min(1e-8)
        beta_hat = numerator / denominator

        batch_idx = torch.arange(x_vals.shape[0])
        x_z = x_vals[batch_idx, z_indices]
        y_z = y_vals[batch_idx, z_indices]
        u_hat = y_z - beta_hat * x_z
        ols_pred = beta_hat * x_cf + u_hat
        ols_losses.append(torch.mean((ols_pred - target).square()).item())

    zero_mse = float(np.mean(zero_losses))
    ols_mse = float(np.mean(ols_losses))
    return {
        "variance_baseline": {
            "mse": zero_mse,
            "log_mse": float(np.log(zero_mse + 1e-10)),
        },
        "ols_optimal": {
            "mse": ols_mse,
            "log_mse": float(np.log(ols_mse + 1e-10)),
        },
    }


def effective_support_size(n_values: int, dist: str = "uniform", seed: Optional[int] = None) -> float:
    rng = np.random.default_rng(seed)
    if dist == "uniform":
        return float(n_values)
    if dist == "normal":
        samples = rng.normal(0, np.sqrt(12), size=(10000,))
        hist, _ = np.histogram(samples, bins=50, density=True)
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log(hist + 1e-10))
        return float(np.exp(entropy))
    return float(n_values)


def evaluate_model(
    model: nn.Module,
    data_gen: CounterfactualDataGenerator,
    n_points: int,
    n_samples: int,
    batch_size: int,
    device: str,
) -> Dict[str, float]:
    model.eval()
    losses = []
    n_batches = (n_samples + batch_size - 1) // batch_size

    with torch.no_grad():
        for _ in range(n_batches):
            seq, target, _ = data_gen.sample_sequence(n_points=n_points, block_setup=True)
            seq = seq.to(device)
            target = target.to(device)
            _, loss = model(seq)
            losses.append(loss.item())

    mse = float(np.mean(losses))
    mse_std = float(np.std(losses))
    log_mse = float(np.log(mse + 1e-10))
    theoretical_var = compute_theoretical_variance(data_gen.theta_dist)
    return {
        "mse": mse,
        "mse_std": mse_std,
        "log_mse": log_mse,
        "ratio_to_variance": mse / theoretical_var,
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
    import random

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
    constant_z = config.get("constant_z", -1)
    data_gen.constant_z = constant_z if constant_z > 0 else None

    results = {}
    for n_points in [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]:
        result = evaluate_model(model, data_gen, n_points, n_samples, batch_size, device)
        results[f"n_points_{n_points}"] = result
        print(
            f"  n={n_points:2d}: MSE={result['mse']:.6f} ± {result['mse_std']:.6f}, "
            f"log_MSE={result['log_mse']:.4f}, ratio={result['ratio_to_variance']:.4f}"
        )
    return results
