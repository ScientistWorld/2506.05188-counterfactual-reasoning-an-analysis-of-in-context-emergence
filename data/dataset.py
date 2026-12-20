#!/usr/bin/env python3
"""Public, method-agnostic generator for the in-context counterfactual task.

Draws prompts from the same structural causal model the evaluators use
(paper Section 3 / Appendix C / Table 1), so methods can generate training
data and run quick checks. Pure torch (no numpy <-> torch bridge).

Per prompt and per dimension e = 1..E (E = 5 in every scored experiment):

    theta ~ U(-6, 6)
    beta  = theta + N(0, 1)
    x_i   = theta + N(0, 1),  u_i = theta + N(0, 1),   i = 1..n
    y_i   = f(x_i, beta, u_i)
    x_cf  ~ U(-6, 6),  z ~ U{0, ..., n-1}
    y_cf  = f(x_cf, beta, u_z)            # same noise as the indexed example

with f one of
    addlin : beta * x + u
    tanh   : tanh(tau * (beta * x + u)),          tau = 1/13
    sigmoid: sigmoid(tau * (beta * x + u)),       tau = 1/13
    mullin : 3410.4**-0.5 * beta * x * u

The prompt the evaluators feed a model is (x_1, y_1, ..., x_n, y_n, z, x_cf);
the quantity to predict is y_cf. See briefing/evaluation.md.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

TAU = 1.0 / 13.0
MUL_SCALE = 3410.4 ** -0.5
TRANSFORMATIONS = ("addlin", "tanh", "sigmoid", "mullin")


def transform(kind: str, x: torch.Tensor, beta: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    if kind == "addlin":
        return beta * x + u
    if kind == "tanh":
        return torch.tanh(TAU * (beta * x + u))
    if kind == "sigmoid":
        return torch.sigmoid(TAU * (beta * x + u))
    if kind in ("mullin", "mul"):
        return MUL_SCALE * beta * x * u
    raise ValueError(f"unknown transformation {kind!r}; expected one of {TRANSFORMATIONS}")


class CounterfactualDataGenerator:
    """Sample batches of counterfactual prompts.

    ``sample(n_points)`` returns a dict of tensors:
        x, y   : (B, n, E) in-context examples
        z      : (B,) long, index of the factual example the query refers to
        x_cf   : (B, E) counterfactual intervention value
        y_cf   : (B, E) counterfactual target
    """

    def __init__(self, embedding_dim: int = 5, batch_size: int = 64, seed: Optional[int] = None,
                 transformation: str = "addlin", theta_dist: str = "uniform",
                 dtype: torch.dtype = torch.float32, device: str = "cpu"):
        if transformation not in TRANSFORMATIONS + ("mul",):
            raise ValueError(f"unknown transformation {transformation!r}")
        if theta_dist not in ("uniform", "normal"):
            raise ValueError(f"unknown theta_dist {theta_dist!r}")
        self.E = embedding_dim
        self.batch_size = batch_size
        self.transformation = transformation
        self.theta_dist = theta_dist
        self.dtype = dtype
        self.device = device
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(int(seed) if seed is not None else torch.seed())

    def _uniform(self, *shape, lo: float = -6.0, hi: float = 6.0) -> torch.Tensor:
        return torch.rand(*shape, generator=self.gen, dtype=torch.float64) * (hi - lo) + lo

    def _normal(self, *shape) -> torch.Tensor:
        return torch.randn(*shape, generator=self.gen, dtype=torch.float64)

    def sample(self, n_points: int, constant_z: Optional[int] = None) -> Dict[str, torch.Tensor]:
        b, e = self.batch_size, self.E
        if self.theta_dist == "uniform":
            theta = self._uniform(b, e)
        else:  # paper's NORMAL setting (Appendix C.1): same variance as U(-6, 6)
            theta = self._normal(b, e) * 12.0 ** 0.5
        beta = theta + self._normal(b, e)
        x = theta[:, None, :] + self._normal(b, n_points, e)
        u = theta[:, None, :] + self._normal(b, n_points, e)
        y = transform(self.transformation, x, beta[:, None, :], u)
        x_cf = self._uniform(b, e)
        if constant_z is not None and constant_z >= 0:
            z = torch.full((b,), min(int(constant_z), n_points - 1), dtype=torch.long)
        else:
            z = torch.randint(0, n_points, (b,), generator=self.gen)
        idx = torch.arange(b)
        y_cf = transform(self.transformation, x_cf, beta, u[idx, z])
        out = {"x": x, "y": y, "z": z, "x_cf": x_cf, "y_cf": y_cf}
        return {k: (v if k == "z" else v.to(self.dtype)).to(self.device) for k, v in out.items()}

    def sample_sequence(self, n_points: int, constant_z: Optional[int] = None):
        """Flat token layout (x_1, y_1, ..., x_n, y_n, z * 1_E, x_cf, y_cf): (B, 2n + 3, E)."""
        s = self.sample(n_points, constant_z)
        b, n, e = s["x"].shape
        xy = torch.stack([s["x"], s["y"]], dim=2).reshape(b, 2 * n, e)
        z_tok = s["z"].to(s["x"].dtype)[:, None, None].expand(b, 1, e)
        seq = torch.cat([xy, z_tok, s["x_cf"][:, None], s["y_cf"][:, None]], dim=1)
        return seq, s["y_cf"], s["z"]


def ols_counterfactual(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, x_cf: torch.Tensor) -> torch.Tensor:
    """Per-prompt, per-dimension least-squares slope, noise abducted at the indexed example."""
    xc = x - x.mean(dim=1, keepdim=True)
    yc = y - y.mean(dim=1, keepdim=True)
    slope = (xc * yc).sum(dim=1) / (xc ** 2).sum(dim=1).clamp_min(1e-8)
    idx = torch.arange(x.shape[0])
    return y[idx, z] + slope * (x_cf - x[idx, z])


def evaluate_linear_baselines(n_points: int = 35, n_samples: int = 6400, batch_size: int = 64,
                              embedding_dim: int = 5, transformation: str = "addlin",
                              seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Constant (mean) predictor and OLS baselines on freshly drawn prompts."""
    gen = CounterfactualDataGenerator(embedding_dim, batch_size, seed, transformation, dtype=torch.float64)
    targets, ols = [], []
    for _ in range((n_samples + batch_size - 1) // batch_size):
        s = gen.sample(n_points)
        targets.append(s["y_cf"])
        ols.append(ols_counterfactual(s["x"], s["y"], s["z"], s["x_cf"]))
    t = torch.cat(targets)[:n_samples]
    p = torch.cat(ols)[:n_samples]
    const = float(((t - t.mean()) ** 2).mean())
    out = {"variance_baseline": {"mse": const}}
    if transformation == "addlin":
        out["ols_optimal"] = {"mse": float(((p - t) ** 2).mean())}
    return out


if __name__ == "__main__":
    print(evaluate_linear_baselines())
