"""
In-Context Counterfactual Reasoning — Data Generation

Generates synthetic counterfactual regression data:
- SCM: X := U_X, Y := β·X + U_Y
- Latent θ ~ U([-6,6]^E), β|θ ~ N(θ, I_E), U_X,U_Y|θ ~ N(θ, I_E)
- Sequence: (x₁,y₁), ..., (xₙ,yₙ), z, x^CF, y^CF
- y^CF = β·x^CF + u_y  (reuse noise from factual observation)

Reference: Miller et al. 2025, "Counterfactual reasoning: an analysis of in-context emergence"
"""

import torch
import numpy as np
from typing import Optional, Tuple


class CounterfactualDataGenerator:
    """
    Generates sequences for in-context counterfactual reasoning.

    Each sequence contains:
    - n in-context examples (x_i, y_i) from SCM Y = β·X + U_Y
    - An index token z indicating which example to use for noise abduction
    - A counterfactual input x^CF
    - Target: y^CF = β·x^CF + u_z (where u_z is the noise from (x_z, y_z))
    """

    def __init__(
        self,
        embedding_dim: int = 5,
        batch_size: int = 64,
        seed: Optional[int] = None,
        theta_dist: str = "uniform",  # "uniform" or "normal"
        transformation: str = "addlin",  # "addlin", "mul", "tanh", "sigmoid"
    ):
        self.E = embedding_dim  # embedding dimension
        self.batch_size = batch_size
        self.seed = seed
        self.theta_dist = theta_dist
        self.transformation = transformation
        self.rng = np.random.default_rng(seed)

        # Scaling factor for tanh/sigmoid to maintain reasonable variance
        self.tau = 1.0 / 13.0

    def _sample_theta(self, n: int) -> torch.Tensor:
        """Sample latent parameter θ. Shape: (n, E)"""
        if self.theta_dist == "uniform":
            theta = self.rng.uniform(-6, 6, size=(n, self.E)).astype(np.float32)
        elif self.theta_dist == "normal":
            # N(0, sqrt(12)*I) to have same variance as uniform
            theta = self.rng.normal(0, np.sqrt(12), size=(n, self.E)).astype(np.float32)
        else:
            raise ValueError(f"Unknown theta_dist: {self.theta_dist}")
        return torch.from_numpy(theta)

    def _sample_weights(self, theta: torch.Tensor) -> torch.Tensor:
        """Sample regression coefficients β ~ N(θ, I). Shape: (n, E)"""
        noise = torch.randn_like(theta)
        beta = theta + noise
        return beta

    def _sample_noise(self, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample one exogenous draw per variable. Kept for auxiliary use only."""
        u_x = torch.randn_like(theta) + theta
        u_y = torch.randn_like(theta) + theta
        return u_x, u_y

    def _transform(self, beta: torch.Tensor, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Apply transformation Y = f(X) + U or other forms."""
        if self.transformation == "addlin":
            # Y = β * X + U
            return beta * x + u
        elif self.transformation == "mul":
            # Multiplicative noise, normalized
            raw = beta * x * u
            var_target = 1.0  # target variance for normalization
            # The paper divides by sqrt(Var(β*X^CF*U_Y)) to normalize
            # For simplicity, we use a scaling factor
            raw_var = raw.var(dim=1, keepdim=True) + 1e-8
            scale = torch.sqrt(var_target / raw_var)
            return raw * scale
        elif self.transformation == "tanh":
            # Y = tanh(τ(β*X + U))
            inner = beta * x + u
            return torch.tanh(self.tau * inner)
        elif self.transformation == "sigmoid":
            # Y = 1/(1+exp(-τ(β*X+U)))
            inner = beta * x + u
            return torch.sigmoid(self.tau * inner)
        else:
            raise ValueError(f"Unknown transformation: {self.transformation}")

    def sample_sequence(
        self,
        n_points: int,
        block_setup: bool = True,
        constant_z: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        """
        Sample a batch of sequences.

        Args:
            n_points: Number of in-context examples (n_i in paper)
            block_setup: If True, data is organized as [x₁,y₁,...,xₙ,yₙ,z,x^CF,y^CF]
                        If False, interleaved format
            constant_z: If set, use this fixed index instead of random

        Returns:
            data: Tensor of shape (batch_size, seq_len, embedding_dim) containing the full sequence
            z_indices: Tensor of shape (batch_size,) with the index z for each sequence
            target: Tensor of shape (batch_size, embedding_dim) with y^CF targets
        """
        B = self.batch_size
        E = self.E

        # Sample θ for this batch
        theta = self._sample_theta(B)  # (B, E)

        # Sample regression coefficients β ~ N(θ, I)
        beta = self._sample_weights(theta)  # (B, E)

        # Sample one exogenous noise draw per factual observation, matching the
        # original repo's block-setup counterfactual data generation.
        x_vals = torch.randn(B, n_points, E) + theta.unsqueeze(1)  # (B, n_points, E)
        u_y = torch.randn(B, n_points, E) + theta.unsqueeze(1)     # (B, n_points, E)
        y_vals = self._transform(beta.unsqueeze(1), x_vals, u_y)   # (B, n_points, E)

        # Sample counterfactual input X^CF ~ U([-6,6]^E)
        x_cf = self.rng.uniform(-6, 6, size=(B, E)).astype(np.float32)
        x_cf = torch.from_numpy(x_cf)

        # Choose z: which factual observation to base counterfactual on
        if constant_z is not None:
            # Clamp z to valid range [0, n_points-1] (handles case where n_points < z)
            z_val = min(constant_z - 1, n_points - 1)
            z_indices = torch.full((B,), max(0, z_val), dtype=torch.long)  # 0-indexed
        else:
            z_indices = torch.randint(0, n_points, (B,))

        # For each sample, get the noise from the z-th observation
        # y_z = β * x_z + u_z  =>  u_z = y_z - β * x_z
        batch_idx = torch.arange(B)
        x_z = x_vals[batch_idx, z_indices]  # (B, E)
        y_z = y_vals[batch_idx, z_indices]  # (B, E)
        u_z = y_z - beta * x_z  # abduced noise from the selected factual example

        # Counterfactual output: y^CF = β * x^CF + u_z
        y_cf = self._transform(beta, x_cf, u_z)  # (B, E)

        # Build sequence
        if block_setup:
            # Format: [x₁,y₁,...,xₙ,yₙ,z,x^CF,y^CF]
            # z is represented as a special token = z_index * ones(E)
            seq_parts = []
            for i in range(n_points):
                seq_parts.append(x_vals[:, i])   # (B, E)
                seq_parts.append(y_vals[:, i])   # (B, E)
            # z token: z_index * ones(E)
            z_token = (z_indices.float().unsqueeze(1) + 1) * torch.ones(B, E)  # (B, E) — z is 1-indexed
            seq_parts.append(z_token)
            seq_parts.append(x_cf)
            # y_cf is appended as the final target (model predicts at this position)
            seq_parts.append(y_cf)
        else:
            raise NotImplementedError("Non-block setup not implemented yet")

        # Stack into sequence: (B, seq_len, E)
        data = torch.stack(seq_parts, dim=1)  # (B, 2*n_points + 2, E)

        return data, y_cf, z_indices

    def get_sequence_layout(self, n_points: int, block_setup: bool = True) -> dict:
        """
        Return the positions of different components in the sequence.
        Positions are 0-indexed within the sequence dimension.
        """
        if block_setup:
            positions = {}
            for i in range(n_points):
                positions[f"x_{i}"] = 2 * i
                positions[f"y_{i}"] = 2 * i + 1
            positions["z_token"] = 2 * n_points
            positions["x_cf"] = 2 * n_points + 1
            positions["y_cf_target"] = 2 * n_points + 2  # after x_cf in sequence
            return positions
        else:
            raise NotImplementedError()


def effective_support_size(n_values: int, dist: str = "uniform", seed: Optional[int] = None) -> float:
    """
    Compute effective support size = exp(H(theta)) where H is Shannon entropy.
    Higher ESS = more diverse pre-training data.
    """
    rng = np.random.default_rng(seed)
    if dist == "uniform":
        # For uniform over discrete set of size n_values: ESS = n_values
        return float(n_values)
    elif dist == "normal":
        # For normal, we approximate by sampling
        samples = rng.normal(0, np.sqrt(12), size=(10000,))
        # Bin into histogram
        hist, _ = np.histogram(samples, bins=50, density=True)
        hist = hist[hist > 0]  # remove zero bins
        h = -np.sum(hist * np.log(hist + 1e-10))
        return float(np.exp(h))
    return float(n_values)
