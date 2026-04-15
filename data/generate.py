"""
Synthetic data generation for in-context counterfactual reasoning.
Follows the setup in Miller et al. (2025) - Section 3 and Appendix C.
"""
import torch
import numpy as np
from typing import Tuple, Optional


class CounterfactualDataGenerator:
    """
    Generates sequences for in-context counterfactual reasoning.
    
    Each sequence is: (x_1, y_1, ..., x_n, y_n, z, x^CF) -> y^CF
    where the sequence is generated from a latent parameter θ.
    
    SCM: X := U_X, Y := β·X + U_Y
    with U_X|θ ~ N(θ, I), U_Y|θ ~ N(θ, I), β|θ ~ N(θ, I)
    """
    
    def __init__(
        self,
        embedding_dim: int = 5,
        theta_range: Tuple[float, float] = (-6.0, 6.0),
        seed: Optional[int] = None,
        theta_sampling: str = 'uniform',  # 'uniform' or 'normal'
    ):
        self.E = embedding_dim
        self.theta_low = theta_range[0]
        self.theta_high = theta_range[1]
        self.theta_sampling = theta_sampling
        
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        else:
            self.rng = np.random.default_rng()
    
    def sample_theta(self, batch_size: int) -> np.ndarray:
        """Sample latent parameters θ."""
        if self.theta_sampling == 'uniform':
            return self.rng.uniform(
                self.theta_low, self.theta_high, size=(batch_size, self.E)
            )
        elif self.theta_sampling == 'normal':
            # N(0, sqrt(12)*I) for same variance as uniform
            return self.rng.normal(0, np.sqrt(12), size=(batch_size, self.E))
        else:
            raise ValueError(f"Unknown theta_sampling: {self.theta_sampling}")
    
    def sample_sequence(self, batch_size: int, n_min: int = 2, n_max: int = 50,
                       return_z_distribution: bool = False):
        """
        Generate a batch of counterfactual sequences.
        
        Returns dict with keys:
          - x: in-context inputs (B, n, E)
          - y: in-context outputs (B, n, E)
          - z: index tokens (B,)
          - x_cf: counterfactual inputs (B, E)
          - y_cf: counterfactual targets (B, E)
          - theta: latent parameters (B, E)
          - beta: regression coefficients (B, E)
          - u_x: input noise (B, n, E)
          - u_y: output noise (B, n+1, E) — includes one for CF
        """
        # Sample n_i (number of in-context examples) for each sequence
        n_i = self.rng.integers(n_min, n_max + 1, size=batch_size)
        max_n = n_max
        
        # Sample theta for each sequence
        theta = self.sample_theta(batch_size)  # (B, E)
        
        # Sample beta|theta ~ N(theta, I)
        beta = theta + self.rng.standard_normal(size=(batch_size, self.E))  # (B, E)
        
        # Pre-allocate arrays
        max_total = max_n + 1  # max in-context + 1 for CF
        u_x = np.zeros((batch_size, max_total, self.E))
        u_y = np.zeros((batch_size, max_total, self.E))
        x_all = np.zeros((batch_size, max_total, self.E))
        y_all = np.zeros((batch_size, max_total, self.E))
        
        # Track actual n for each batch element
        actual_n = np.zeros(batch_size, dtype=int)
        
        for b in range(batch_size):
            n = n_i[b]
            actual_n[b] = n
            
            # Sample U_X|theta ~ N(theta, I) for n+1 (n in-context + 1 CF)
            u_x[b, :n+1] = self.rng.normal(
                theta[b], 1.0, size=(n+1, self.E)
            )
            # Sample U_Y|theta ~ N(theta, I)
            u_y[b, :n+1] = self.rng.normal(
                theta[b], 1.0, size=(n+1, self.E)
            )
            
            # X = U_X (SCM: X := U_X)
            x_all[b, :n+1] = u_x[b, :n+1]
            # Y = β·X + U_Y (element-wise)
            y_all[b, :n+1] = beta[b] * u_x[b, :n+1] + u_y[b, :n+1]
        
        # Sample z (index of factual observation to use)
        z = np.array([
            self.rng.integers(0, n_i[b]) for b in range(batch_size)
        ])
        
        # Sample x^CF ~ U([-6, 6]^E)
        x_cf = self.rng.uniform(
            self.theta_low, self.theta_high, size=(batch_size, self.E)
        )
        
        # Compute counterfactual targets
        # y^CF = β * x^CF + U_Y[z] (noise from the factual observation)
        # Because: y_z = β * x_z + u_y_z
        # So: u_y_z = y_z - β * x_z
        # And: y^CF = β * x^CF + u_y_z = β * (x^CF - x_z) + y_z
        y_cf = np.zeros((batch_size, self.E))
        for b in range(batch_size):
            zi = z[b]
            y_cf[b] = beta[b] * (x_cf[b] - x_all[b, zi]) + y_all[b, zi]
        
        return {
            'x': x_all,  # (B, max_n+1, E)
            'y': y_all,  # (B, max_n+1, E)
            'z': z,      # (B,)
            'x_cf': x_cf,  # (B, E)
            'y_cf': y_cf,  # (B, E)
            'theta': theta,  # (B, E)
            'beta': beta,  # (B, E)
            'u_x': u_x,  # (B, max_n+1, E)
            'u_y': u_y,  # (B, max_n+1, E)
            'actual_n': actual_n,  # (B,)
            'n_i': n_i,  # (B,)
        }
    
    def to_tensors(self, batch):
        """Convert numpy batch to torch tensors on specified device."""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return {
            k: torch.tensor(v, dtype=torch.float32, device=device)
            if isinstance(v, np.ndarray) else v
            for k, v in batch.items()
        }
    
    def build_sequence_tokens(self, batch, include_target: bool = True):
        """
        Build token sequences for model input.
        Format: [x_1][y_1][x_2][y_2]...[x_n][y_n][z][x^CF][y^CF]
        
        Each vector (x, y, z, x^CF) is E-dimensional, treated as E tokens.
        The index token z is represented as: z * 1_E (one-hot-ish repeated).
        """
        B = batch['x'].shape[0]
        max_n = batch['x'].shape[1]
        
        all_tokens = []  # list of (B, E) tensors for each position
        
        for i in range(max_n):
            all_tokens.append(batch['x'][:, i])  # (B, E)
            all_tokens.append(batch['y'][:, i])  # (B, E)
        
        # Index token z: z * 1_E (broadcasted)
        # This means z is repeated as a scalar multiple of a unit vector
        z_tokens = np.zeros((B, self.E))
        for b in range(B):
            z_val = batch['z'][b]
            z_tokens[b] = z_val  # just use the integer as scalar
        
        # Actually, looking at the paper more carefully:
        # "Including the indicator token Z_b = z_b · 1_E"
        # This means z is a scalar that's multiplied by a vector of ones
        # For numerical stability, we scale it appropriately
        z_tokens = batch['z'][:, None] * np.ones((1, self.E))  # (B, E)
        all_tokens.append(z_tokens)
        
        # x^CF
        all_tokens.append(batch['x_cf'])  # (B, E)
        
        if include_target:
            all_tokens.append(batch['y_cf'])  # (B, E)
        
        return all_tokens  # list of (B, E) tensors


def create_dataloader(generator: CounterfactualDataGenerator, 
                      batch_size: int = 64,
                      num_batches: int = 50000,
                      device: str = 'cuda'):
    """Create a simple iterable dataloader."""
    for step in range(num_batches):
        batch = generator.sample_sequence(batch_size)
        yield batch


if __name__ == '__main__':
    # Test the data generator
    gen = CounterfactualDataGenerator(embedding_dim=5, seed=42)
    batch = gen.sample_sequence(batch_size=4, n_min=2, n_max=10)
    
    print("Batch keys:", list(batch.keys()))
    print("x shape:", batch['x'].shape)
    print("y shape:", batch['y'].shape)
    print("z:", batch['z'])
    print("x_cf shape:", batch['x_cf'].shape)
    print("y_cf shape:", batch['y_cf'].shape)
    print("theta shape:", batch['theta'].shape)
    
    # Verify counterfactual computation
    b = 0
    z = batch['z'][b]
    x_z = batch['x'][b, z]
    y_z = batch['y'][b, z]
    beta = batch['beta'][b]
    x_cf = batch['x_cf'][b]
    y_cf_computed = beta * (x_cf - x_z) + y_z
    print("\nVerification:")
    print(f"  z={z}, x_z={x_z}, y_z={y_z}")
    print(f"  beta={beta}")
    print(f"  x_cf={x_cf}")
    print(f"  y_cf (stored)={batch['y_cf'][b]}")
    print(f"  y_cf (computed)={y_cf_computed}")
    print(f"  Match: {np.allclose(batch['y_cf'][b], y_cf_computed)}")
