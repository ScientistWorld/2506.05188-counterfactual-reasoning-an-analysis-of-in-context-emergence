"""
In-Context Counterfactual Reasoning — Model Architecture

Implements GPT-2 Transformer for counterfactual regression:
- Input: sequence of (x_i, y_i) pairs + index token z + counterfactual query x^CF
- Output: predicted y^CF

Supports:
- Standard GPT-2 (full)
- Attention-only GPT-2 (no MLP)
- MLP-only GPT-2 (no attention)
- AO = Attention Only

Pre-norm GPT-2 architecture (GPT-2 uses pre-norm, not post-norm).

Reference: Miller et al. 2025, "Counterfactual reasoning: an analysis of in-context emergence"
Based on Garg et al. 2022 framework.
"""

import torch
import torch.nn as nn
import math


class PositionalEmbedding(nn.Module):
    """Learnable positional embeddings."""

    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    """Linear projection from token values to embedding dimension."""

    def __init__(self, d_input: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_input, d_model)
        nn.init.xavier_uniform_(self.proj.weight, gain=0.5)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        return self.proj(x) * 0.5  # Scaled init


class AttentionOnlyGPT2Block(nn.Module):
    """
    GPT-2 Transformer block with attention only (no MLP).
    Pre-norm structure: x + attn(LN(x))
    From Elhage et al. 2021 / Miller et al. 2025.
    """

    def __init__(self, d_model: int, n_heads: int, resid_dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        assert d_model % n_heads == 0

        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = nn.ModuleDict({
            'c_attn': nn.Linear(d_model, 3 * d_model),  # Q, K, V
            'c_proj': nn.Linear(d_model, d_model),
            'attn_dropout': nn.Dropout(resid_dropout),
            'resid_dropout': nn.Dropout(resid_dropout),
        })

    def forward(self, x, attention_mask=None):
        # Pre-norm: x + attn(LN(x))
        h = self.ln_1(x)
        qkv = self.attn.c_attn(h)
        q, k, v = qkv.split(self.d_model, dim=-1)

        # Reshape for multi-head attention
        B2, seq_len, _ = q.shape
        q = q.view(B2, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B2, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B2, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention with causal mask
        scale = math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) / scale

        # Create causal mask
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float('-inf'))

        # Apply attention mask if provided
        if attention_mask is not None:
            scores = scores + attention_mask

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.attn.attn_dropout(attn_weights)

        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(x.size(0), seq_len, self.d_model)

        # Project and apply residual
        attn_output = self.attn.c_proj(attn_output)
        attn_output = self.attn.resid_dropout(attn_output)

        return x + attn_output  # Residual connection


class StandardGPT2Block(nn.Module):
    """Standard GPT-2 Transformer block with attention + MLP. Pre-norm."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0, resid_dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.ln_1 = nn.LayerNorm(d_model)
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(resid_dropout)
        self.resid_dropout_1 = nn.Dropout(resid_dropout)

        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, int(d_model * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(d_model * mlp_ratio), d_model),
            nn.Dropout(resid_dropout),
        )

    def forward(self, x, attention_mask=None):
        # Pre-norm: x + attn(LN(x))
        h = self.ln_1(x)
        qkv = self.c_attn(h)
        q, k, v = qkv.split(self.d_model, dim=-1)

        B2, seq_len, _ = q.shape
        q = q.view(B2, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B2, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B2, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scale = math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) / scale

        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float('-inf'))
        if attention_mask is not None:
            scores = scores + attention_mask

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        attn_out = torch.matmul(attn_weights, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B2, seq_len, self.d_model)
        attn_out = self.c_proj(attn_out)
        attn_out = self.resid_dropout_1(attn_out)
        x = x + attn_out

        # Pre-norm: x + mlp(LN(x))
        h = self.ln_2(x)
        x = x + self.mlp(h)
        return x


class CounterfactualTransformer(nn.Module):
    """
    GPT-2-style Transformer for counterfactual regression.

    Architecture:
    - Token embedding: projects (x,y) values to d_model dimension
    - Positional embeddings
    - Z token embedding: learns z index representation
    - N layers of transformer blocks (pre-norm)
    - Output: predicts y^CF at the target position

    Matches the paper's architecture (method/iccr/src/models.py):
    - _read_in: nn.Linear(n_dims, n_embd) for input tokens
    - _z_embed: nn.Embedding(n_positions, n_embd) for z token
    - GPT2Model backbone with configured dropout (0.0)
    """

    def __init__(
        self,
        n_dims: int = 5,          # embedding dimension E
        n_positions: int = 50,    # max sequence length (in pairs)
        n_vars: int = 2,          # number of variables (x, y) — always 2
        d_model: int = 128,       # transformer hidden dimension
        n_layer: int = 6,         # number of layers
        n_head: int = 4,           # number of attention heads
        block_setup: bool = True,  # data format: block or interleaved
        variant: str = "standard",  # "standard", "ao" (attention-only), "mlp"
        max_seq_len: int = 512,
        resid_dropout: float = 0.0,  # paper uses 0.0 dropout
    ):
        super().__init__()
        self.n_dims = n_dims
        self.n_positions = n_positions
        self.n_vars = n_vars
        self.d_model = d_model
        self.n_layer = n_layer
        self.n_head = n_head
        self.block_setup = block_setup
        self.variant = variant

        # Input embedding: project from n_dims to d_model
        self.token_embed = TokenEmbedding(n_dims, d_model)

        # Z token embedding: nn.Embedding(n_positions, d_model)
        # Paper's _z_embed: nn.Embedding(n_positions, n_embd)
        self.z_embed = nn.Embedding(n_positions, d_model)
        nn.init.normal_(self.z_embed.weight, mean=0.0, std=0.02)

        # Positional embeddings
        self.pos_embed = PositionalEmbedding(max_seq_len, d_model)

        # Transformer layers
        self.layers = nn.ModuleList()
        for _ in range(n_layer):
            if variant == "standard":
                self.layers.append(StandardGPT2Block(d_model, n_head, resid_dropout=resid_dropout))
            elif variant == "ao":
                self.layers.append(AttentionOnlyGPT2Block(d_model, n_head, resid_dropout=resid_dropout))
            elif variant == "mlp":
                # MLP-only: single linear layer per position (no attention)
                self.layers.append(nn.Sequential(
                    nn.Linear(d_model, d_model * 4),
                    nn.GELU(),
                    nn.Linear(d_model * 4, d_model),
                ))
            else:
                raise ValueError(f"Unknown variant: {variant}")

        # Output head: project from d_model back to n_dims
        self.ln_f = nn.LayerNorm(d_model)
        self.read_out = nn.Linear(d_model, n_dims)

        # Track max sequence length
        self.max_seq_len = max_seq_len

    def _detect_z_indices(self, x: torch.Tensor) -> torch.Tensor:
        """
        Detect z token in sequence and return z indices for each sample in the batch.
        The z token is represented as z_value * ones(E) where z_value = z_index + 1 (1-indexed).
        We detect it by checking if all E elements of a position are equal and > 0.
        Returns: (B,) tensor of 0-indexed z indices, or None if no z token found.
        """
        B, seq_len, E = x.shape
        for pos in range(seq_len):
            pos_vals = x[:, pos, :]  # (B, E)
            # z token: all elements equal and > 0
            is_z = (pos_vals[:, 0] > 0) & torch.all(torch.abs(pos_vals - pos_vals[:, :1]) < 1e-6, dim=1)
            if torch.any(is_z):
                # z_value is the same for all samples (from constant_z or random)
                # Extract z value and subtract 1 to get 0-indexed
                z_vals = pos_vals[:, 0] - 1  # (B,) — 0-indexed z indices
                return z_vals.long()
        return None

    def forward(self, x: torch.Tensor, return_loss: bool = True) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, seq_len, n_dims)
               Sequence format: [x₁,y₁,...,xₙ,yₙ,z,x_cf,y_cf] (block_setup)
               z token is z_value * ones(E) where z_value = z_index + 1 (1-indexed)
               The model predicts y^CF from the x^CF position (-2), matching the
               original repo's autoregressive setup. The target y^CF remains at
               position -1 and must not be directly read by the predictor.

        Returns:
            predictions: Tensor of shape (batch_size, n_dims) — predicted y^CF
            loss: MSE loss (if return_loss=True)
        """
        B, seq_len, _ = x.shape

        # Detect z indices from the z token in the sequence
        z_indices_detected = self._detect_z_indices(x)  # (B,) or None
        if z_indices_detected is None:
            z_indices_detected = torch.zeros(B, dtype=torch.long, device=x.device)

        # Embed all tokens
        h = self.token_embed(x)  # (B, seq_len, d_model)

        # Replace z token position with z embedding
        z_pos = None
        for pos in range(seq_len):
            pos_vals = x[:, pos, :]
            is_z = (pos_vals[:, 0] > 0) & torch.all(torch.abs(pos_vals - pos_vals[:, :1]) < 1e-6, dim=1)
            if torch.any(is_z):
                z_pos = pos
                break
        if z_pos is not None:
            z_emb = self.z_embed(z_indices_detected)  # (B, d_model)
            h[:, z_pos, :] = z_emb

        h = self.pos_embed(h)

        # Transformer layers
        for layer in self.layers:
            if self.variant == "mlp":
                # MLP-only: apply MLP to each position independently with residual
                h = h + layer(h)
            else:
                # Attention-based: pre-norm with residual
                h = layer(h)

        h = self.ln_f(h)

        # Predict from the counterfactual query token. The final y^CF token is the
        # teacher-forced target and must stay one step ahead of the prediction.
        logits = self.read_out(h)  # (B, seq_len, n_dims)
        pred = logits[:, -2, :]   # (B, n_dims) — predict y^CF from x^CF position

        if return_loss:
            # Ground truth y^CF is appended after the query token.
            target = x[:, -1, :]
            loss = nn.functional.mse_loss(pred, target)
            return pred, loss
        else:
            return pred

    def get_config(self) -> dict:
        return {
            "n_dims": self.n_dims,
            "n_positions": self.n_positions,
            "n_vars": self.n_vars,
            "d_model": self.d_model,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "block_setup": self.block_setup,
            "variant": self.variant,
        }


def build_model(
    n_dims: int = 5,
    n_positions: int = 50,
    n_vars: int = 2,
    d_model: int = 128,
    n_layer: int = 6,
    n_head: int = 4,
    block_setup: bool = True,
    variant: str = "standard",
    resid_dropout: float = 0.0,
) -> CounterfactualTransformer:
    """
    Build a counterfactual regression model.
    Alias for CounterfactualTransformer constructor.
    """
    return CounterfactualTransformer(
        n_dims=n_dims,
        n_positions=n_positions,
        n_vars=n_vars,
        d_model=d_model,
        n_layer=n_layer,
        n_head=n_head,
        block_setup=block_setup,
        variant=variant,
        resid_dropout=resid_dropout,
    )
