# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper demonstrates that **Transformer language models can perform in-context counterfactual reasoning** through a controlled synthetic setup. The key findings are:

1. Language models can learn to do counterfactual reasoning purely from in-context examples
2. The ability emerges from self-attention (specifically induction/copying heads) and model depth
3. Pre-training data diversity is essential for the emergence of counterfactual reasoning
4. The latent concept (θ) is linearly represented in the residual stream
5. A designated "noise abduction head" emerges during training
6. These capabilities extend to sequential dynamical systems (Lotka-Volterra SDEs)

## Approach

### Data Generation (Synthetic Counterfactual Regression)
The paper generates synthetic data with a known causal structure:

**SCM (Structural Causal Model):**
- `X := U_X` (input is just noise)
- `Y := β·X + U_Y` (output is linear in input plus noise)
- `β | θ ~ N(θ, I_E)` — regression coefficient drawn from latent
- `U_X, U_Y | θ ~ N(θ, I_E)` — noise drawn from latent
- `θ ~ U([-6, 6]^E)` — latent parameter uniform over [-6, 6]^E

**Sequence format:**
```
(x₁, y₁), (x₂, y₂), ..., (xₙ, yₙ), z, x^CF, y^CF
```
Where:
- Each `(xᵢ, yᵢ)` is an in-context example
- `z` is an index token indicating which factual observation `(x_z, y_z)` the counterfactual query is based on
- `x^CF` is the hypothetical input
- `y^CF = β·x^CF + u_y` is the target (counterfactual output), which reuses the noise `u_y` from the factual observation

**Training objective:** MSE between predicted `ŷ^CF` and true `y^CF`.

### Model Architectures

**GPT-2 Transformer (standard):**
- 12 layers, 8 attention heads, hidden dimension 256 (or smaller variants)
- Decoder-only, autoregressive next-token prediction
- Learns to predict `y^CF` given the in-context sequence

**Attention-only Transformer (AO):**
- Same architecture but MLP disabled (attention only)
- Shows that attention is sufficient for counterfactual reasoning

**MLP-only Transformer:**
- Attention disabled, MLP only
- Cannot perform counterfactual reasoning (stays at variance level)

**RNN baselines (LSTM, GRU, Elman RNN):**
- 2 layers, hidden dimension 256
- For comparison against recurrent architectures

### Key Experimental Findings

1. **Attention is necessary and sufficient**: AO Transformers match full Transformers, while MLP-only fails completely
2. **Model depth matters**: More layers → lower MSE. 8-layer, 1-head performs best.
3. **Data diversity is critical**: Higher effective support size (more diverse θ) → better OOD generalization
4. **Phase transition**: Counterfactual reasoning emerges during training after sufficient steps
5. **Noise abduction head**: A specific attention head at layer 7 emerges that attends to the relevant (x_z, y_z) pair
6. **Linear representations**: Probing shows θ is linearly encoded in the residual stream (R² ≈ 0.91 after layer 2)

### Theoretical Contribution
The paper proves (Lemma 1, Theorem 1) that counterfactual reasoning for a broad class of functions (additive noise models, multiplicative noise, exponential noise) reduces to a transformation on observed values:
```
y^CF = h(f(x^CF), f(x), y)
```
This provides theoretical grounding for why Transformers can learn this task — they need to copy values and apply a simple transformation.
