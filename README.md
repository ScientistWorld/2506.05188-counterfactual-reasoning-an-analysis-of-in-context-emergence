# Overview

- **Paper ID:** 2506.05188
- **Title:** Counterfactual reasoning: an analysis of in-context emergence
- **Authors:** Moritz Miller, Bernhard Schölkopf, Siyuan Guo
- **Domain:** Causal Reasoning / Language Models / In-Context Learning
- **TL;DR:** Transformer language models can perform in-context counterfactual reasoning (predicting outcomes of hypothetical scenarios) through noise abduction, with self-attention, model depth, and pre-training data diversity as key drivers.

## Short Summary

This paper studies whether large language models can perform **in-context counterfactual reasoning** — predicting consequences of hypothetical changes — using only observational data as context. The authors use a controlled synthetic setup based on linear regression where each sequence contains in-context examples `(x, y)` from an unknown regression, a factual observation `(x_z, y_z)`, a hypothetical input `x^CF`, and the ground truth counterfactual output `y^CF`. The model must predict `y^CF` by abducting the noise from the factual observation and applying it to the hypothetical input. The authors show that GPT-2 Transformers can perform this task, that self-attention (not MLPs) is responsible, that model depth and pre-training data diversity are critical, and that a "noise abduction head" emerges in specific layers. Results extend to Lotka-Volterra stochastic differential equations, providing evidence for counterfactual story generation.

## Key Results

- **GPT-2 Transformer** achieves MSE ≈ 0.05–0.3 on counterfactual regression (vs. variance ≈ 169 for random guessing), approaching the OLS baseline of ~0.47–0.61
- **Attention is sufficient**: Attention-only Transformers match full Transformers; MLP-only Transformers completely fail (constant at variance level)
- **Model depth and data diversity**: Deeper models and more diverse pre-training data (larger effective support size of latent θ) lead to significantly lower MSE and better OOD generalization
- **Emergent behavior**: A "noise abduction head" emerges at layer 7 of GPT-2, specifically attending to the relevant factual (x_z, y_z) pair
- **Lotka-Volterra SDEs**: GPT-2 achieves MSE ≈ 0.0025 on counterfactual prediction for predator-prey dynamics, significantly below RNN baselines

---

# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

This paper studies **in-context counterfactual reasoning** in neural language models: the ability to predict consequences of hypothetical scenarios given only a context of observations.

## Research Question

Given a sequence of observational data points `(x₁, y₁), (x₂, y₂), ..., (xₙ, yₙ)` generated from an unknown data-generating process, and a factual observation `(xⱼ, yⱼ)` at index `j`, can a language model predict the outcome `y^CF` that would have been observed had the input been `x^CF` instead of `xⱼ`, while keeping the noise consistent with the factual observation?

This requires:
1. **Noise abduction**: infer the latent noise `u_y` that explains the factual observation `(xⱼ, yⱼ)`
2. **Intervention**: consider the hypothetical input `x^CF`
3. **Prediction**: predict `y^CF` using `x^CF` and the abduced noise `u_y`

Formally, for data generated from `y = f(x, u_y)` with invertible `T` such that `y = T(f(x), u_y)`, the counterfactual is `y^CF = T(f(x^CF), T⁻¹(f(xⱼ), yⱼ))`.

## Why It Matters

Counterfactual reasoning is a core component of causal thinking — the ability to ask "what would have happened if...?" This is fundamental to:
- Scientific reasoning and discovery
- Decision-making under uncertainty
- Fairness analysis (what if this individual received different treatment?)
- Safe AI deployment (predicting consequences of hypothetical actions)

Understanding whether and how language models can perform counterfactual reasoning is essential for building AI systems that can reason causally rather than merely pattern-matching.

## Success Criteria

A successful solution must:
1. Accurately predict counterfactual outcomes — the predicted `ŷ^CF` should match the true counterfactual `y^CF`
2. Perform noise abduction correctly — the solution must infer the unobserved noise from factual observations
3. Generalize to unseen distributions — the ability should transfer to new data from the same causal structure
4. Work with in-context examples only — no gradient updates or fine-tuning at test time

Performance is measured by **Mean Squared Error (MSE)** between predicted and true counterfactual outcomes. Lower MSE = better counterfactual reasoning. The theoretical floor is the MSE achieved by an optimal estimator (e.g., OLS for linear functions).

---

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

---

# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results.

## Metrics

### Primary Metric: In-context MSE (Mean Squared Error)
The mean squared error between predicted counterfactual values and ground truth counterfactual values, averaged over all test sequences.

For a batch of B sequences, each with embedding dimension E:
```
MSE = (1/(B·E)) * Σ_b || ŷ_{b,z_b}^CF - y_{b,z_b}^CF ||²
```

Where `z_b` is the index token identifying which factual observation the counterfactual query is based on.

Lower MSE = better counterfactual reasoning.

### Supporting Metrics
- **Log-transformed MSE**: `log(MSE)` — used in the paper's plots for better visual scaling
- **Comparison to theoretical variance**: `MSE / Var(Y^CF)` — ratio showing how much better than random guessing
- **Comparison to OLS baseline**: MSE relative to ordinary least squares estimator — shows whether the model beats a simple statistical baseline

### What is "good" performance?
- Random guessing (predicting 0) gives MSE = Var(Y^CF) ≈ 169 (for the standard linear setup)
- An OLS estimator using all in-context examples gives MSE between ~0.47 and ~0.61 (for 50 and 30 examples respectively)
- A good counterfactual reasoner should achieve MSE significantly below variance and competitive with OLS

## Baselines and Targets

### Baselines
1. **Variance baseline** (random guessing): predicting 0 gives MSE = Var(Y^CF) ≈ 169 (log MSE ≈ 5.13)
2. **OLS estimator**: computes regression coefficients from in-context examples, then applies to counterfactual input. MSE ≈ 0.47–0.61 depending on number of in-context examples.
3. **MLP-only Transformer**: Transformer with attention disabled — cannot copy values from context. Should perform at variance level (no counterfactual reasoning).
4. **RNN baselines** (LSTM, GRU, Elman RNN): recurrent architectures for comparison.

### Target Performance Levels
- **MLP-only**: MSE ≈ Var(Y^CF) ≈ 169 (no learning, constant at variance level)
- **GPT-2 / Standard Transformer**: MSE significantly below variance, approaching OLS performance
- **With sufficient in-context examples (35+)**: MSE approaches or beats OLS baseline

## Evaluation Protocol

### Data Generation
- Synthetic dataset: linear regression with additive noise
- Each sequence: `(x₁, y₁), ..., (xₙ, yₙ), z, x^CF, y^CF` where `yᵢ = β·xᵢ + uᵢ`
- Latent parameter `θ` drawn from uniform distribution over [-6, 6]^E
- Regression coefficient `β ~ N(θ, I_E)` and noise `U_X, U_Y ~ N(θ, I_E)`
- Number of in-context examples `n` varies from 2 to 50
- Evaluation on unseen test set (new θ values not seen during training)

### Evaluation Procedure
1. Generate a test set of 6400 sequences (or as many as computationally feasible)
2. For each sequence, compute the model's prediction at the counterfactual position
3. Compute MSE between predictions and ground truth
4. Report mean and standard deviation (with bootstrapped error bars if possible)

### Evaluation Conditions
- **In-distribution**: test data from same distribution as training (same range of θ)
- **Out-of-distribution (OOD)**: test data from a different distribution (e.g., NORMAL vs UNIFORM sampling of θ)

### Key Evaluation Variables
- Number of in-context examples (2 to 50+)
- Model architecture (Transformer vs RNN variants)
- Attention mechanism (full Transformer vs attention-only vs MLP-only)
- Model depth and width
- Data diversity during pre-training (effective support size of θ distribution)

---

# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

<!-- Write your progress here -->
- **2026-04-05**: method_runs achieved. Training pipeline (method/train.py) and evaluation pipeline (eval/evaluate.py) both work end-to-end. 10-step CPU smoke test: 1.25M param GPT-2 (6-layer, 4-head, d_model=128) trained on counterfactual regression data. Initial MSE 12.4 → Final MSE 10.4. Evaluation generates scores.json in correct format matching reference.json. Both pipelines use packages from tmpfs tarball to avoid GPFS corruption. PyTorch 2.5.1+cu121, numpy, scipy, transformers installed.
- **2026-04-06**: Critical bugs fixed:
  - **y_cf in sequence**: Ground truth y_cf was NOT in the input sequence. Fixed by appending y_cf as the last token. Model predicts at position -1. Causal mask ensures no information leakage from future positions.
  - **GPT-2 pre-norm**: StandardGPT2Block and AttentionOnlyGPT2Block now use proper pre-norm architecture (x + sublayer(LN(x))) matching GPT-2's architecture.
  - **torch import**: Added `import torch` to eval/evaluate.py.
  - **Scores format**: Fixed build_scores_json to output `{"experiment": {"metric": value}}` matching reference.json.
  - **PYTHONPATH**: Fixed all scripts to use `/home/user/packages` instead of `/home/user/packages/pylocal`.
  - **eval/model.py synced**: Now uses custom attention (fast on CPU) instead of nn.MultiheadAttention (slow on CPU).
  - GPU job submitted for 50k-step full training (action.yaml). Training should achieve MSE ~0.05 at 35 examples (vs theoretical Var=169).
  - Verified architecture: 20-step corrected model (quick_v3) shows MSE ~156-142 (ratio 0.84-0.92 to variance=169), confirming untrained model is at variance baseline. Full 50k GPU training needed to achieve ~0.05 MSE.
  - **2026-04-06 AM**: GPFS quota issue resolved. setup.sh updated to use `uv pip install` directly (no tarball). Verified torch is in overlay.img (30GB ext4). workspace/packages/ removed. setup.sh cleaned up. GPU job pending resource allocation.
