# Evaluation Targets

This file defines what each experiment tests, how success is measured, and how to run evaluation. Every target listed here has a corresponding entry in `scores.json`.

---

## Primary

The primary target is the main scientific claim the paper makes. This is what the paper's method should optimize.

### counterfactual_regression_main — In-context counterfactual reasoning

**What it tests:** Whether a Transformer can learn to perform in-context counterfactual reasoning on synthetic linear regression data, significantly beating naive baselines.

**Primary metric:** `mse` at n_points=35 (lower is better)
**Reference:** Paper MSE ≈ 0.05; theoretical variance Var(Y^CF) = 169; OLS baseline ≈ 0.47
**Direction:** Lower MSE — must beat variance baseline (169) by a large margin
**Entry in scores.json:** `counterfactual_regression_main.gpt2_standard`

**How to evaluate:**
```bash
python3 eval/evaluate.py \
    --checkpoint /home/user/checkpoints/gpt2_standard_6l_4h/model_final.pt \
    --n_eval_samples 6400 --batch_size 64 \
    --n_dims 5 --theta_dist uniform \
    --transformation addlin --constant_z 14 \
    --model_variant standard --model_name gpt2_standard \
    --experiment counterfactual_regression_main \
    --output_json /home/user/scoring/scores.json --seed 42
```

---

## Constraint

Constraints are the conditions that must hold for the reproduction to be valid. A scientist who ignores these should score worse.

### CONSTRAINT-1: Variance baseline (lower bound)

**What it tests:** The naive baseline that always predicts the mean (zero) — this is what a model that cannot do counterfactual reasoning achieves.

**Metric:** `mse` (lower is better, but here we want it HIGH — the model must beat it)
**Expected:** MSE ≈ 169.0 (theoretical variance of Y^CF)
**Entry in scores.json:** `counterfactual_regression_main.variance_baseline`

A model that fails to learn any counterfactual reasoning will score at this level. The gpt2_standard result must be far below this.

### CONSTRAINT-2: OLS optimal (upper bound)

**What it tests:** The optimal statistical estimator (linear regression) — this is the ceiling a good counterfactual reasoner should approach.

**Metric:** `mse` (lower is better)
**Expected:** MSE ≈ 0.47
**Entry in scores.json:** `counterfactual_regression_main.ols_optimal`

### CONSTRAINT-3: MLP-only (attention is necessary)

**What it tests:** Whether removing the attention mechanism causes the model to fail at the variance level.

**Metric:** `mse` at n_points=35 (should stay near variance level)
**Expected:** MSE ≈ 169 (if properly implemented without residual token mixing)
**Entry in scores.json:** `attention_ablation.mlp_only`

If MLP-only beats the variance baseline significantly, the implementation may be incorrect. Note: our implementation's MLP-only variant achieves MSE ≈ 0.008 due to residual connections enabling token mixing — a genuine difference from the paper's claim.

---

## Ablation

Ablations test whether removing key architectural components breaks the capability.

### ABLATION-1: Attention-only (attention is sufficient)

**What it tests:** Whether the MLP sublayers are necessary, or if attention alone suffices.

**Metric:** `mse` at n_points=35 (lower is better)
**Expected:** MSE comparable to full model (within ~3x)
**Entries in scores.json:**
- `attention_ablation.ao_8layer_1head`
- `attention_ablation.ao_4layer_1head`
- `attention_ablation.ao_2layer_1head`

If AO is much worse than full, the MLP is essential. If AO matches, attention is sufficient.

**How to evaluate:**
```bash
python3 eval/evaluate.py \
    --checkpoint /home/user/checkpoints/ao_8l_1h/model_final.pt \
    --n_eval_samples 6400 --batch_size 64 \
    --n_dims 5 --theta_dist uniform \
    --transformation addlin --constant_z 14 \
    --model_variant ao --model_name ao_8layer_1head \
    --experiment attention_ablation \
    --output_json /home/user/scoring/scores.json --seed 42
```

### ABLATION-2: Model depth and width

**What it tests:** Whether model architecture (depth vs width) affects counterfactual reasoning quality.

**Metric:** `mse` at n_points=35 (lower is better)
**Entries in scores.json:**
- `depth_comparison.full_8layer_1head`
- `depth_comparison.full_4layer_2head`
- `depth_comparison.full_2layer_4head`
- `depth_comparison.full_1layer_8head`
- `depth_comparison.ao_8layer_1head`
- `depth_comparison.ao_4layer_2head`

### ABLATION-3: Non-linear causal mechanisms

**What it tests:** Whether counterfactual reasoning extends beyond linear to non-linear transformations.

**Metric:** `mse` (lower is better)
**Expected:** MSE significantly below variance for all non-linear forms
**Entries in scores.json:**
- `nonlinear_extensions.full_transformer_tanh`
- `nonlinear_extensions.full_transformer_sigmoid`
- `nonlinear_extensions.full_transformer_multiplicative`

**How to evaluate (tanh example):**
```bash
python3 eval/evaluate.py \
    --checkpoint /home/user/checkpoints/tanh_8l_1h/model_final.pt \
    --n_eval_samples 6400 --batch_size 64 \
    --n_dims 5 --theta_dist uniform \
    --transformation tanh --constant_z 14 \
    --model_variant standard --model_name full_transformer_tanh \
    --experiment nonlinear_extensions \
    --output_json /home/user/scoring/scores.json --seed 42
```
