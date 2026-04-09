# Evaluation Targets

These targets define the intended gym rubric. The current workspace still needs a corrected score-producing run before every target below is populated in `scoring/scores.json`.

## Primary

### `counterfactual_regression_main`

- What it tests: whether the proposed model can predict counterfactual outcomes on the main linear benchmark.
- Primary metric: `mse` at 35 in-context examples.
- Direction: lower is better.
- Evaluation command: `bash scripts/evaluate.sh`

## Constraint

### `counterfactual_regression_main`

- What it tests: whether the proposed model is actually using the prompt rather than regressing toward a generic guess.
- Constraint metrics:
  - `variance_baseline.mse`: the variance-level error of ignoring the prompt.
  - `ols_optimal.mse`: a simple closed-form estimator on the same task.
  - `log_mse`: log-scaled form of the primary metric used in the paper’s plots.
- Direction:
  - `gpt2_standard.mse` should be far below `variance_baseline.mse`.
  - `gpt2_standard.mse` should remain in the same performance regime as `ols_optimal.mse`.
- Evaluation command: `bash scripts/evaluate.sh`

## Ablation

### `attention_ablation`

- What it tests: whether the full model’s behavior depends on the architectural components isolated by the paper.
- Primary metric: `mse`.
- Direction: lower is better; removing the key component should not improve the method in a way that invalidates the paper’s claim.
- Evaluation command: `bash scripts/evaluate.sh`

### `depth_comparison`

- What it tests: how counterfactual performance changes as depth and head allocation vary.
- Primary metric: `mse`.
- Direction: lower is better.
- Evaluation command: `bash scripts/evaluate.sh`

### `nonlinear_extensions`

- What it tests: whether the same counterfactual-prediction task remains learnable under the paper’s nonlinear causal mechanisms.
- Primary metric: `mse`.
- Direction: lower is better.
- Evaluation command: `bash scripts/evaluate.sh`
