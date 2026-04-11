# Evaluation Targets

These targets define the active gym rubric for the current reproduction stage. They are limited to the experiments that the corrected score file is expected to populate in `scoring/scores.json`.

## Primary

### `counterfactual_regression_main`

- What it tests: whether a candidate method can predict counterfactual outcomes on the main linear benchmark.
- Primary metric: `mse` at 35 in-context examples.
- Direction: lower is better.
- Evaluation command: `bash scripts/evaluate.sh`

## Constraint

### `counterfactual_regression_main`

- What it tests: whether a candidate method is actually using the prompt rather than regressing toward a generic guess.
- Constraint metrics:
  - `variance_baseline.mse`: the variance-level error of ignoring the prompt.
  - `ols_optimal.mse`: a simple closed-form estimator on the same task.
  - `log_mse`: log-scaled form of the primary metric used in the paper’s plots.
- Direction:
  - The candidate method’s `mse` should be far below `variance_baseline.mse`.
  - The candidate method’s `mse` should remain in the same performance regime as `ols_optimal.mse`.
- Evaluation command: `bash scripts/evaluate.sh`

## Ablation

### `attention_ablation`

- What it tests: whether the benchmark outcome changes when the same broad modeling family is restricted in the ways studied by the paper.
- Primary metric: `mse`.
- Direction: lower is better; removing the key component should not improve the method in a way that invalidates the paper’s claim.
- Evaluation command: `bash scripts/evaluate.sh`
