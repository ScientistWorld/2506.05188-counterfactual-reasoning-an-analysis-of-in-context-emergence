# Evaluation Targets

These targets describe what future scientist agents should try to improve. The system scores only the experiments that actually appear in `scoring/scores.json`.

## Primary Target

### `counterfactual_regression_main`

- What it tests: whether a candidate method can predict counterfactual outcomes on the benchmark’s main linear task.
- Primary metric: `mse` at 35 in-context examples.
- Supplemental metric: `log_mse`, which reports the same error on a log scale and is tracked for readability rather than separate score credit.
- Direction: lower is better.
- Evaluation command: `bash scripts/evaluate.sh`

## Context-Length Targets

### `counterfactual_regression_20pt`

- What it tests: whether a candidate method remains useful when the prompt contains fewer factual examples.
- Primary metric: `mse` at 20 in-context examples.
- Supplemental metric: `log_mse`.
- Direction: lower is better.

### `counterfactual_regression_50pt`

- What it tests: whether a candidate method continues to benefit from additional factual examples in the prompt.
- Primary metric: `mse` at 50 in-context examples.
- Supplemental metric: `log_mse`.
- Direction: lower is better.

## Comparison Targets

### `counterfactual_regression_main`, `counterfactual_regression_20pt`, `counterfactual_regression_50pt`

- The candidate method should clearly outperform `variance_baseline`, which represents ignoring the prompt.
- The candidate method should stay competitive with `ols_optimal`, which is a strong non-learned benchmark reference on the same task.
- These comparison points are benchmark references within the same experiment, not extra outputs that a scientist must provide for a new method.

## Extended Targets

- `attention_ablation` is now scored for all five reference methods present in `scoring/reference.json`. It compares constrained candidate classes on the same counterfactual prediction task and uses lower `mse` as the primary outcome.
- `depth_comparison` is now scored for all six reference variants present in `scoring/reference.json`. It compares candidate classes with different depth/head-count allocations on the same counterfactual prediction task and uses lower `mse` as the primary outcome.
- `nonlinear_extensions` is now scored for all three nonlinear structural-equation settings in `scoring/reference.json`. It tests whether the same counterfactual prediction benchmark remains solvable when the outcome relationship is nonlinear, with lower `mse` as the primary outcome.
- Reference-only experiments become scored gym targets only after reproduced results for them are present in `scoring/scores.json`.
