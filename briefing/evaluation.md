# Evaluation

The workspace evaluates candidate methods on synthetic counterfactual regression prompts and reports mean squared error (MSE) on held-out sequences. Lower MSE is better.

## Primary metric

- `mse`: mean squared error on the counterfactual target at 35 in-context examples.
- `log_mse`: natural log of MSE for the main regression experiment, included because the paper reports log-scaled error plots.

## Active scored experiments

- `counterfactual_regression_main`: main benchmark for counterfactual prediction quality.
- `attention_ablation`: compares models after removing or isolating architectural components.

The paper also reports depth and nonlinear-extension results. Those remain documented in `scoring/reference.json`, but they are not part of the active gym target set until corrected reproduced scores exist for them.

## Baselines and constraints

- A variance-level baseline captures the error of ignoring the prompt.
- An OLS baseline captures the error of a simple closed-form estimator on the linear task.
- The scientist should improve results while staying within the same task definition and causal data generator.

## Evaluation procedure

1. Load a compatible candidate model or checkpoint.
2. Generate fresh held-out prompts from the benchmark generator in `data/`.
3. Evaluate at multiple context lengths and record the primary `n_points=35` score for the scored experiment.
4. Write `scoring/scores.json`.

The standard entrypoint is `bash scripts/evaluate.sh`. With no arguments it rebuilds the active scored suite from saved checkpoints. With a compatible checkpoint path it evaluates one checkpoint into a standalone JSON file. With a JSON path it installs an externally produced score file into the standard location, so future methods are not forced to use the shipped checkpoint format.
