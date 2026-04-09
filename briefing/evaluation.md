# Evaluation

The workspace evaluates reproduced models on synthetic counterfactual regression prompts and reports mean squared error (MSE) on held-out sequences. Lower MSE is better.

## Primary metric

- `mse`: mean squared error on the counterfactual target at 35 in-context examples.
- `log_mse`: natural log of MSE for the main regression experiment, included because the paper reports log-scaled error plots.

## Scored experiments

- `counterfactual_regression_main`: main benchmark for counterfactual prediction quality.
- `attention_ablation`: compares models after removing or isolating architectural components.
- `depth_comparison`: compares different depth/head allocations at fixed task setup.
- `nonlinear_extensions`: tests the same counterfactual-prediction problem under alternative causal transformations.

## Baselines and constraints

- A variance-level baseline captures the error of ignoring the prompt.
- An OLS baseline captures the error of a simple closed-form estimator on the linear task.
- The scientist should improve the proposed model while staying within the same task definition and causal data generator.

## Evaluation procedure

1. Load a trained checkpoint.
2. Generate fresh held-out prompts from the benchmark data generator.
3. Evaluate at multiple context lengths and record the primary `n_points=35` score for the scored experiment.
4. Write `scoring/scores.json`.

The standard entrypoint is `bash scripts/evaluate.sh`. With no arguments it rebuilds the full scored suite from the saved checkpoints. With a checkpoint path it evaluates one checkpoint into a standalone JSON file.
