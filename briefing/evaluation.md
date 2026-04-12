# Evaluation

Candidate methods are evaluated on held-out synthetic counterfactual regression prompts. The main reported quantity is mean squared error (MSE) between the predicted and true counterfactual outputs. Lower error is better.

## Metrics

- `mse`: mean squared error on the counterfactual target at the primary scoring setting of 35 in-context examples.
- `log_mse`: natural log of MSE. This is a supplemental view of the same error scale because the paper plots results on a log axis, but it should not receive separate score weight because it duplicates `mse`.

## Experiment contract

- `counterfactual_regression_main` is the benchmark’s primary comparison point.
- Additional reference experiments, such as ablations and nonlinear extensions, are listed in `scoring/reference.json`.
- The authoritative scored subset for any run is the set of experiments that actually appear in `scoring/scores.json`.

## Comparison points

- A variance-level guesser captures the error of ignoring the prompt.
- A simple closed-form regression estimator captures how well the linear task can be solved without a learned in-context mechanism.
- Any proposed method should be judged against those comparators while staying on the same benchmark definition.

## Evaluation procedure

1. Load a compatible candidate checkpoint, or produce a score JSON in the required experiment-to-method-to-metrics format.
2. Generate fresh held-out prompts from the benchmark generator in `data/`.
3. Evaluate the candidate on the benchmark and record the primary `n_points=35` result for each reported experiment.
4. Write `scoring/scores.json`.

The standard entrypoint is `bash scripts/evaluate.sh`. It can evaluate a compatible checkpoint directly or install an externally generated score JSON into the standard location.
