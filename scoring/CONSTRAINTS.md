# Scientist Constraints

## Problem setup

- Use the provided synthetic counterfactual benchmark rather than replacing it with a different task.
- Keep the sequence format with observed pairs, an index token, a counterfactual query, and a counterfactual target.
- Keep evaluation on the held-out generator used by `eval/`.

## Data

- Use the benchmark generator in [dataset.py](/home/user/data/dataset.py); do not replace it with a different problem.
- Keep the standard linear benchmark at embedding dimension 5, uniform latent sampling, and 35-example scoring for the primary result.
- For nonlinear extensions, stay within the shipped transformation family from the workspace reference suite if those experiments are activated in future scored runs.

## Allowed solution scope

- Solve the task from the prompt itself rather than with oracle access to the latent variables or the data generator internals.
- Do not use closed-form counterfactual calculators, symbolic shortcuts, retrieval systems, or external pretrained systems as the main scored solution.
- Baselines may differ only where a scored experiment explicitly defines a comparison point.

## Training and evaluation

- Keep the same held-out evaluation protocol and report scores through `bash scripts/evaluate.sh`.
- Do not change the benchmark by using extra supervision, external datasets, or different targets.
- Improvements must come from method changes within the same problem family, not from redefining the task or scaling with outside resources.
