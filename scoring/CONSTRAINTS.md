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
- Prompt-only estimators are allowed if they consume exactly the same prompt fields as learned methods and are evaluated through the same prediction interface.
- Do not use retrieval systems, external pretrained systems, hidden labels, or generator-side latent variables as the main scored solution.

## Training and evaluation

- Keep the same held-out evaluation protocol and report scores through `bash scripts/evaluate.sh`.
- Do not change the benchmark by using extra supervision, external datasets, or different targets.
- Improvements must come from method changes within the same problem family, not from redefining the task or scaling with outside resources.
