# Scientist Constraints

## Problem setup

- Use the provided synthetic counterfactual benchmark rather than replacing it with a different task.
- Keep the sequence format with observed pairs, an index token, a counterfactual query, and a counterfactual target.
- Keep evaluation on the held-out generator used by `eval/`.

## Data

- Use the latent-variable generator implemented in [method/dataset.py](/home/user/method/dataset.py) for training-compatible data and [eval/dataset.py](/home/user/eval/dataset.py) for evaluation.
- Keep the standard linear benchmark at embedding dimension 5, uniform latent sampling, and 35-example scoring for the primary result.
- For nonlinear extensions, stay within the shipped transformation family already scored in the workspace.

## Model family

- Stay within decoder-only Transformer variants for the proposed method and its ablations.
- Do not substitute pretrained language models, external retrieval, or unrelated recurrent architectures for the proposed result.
- Baselines may differ only where the scored experiment explicitly defines a baseline variant.

## Training and evaluation

- Keep the same held-out evaluation protocol and report scores through `bash scripts/evaluate.sh`.
- Do not change the benchmark by using extra supervision, external datasets, or different targets.
- Improvements must come from method changes within the same problem family, not from redefining the task or scaling with outside resources.
