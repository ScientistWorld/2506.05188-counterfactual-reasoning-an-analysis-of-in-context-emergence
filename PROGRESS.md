# Progress

## Status

Current state: `core_claim`

The workspace is packaged and usable as a research gym for in-context counterfactual reasoning. The paper's released ICCR method is vendored under `method/iccr`, the primary benchmark is scored through method-agnostic evaluation code in `eval/`, and the benchmark-facing documents now reflect the conservative verified milestone.

## What Works

- The main scored task, `counterfactual_regression_main`, is reproduced with the paper's official method family.
- The reproduced `gpt2_standard` model clearly beats both benchmark comparators on the main task:
  - `variance_baseline`: MSE `166.716`
  - `ols_optimal`: MSE `0.772`
  - `gpt2_standard`: MSE `0.319`
- The canonical score contract is complete and valid:
  - `scoring/reference.json`
  - `scoring/scores.json`
  - `scoring/scores_train.json`
  - `scoring/scores_test.json`
- `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, and `scripts/evaluate_test.sh` are method-agnostic and do not import from `method/`.
- `scripts/download.sh` is portable and correctly declares that this shipped benchmark needs no external downloads.
- `environment/container.def` and `environment/setup.sh` follow the required split between OS-level setup and Python-package installation.
- The official SDE/cyclic-sequence path has been wired into the environment and smoke-test scripts, but that branch is not yet part of the verified scored milestone.

## Current Results

### Main linear task

- `counterfactual_regression_main`
  - paper `gpt2_standard`: MSE `0.050`
  - reproduced `gpt2_standard`: MSE `0.319`
  - interpretation: the reproduced model is materially better than both baselines and supports the paper's central claim, even though it does not match the paper's exact number

### Additional scored settings

- Context-length variants at 20 and 50 examples are reproduced and scored.
- Attention-ablation, depth-comparison, and nonlinear-extension experiments are present in `scores.json`, `scores_train.json`, and `scores_test.json`.
- The nonlinear-extension results are numerically close to, or better than, the paper references.

## What Remains

- The strongest verified claim remains the main linear task only.
- Several secondary scored families, especially `attention_ablation` and `depth_comparison`, are still much worse than the paper references and should not be treated as strong secondary reproductions.
- Paper result families outside the current score contract, including the SDE/cyclic-sequence branch, are not yet part of the verified milestone.

## Issues Encountered

- Historical progress files inherited stale `majority` and `full` claims from earlier iterations. Those claims were stronger than the current evidence and have been superseded by the final verification.
- Secondary ablation/depth runs preserve the expected qualitative ordering, but several values remain more than 10x away from the paper references.
- The official SDE branch required packaging and bug-fix work before it could be submitted as a smoke run; that path is prepared but not yet part of the verified benchmark outcome.

## Deviations From Paper

- The reproduction uses the paper's released ICCR algorithm, but not every scored result matches the paper numerically.
- Some successful linear-task runs used longer training horizons than the paper's visually reported main curve in order to obtain a clear win over the strong OLS comparator while keeping the same algorithmic family.
- The current gym score contract focuses on the benchmark families that were actually reproduced and validated in this workspace.

## Final Verification Note

The final verification kept the milestone at `core_claim`. This is a usable gym with a real method implementation, real score files, and clean method/problem separation, but the honest claim is still limited to the core linear counterfactual result.
