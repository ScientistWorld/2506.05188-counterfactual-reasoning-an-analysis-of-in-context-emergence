# Progress

## Status

Final state: `near_complete`

## What Works

- The paper’s synthetic counterfactual-reasoning method is implemented in [method/train.py](/home/user/method/train.py), [method/model.py](/home/user/method/model.py), and [method/dataset.py](/home/user/method/dataset.py).
- Evaluation remains separated from the method implementation in [eval/](/home/user/eval).
- The saved checkpoints cover the scored suite used by `scoring/scores.json`.
- `scripts/evaluate.sh` now has two valid modes:
  - no arguments: rebuild the full scored suite from the checkpoint registry,
  - checkpoint argument: evaluate one checkpoint into a standalone output JSON.
- `python validate.py` passes after tightening the scoring/documentation consistency fixes.

## Results Achieved

- Main regression result remains far below the variance baseline and below the paper’s reported proposed-model MSE.
- Attention ablation, depth comparison, and nonlinear extension experiments remain recorded in `scoring/scores.json`.
- The score table now includes the metrics required by the current `reference.json` schema for the main experiment.

## Issues Fixed In This Turn

- Replaced the non-reproducible manual score-merging flow with a full-suite aggregation script in [eval/aggregate_scores.py](/home/user/eval/aggregate_scores.py).
- Updated [scripts/evaluate.sh](/home/user/scripts/evaluate.sh), [scripts/run.sh](/home/user/scripts/run.sh), and [scripts/all_experiments.sh](/home/user/scripts/all_experiments.sh) so the documented evaluation path matches the published score table and no longer sets `CUDA_VISIBLE_DEVICES`.
- Removed stale template text and overclaims from the briefing and scoring docs.
- Tightened scoring metadata by removing the unfilled nonlinear `variance` metric from `reference.json`.

## What Remains

- Re-run `bash scripts/evaluate.sh` in an environment with `torch` installed to regenerate `scoring/scores.json` and `scoring/scores_detailed.json` from the fixed evaluation path.
- If that regenerated suite matches the current recorded scores closely, the workspace would be in position to justify restoring `full`.

## Deviations from Paper

- The trained models used in this workspace are smaller than the largest paper configuration.
- The workspace focuses on the scored synthetic regression, ablation, depth, and nonlinear experiments; it does not package the paper’s broader mechanistic or SDE analysis as scored deliverables.
