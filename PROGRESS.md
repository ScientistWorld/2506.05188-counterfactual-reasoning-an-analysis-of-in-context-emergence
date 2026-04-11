# Progress

## Status

Current state: `none`

## What Works

- The synthetic task setup, training loop, and evaluation separation are in place.
- The core implementation now predicts `y^CF` from the `x^CF` token, which matches the original repo’s autoregressive formulation instead of leaking the answer token.
- A corrected repair run has been prepared in [scripts/run.sh](/home/user/scripts/run.sh) for a coherent 8-layer/1-head slice: full Transformer, attention-only Transformer, and MLP-only baseline.
- Score aggregation now computes the variance and OLS baselines from generated evaluation samples instead of copying paper-reported numbers into `scores.json`.
- Auxiliary experiment scripts have been cleaned so they no longer pin GPUs manually, force a fixed `z` during evaluation, or point at stale checkpoint names.

## Results Achieved

- No valid reproduced results are currently claimed.
- The previous checkpoint metrics and aggregate score table are invalidated by the discovered label leakage and should not be used as evidence for any milestone.

## Issues Fixed In This Turn

- Fixed the target position in [method/model.py](/home/user/method/model.py) and [eval/model.py](/home/user/eval/model.py): prediction now comes from the `x^CF` position, while `y^CF` stays the next-token target.
- Restored the paper-consistent default of random `z` (`constant_z = -1`) in training and evaluation entrypoints.
- Replaced the stale verification job script with a corrected repair run that retrains and evaluates fresh checkpoints.
- Updated the repaired score path so baseline entries in `scoring/scores.json` come from `eval/` computations on the benchmark distribution.
- Removed `CUDA_VISIBLE_DEVICES` overrides from helper scripts, changed their eval calls from `constant_z = 14` to `constant_z = -1`, and routed score rebuilding through [scripts/evaluate.sh](/home/user/scripts/evaluate.sh) rather than hardcoded inline JSON.

## What Remains

- Run the corrected main experiment, attention-only ablation, and MLP-only baseline on a GPU node.
- Inspect the corrected MSE values against the variance baseline and the paper’s reported scale.
- If the fixed run succeeds, update `scoring/scores.json`, milestone tracking, and the broader experiment suite accordingly.
- Re-run `python validate.py` after the repair job populates `scoring/scores.json`.

## Deviations from Paper

- This workspace uses smaller models than the paper’s largest 12-layer, 8-head GPT-2 configuration to fit the available budget.
- The current repair run targets the main linear setup first using 8-layer/1-head variants that are closer to the paper’s ablation family than the previous 6-layer/4-head repair plan.
- Additional depth, diversity, nonlinear, and SDE experiments will only be reinstated after the corrected core pipeline is validated.
