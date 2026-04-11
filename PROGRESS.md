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

- Investigated the first corrected GPU test-node submission (`5ab7d8d8-fa0`) and confirmed the environment build now succeeds; the job failed immediately at runtime because `python3` was not on `PATH` inside the clean container.
- Added a shared runtime interpreter resolver in [scripts/python_env.sh](/home/user/scripts/python_env.sh) and updated the shipped entrypoints ([scripts/run.sh](/home/user/scripts/run.sh), [scripts/evaluate.sh](/home/user/scripts/evaluate.sh), [scripts/method.sh](/home/user/scripts/method.sh), [scripts/baseline.sh](/home/user/scripts/baseline.sh)) to use the managed Python explicitly instead of assuming `python3` is available from the shell environment.
- Investigated the second GPU smoke submission (`4c46d085-b79`) and confirmed the remaining issue: the managed Python was being installed under `/home/user/.local`, which is hidden at runtime by the workspace bind mount.
- Moved the managed Python installation target back under overlay-owned `/usr/local/uvpython` in [environment/setup.sh](/home/user/environment/setup.sh) and updated [scripts/python_env.sh](/home/user/scripts/python_env.sh) to resolve interpreters from that overlay path first.
- The next submission was blocked by a 20-minute environment timeout rather than a runtime error. To get under the scheduler budget, [environment/setup.sh](/home/user/environment/setup.sh) now installs only the exact shipped runtime dependencies (`torch` and `numpy`) instead of the broader unused upstream analysis stack.
- Aligned the local delimiter token with the upstream code: the sequence now stores the raw 0-based `z` index at position `-3` instead of a shifted `z+1` encoding.
- Replaced the local MLP-only surrogate block with a pre-norm residual MLP block that matches the released ablation more closely.
- Removed the extra final layer normalization from the local/eval Transformer implementations to better match the released `iccr` models.
- Fixed the target position in [method/model.py](/home/user/method/model.py) and [eval/model.py](/home/user/eval/model.py): prediction now comes from the `x^CF` position, while `y^CF` stays the next-token target.
- Restored the paper-consistent default of random `z` (`constant_z = -1`) in training and evaluation entrypoints.
- Replaced the stale verification job script with a corrected repair run that retrains and evaluates fresh checkpoints.
- Updated the repaired score path so baseline entries in `scoring/scores.json` come from `eval/` computations on the benchmark distribution.
- Removed `CUDA_VISIBLE_DEVICES` overrides from helper scripts, changed their eval calls from `constant_z = 14` to `constant_z = -1`, and routed score rebuilding through [scripts/evaluate.sh](/home/user/scripts/evaluate.sh) rather than hardcoded inline JSON.
- Fixed metadata and packaging drift in the auxiliary scripts: `scripts/download.sh` now reflects the vendored upstream repo and actual dependency set, `scripts/all_experiments.sh` now tags ablation/nonlinear outputs with the correct experiment names, and `briefing/overview.md` no longer overclaims completed reproductions.
- Made the active run scripts resumable by skipping already-finished checkpoints before retraining, which is important under the 5 GPU-hour budget.

## What Remains

- Re-run the corrected test-node job now that the runtime scripts can locate the managed interpreter inside the container.
- Verify that the reworked `/usr/local/uvpython` install survives the runtime bind mount and that `scripts/run.sh` reaches the torch import and smoke test.
- Confirm that the trimmed environment setup completes within the scheduler timeout.
- Run the corrected main experiment and ablations on the now more faithful local architecture.
- Run the corrected main experiment, attention-only ablation, and MLP-only baseline on a GPU node.
- Inspect the corrected MSE values against the variance baseline and the paper’s reported scale.
- If the fixed run succeeds, update `scoring/scores.json`, milestone tracking, and the broader experiment suite accordingly.
- Re-run `python validate.py` after the repair job populates `scoring/scores.json`.
- Tighten `scoring/reference.json` against direct paper values where currently marked as visually approximated.

## Deviations from Paper

- This workspace uses smaller models than the paper’s largest 12-layer, 8-head GPT-2 configuration to fit the available budget.
- The current repair run targets the main linear setup first using 8-layer/1-head variants that are closer to the paper’s ablation family than the previous 6-layer/4-head repair plan.
- The active `scores.json` before the GPU rerun contains only method-agnostic baselines for the main experiment; ablation scores will be restored once corrected checkpoints have been recomputed.
- Additional depth, diversity, nonlinear, and SDE experiments will only be reinstated after the corrected core pipeline is validated.
