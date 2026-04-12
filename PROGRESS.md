# Progress

## Status

Current state: `none`

## What Works

- The synthetic task setup, training loop, and evaluation separation are in place.
- The core implementation now predicts `y^CF` from the `x^CF` token, which matches the original repo’s autoregressive formulation instead of leaking the answer token.
- The active submission script [scripts/run.sh](/home/user/scripts/run.sh) is a bounded smoke test on the paper’s published main linear architecture shape (12 layers, 8 heads, `d_model=256`) and now imports the resulting smoke score JSON into the canonical [scoring/scores.json](/home/user/scoring/scores.json) if the checkpoint is produced.
- Score aggregation now computes the variance and OLS baselines from generated evaluation samples instead of copying paper-reported numbers into `scores.json`.
- A concrete baseline implementation now exists under [baseline/ols.py](/home/user/baseline/ols.py) for the closed-form OLS comparator on the additive linear task.
- Auxiliary experiment scripts have been cleaned so they no longer pin GPUs manually, force a fixed `z` during evaluation, or point at stale checkpoint names.
- The packaging path no longer depends on bootstrapping Python and CUDA Torch into the overlay during setup. [environment/container.def](/home/user/environment/container.def) now uses the official `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime` base image and has been repaired to contain OS-level setup only, while [environment/setup.sh](/home/user/environment/setup.sh) handles the minimal Python-side runtime.

## Results Achieved

- No valid reproduced results are currently claimed.
- The previous checkpoint metrics and aggregate score table are invalidated by the discovered label leakage and should not be used as evidence for any milestone.

## Issues Fixed In This Turn

- Re-audited the local method against the paper and the vendored upstream ICCR release to confirm the active target is still the paper’s additive counterfactual regression algorithm rather than a surrogate.
- Removed the invalid merged Python-install block from [environment/container.def](/home/user/environment/container.def) so the container definition is again limited to the base image and OS-level packages only.
- Tightened [environment/setup.sh](/home/user/environment/setup.sh) to resolve the base-image interpreter more robustly (`python` or `python3`) and to install the minimal runtime dependency with `uv pip install --system`, which matches the workspace packaging rules.
- Confirmed the current smoke submission path in [scripts/run.sh](/home/user/scripts/run.sh) is pointed at the paper’s main 12-layer, 8-head, 256-hidden standard Transformer and imports the benchmark generator from [data/dataset.py](/home/user/data/dataset.py), so the next compute result should answer runtime correctness rather than package layout drift.
- Final verification confirmed the workspace should remain at milestone `none`: the canonical score file still contains only baseline comparators and no corrected learned-method result.
- Adjusted the gym scoring contract in [scoring/reference.json](/home/user/scoring/reference.json) so `log_mse` is kept as a reported diagnostic but no longer carries separate score weight; otherwise the main experiment would double-count the same underlying error signal.
- Removed the invalid merged Python-install logic from [environment/container.def](/home/user/environment/container.def) so the container definition again respects the required split: OS packages in `container.def`, Python packages in `setup.sh`.
- Promoted [scripts/method.sh](/home/user/scripts/method.sh) from the stale 8-layer/1-head debug slice to the paper’s main 12-layer/8-head/256d standard Transformer setting for the primary benchmark.
- Updated [eval/aggregate_scores.py](/home/user/eval/aggregate_scores.py) and [scripts/baseline.sh](/home/user/scripts/baseline.sh) to use consistent checkpoint names for the main model and the MLP-only ablation.
- Added [baseline/ols.py](/home/user/baseline/ols.py) as a reusable closed-form baseline implementation.
- Reworked [scripts/run.sh](/home/user/scripts/run.sh) so a successful smoke checkpoint is evaluated and imported into the canonical score path instead of only writing a scratch JSON under `tmp/`.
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
- Investigated the repeated setup-time failures further and found that prefetching the full split CUDA wheel stack locally is not practical under the current disk pressure (`No space left on device` while downloading `nvidia_cudnn_cu12`).
- Switched the container base image to the official PyTorch CUDA runtime so the scheduler no longer needs to install Torch, CUDA user-space libraries, and cuDNN into the overlay during setup.
- Simplified the runtime interpreter resolution to target the base-image Python directly (`/opt/conda/bin/python` or system `python3`) instead of a managed overlay-local interpreter.
- Replaced the next submission payload with a single short standard-Transformer smoke run on the paper’s 12L/8H/256d linear setting, plus a direct eval write to `tmp/`, so the next test-node result answers whether the corrected method truly runs end-to-end inside the packaged environment.

## What Remains

- Submit the repaired GPU smoke job with the cleaned container definition and updated setup script so the scheduler rebuilds the environment from the compliant split.
- Re-run the corrected test-node job with the repaired PyTorch runtime container and confirm the job both builds and reaches the short 12L/8H training loop.
- Confirm that the smoke job produces a real checkpoint and writes a proposed-method entry into canonical `scoring/scores.json`, which would justify upgrading to `method_runs`.
- Run the corrected main experiment and ablations on a GPU node once the packaged environment is stable.
- Inspect the corrected MSE values against the variance baseline and the paper’s reported scale.
- If the fixed run succeeds, update `scoring/scores.json`, milestone tracking, and the broader experiment suite accordingly.
- Re-run `python validate.py` after the repair job populates `scoring/scores.json`.
- Tighten `scoring/reference.json` against direct paper values where currently marked as visually approximated.

## Deviations from Paper

- The reusable helper scripts outside the active smoke path still target a reduced 8-layer/1-head slice for debugging, even though the paper’s main linear benchmark is the 12-layer/8-head standard Transformer. That drift is documented and remains to be repaired before claiming `core_claim`.
- The active `scores.json` before the GPU rerun contains only method-agnostic baselines for the main experiment; ablation scores will be restored once corrected checkpoints have been recomputed.
- Additional depth, diversity, nonlinear, and SDE experiments will only be reinstated after the corrected core pipeline is validated.
