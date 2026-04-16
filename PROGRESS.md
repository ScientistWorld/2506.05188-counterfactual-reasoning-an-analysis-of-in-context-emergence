# Progress

## Status

Current state: `none`

## What Works

- The workspace contains the paper-specific benchmark scaffold: synthetic data generation, method-agnostic evaluation, and baseline scoring for the linear counterfactual regression task.
- The official ICCR code release is vendored under [method/iccr](/home/user/method/iccr) and the active submission path now routes through that code instead of the local simplified scaffold.
- The vendored ICCR utilities now have the missing workspace-local [directories.py](/home/user/method/directories.py) shim they expect for run discovery and probing outputs.
- [scripts/run.sh](/home/user/scripts/run.sh) now targets the paper's main GPT-2 regression setting and preflight-imports the actual vendored ICCR modules before it calls [scripts/method.sh](/home/user/scripts/method.sh).
- [scripts/evaluate.sh](/home/user/scripts/evaluate.sh) still rebuilds the canonical baseline entries and now merges method JSON outputs rather than replacing the whole score file.
- [scripts/baseline.sh](/home/user/scripts/baseline.sh) and [scripts/reproduce.sh](/home/user/scripts/reproduce.sh) now align with that same contract: the baseline path is method-agnostic and the learned-model path goes only through the vendored official implementation.
- [environment/container.def](/home/user/environment/container.def) and [environment/setup.sh](/home/user/environment/setup.sh) are back in the required split: OS-level packages only in the container definition, Python dependencies only in setup.

## Issues Fixed In This Turn

- Job `119c53d4-0dc` failed before the first training step with `NotImplementedError: QuinineArgumentParser doesn't support abbreviated arguments.`
- Root cause: [scripts/run.sh](/home/user/scripts/run.sh) passed `--training.constant_z -1`; the released Quinine parser scans raw argv and treats the standalone `-1` value as an unsupported abbreviated flag. The paper's random-z setting is already the default, so the training launch now omits this override.
- Reworked [scripts/run.sh](/home/user/scripts/run.sh) so post-training scoring evaluates only the primary 35-example setting for `counterfactual_regression_main -> gpt2_standard`, avoiding the previous risk of overwriting the primary metric with a later 50-example result.
- Restored [scripts/evaluate.sh](/home/user/scripts/evaluate.sh) to a method-agnostic score builder/merger: it computes variance and OLS baselines, then optionally merges a method-emitted score JSON.
- Replaced method-specific checkpoint loading in [eval/evaluate.py](/home/user/eval/evaluate.py) and [eval/checkpoint_evaluation.py](/home/user/eval/checkpoint_evaluation.py) with score-JSON validation utilities so `eval/` no longer imports from `method/`.
- Verified `bash -n` for shipped scripts, `py_compile` for key Python entrypoints, no method imports in `eval/`, and `python validate.py --compare`.

## Issues Fixed In Prior Turns

- **Root cause of repeated smoke-test failures**: The Python heredoc in `run.sh` manipulated `sys.path` inside a subprocess, but subsequent bash commands and the `launch_iccr.py` call ran in the same outer shell — the broken overlay `transformers` at `/opt/conda/lib/python3.11/site-packages/transformers/` (missing `dependency_versions_table.py`) was imported before `launch_iccr.py` could fix the path.
- Fixed `run.sh` smoke test to only import `torch`, `numpy`, `yaml`, `munch` (all available in overlay without transformers issues). The vendored transformers is correctly managed by `launch_iccr.py`'s `sys.path` manipulation when the actual method runs.
- Also confirmed and fixed: `container.def` had the entire `setup.sh` payload pasted into its `%post` section, violating the OS-level-only requirement. Now `container.def` contains only the base image and `apt-get install ca-certificates`. Python packages live in `setup.sh`.

## Results Achieved

- No valid learned-method result is available yet.
- The canonical [scoring/scores.json](/home/user/scoring/scores.json) currently records only `variance_baseline` and `ols_optimal` for `counterfactual_regression_main`.
- `python validate.py` passes, so the environment package and score contract are structurally usable even before the first successful official-method run.
- A fresh `bash scripts/evaluate.sh` verification pass still rebuilds the same baseline-only canonical scores without importing from `method/`, which confirms the shipped evaluator remains usable as a standalone gym entrypoint.
- On 2026-04-16, `python validate.py --compare`, `bash -n` for shipped scripts, and `py_compile` for key Python entrypoints all passed after the latest vendored-transformers stub fix.
- On 2026-04-16 22:11 UTC, validation passed again after removing the Quinine-negative-token failure and restoring strict `eval/` vs `method/` separation.

## Issues Encountered

- Earlier local training and evaluation code drifted away from the released implementation and was not strong enough to support a method-faithful milestone claim.
- The environment packaging had regressed: `environment/container.def` contained merged Python-install logic that belonged in `setup.sh`.
- The active score import path previously overwrote `scoring/scores.json`, which would have discarded baseline entries after a successful method run.
- The vendored training path still had a hard import failure: `method/iccr/src/train.py` imported `eval.py`, and `eval.py` imported a missing `directories` module.
- The active method wrapper was aimed at the auxiliary depth-comparison slice, so even a successful run would not have populated the benchmark's main scored experiment.
- The most recent GPU submission still failed before training because `/opt/conda/bin/python` imported a broken overlay `transformers` package missing `dependency_versions_table.py` instead of the vendored runtime copy.
- The attempted environment-side repair then timed out, so reinstalling `transformers` inside setup is too slow for this overlay budget.
- The current smoke wrapper had another paper-code mismatch: it shrank `train_steps` and `batch_size` for a quick test but still passed the full-run `training.diversity`, which the released dataset code rejects via an assertion.
- Job `119c53d4-0dc` exposed the next runtime issue: Quinine rejects standalone negative values such as `-1` when they are passed as separate CLI tokens.

## Issues Fixed In This Turn

- Re-audited the workspace against the paper and the vendored upstream release before spending more GPU budget.
- Added [directories.py](/home/user/method/directories.py) under `method/` so the released `eval.py` and `write_eval.py` path helpers resolve inside this workspace without putting raw helper code in the repo root.
- Repointed [scripts/method.sh](/home/user/scripts/method.sh) at the paper's main `conf/counterfactual.yaml` setup and aligned its default run id, training horizon, and score target with `counterfactual_regression_main -> gpt2_standard`.
- Replaced the old one-head smoke wrapper in [scripts/run.sh](/home/user/scripts/run.sh) with a resumable main-experiment submission that preflight-imports the vendored ICCR modules before training starts.
- Fixed the environment build break in [environment/setup.sh](/home/user/environment/setup.sh) by restoring the `munch==2.5.0` pin required by `quinine==0.3.0` and making the setup preflight version-aware so incompatible partially installed overlays are not treated as valid.
- Hardened [environment/setup.sh](/home/user/environment/setup.sh) against interrupted installs by making the health check import critical runtime submodules, force-reinstalling `transformers`, force-reinstalling `quinine`, and running a post-install smoke import before the scheduler launches a job.
- Replaced that too-slow environment repair with a vendored runtime override: [method/vendor/transformers](/home/user/method/vendor/transformers) now contains the known-good `transformers==4.17.0` wheel contents, and [scripts/run.sh](/home/user/scripts/run.sh) plus [scripts/method.sh](/home/user/scripts/method.sh) prepend `/home/user/method/vendor` to `PYTHONPATH` so jobs import the workspace copy before the broken overlay package.
- Trimmed [environment/setup.sh](/home/user/environment/setup.sh) back to lightweight dependency checks and installation, while still smoke-importing `quinine`, `tokenizers`, and `huggingface_hub`.
- Inspected the latest job artifacts under `/home/user/jobs/4c735a56-6bd` and confirmed the failure occurs inside the initial dependency smoke in [scripts/run.sh](/home/user/scripts/run.sh), before the official method starts training.
- Added [method/launch_iccr.py](/home/user/method/launch_iccr.py), a deterministic launcher that inserts `/home/user/method/vendor`, `/home/user/method/iccr/src`, and the workspace paths at the front of `sys.path` before executing the released ICCR scripts.
- Updated [scripts/method.sh](/home/user/scripts/method.sh) so both the official training call and the official checkpoint evaluation call execute through that launcher instead of invoking the raw scripts directly.
- Strengthened the import smoke in [scripts/run.sh](/home/user/scripts/run.sh) to reorder `sys.path` inside the interpreter itself and print the actual `transformers` import path at runtime.
- Recast the next submission as a short official-method end-to-end smoke run (`TRAIN_STEPS=200`, `SAVE_EVERY_STEPS=50`, `BATCH_SIZE=32`, `EVAL_STEPS=20`) so the next job should validate the training/evaluation path rather than just the container setup.
- Removed the stray merged Python-install block from [environment/container.def](/home/user/environment/container.def), restoring the required split between base-image OS setup and Python dependency installation.
- Fixed the released-code smoke mismatch in [scripts/run.sh](/home/user/scripts/run.sh) by deriving `DIVERSITY` from the active smoke settings instead of keeping the full 50k-step default.
- Removed the reintroduced merged Python-install payload from [environment/container.def](/home/user/environment/container.def) again after finding the workspace had been left in an invalid terminal state.
- Made [environment/setup.sh](/home/user/environment/setup.sh) install `packaging` explicitly so the vendored `transformers` runtime does not rely on a transitive dependency being present in the overlay.
- Updated [method/iccr_eval_official.py](/home/user/method/iccr_eval_official.py) to emit both `mse` and `log_mse`, keeping official-method score output aligned with the main benchmark metrics in [scoring/reference.json](/home/user/scoring/reference.json).
- Corrected the stale stage description in [briefing/overview.md](/home/user/briefing/overview.md) so it now reflects the active 12-layer, 8-head official main run rather than an obsolete one-head smoke narrative.

## What Remains

- Produce a valid learned checkpoint under `checkpoints/iccr_runs/official_gpt2_standard_main/state.pt`.
- Verify that the official evaluation writes a proposed-method result under `counterfactual_regression_main -> gpt2_standard` in [scoring/scores.json](/home/user/scoring/scores.json).
- Only after that result exists can the workspace move beyond `none` and attempt additional paper experiments such as the attention and depth comparisons.
- The next queued/submitted job should resume the existing official ICCR checkpoint and complete the 50k-step main run; action metadata must report `none` until that job returns a learned score.

## Deviations From Paper

- None in the active submission plan: the next job uses the released main linear-regression configuration (`conf/counterfactual.yaml`) with the paper's published 12-layer, 8-head Transformer and 50k training steps.
- The current benchmark output contains only baseline comparators until an official-method checkpoint finishes successfully.
