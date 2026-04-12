# Progress

## Status

Current state: `none`

## What Works

- The workspace contains the paper-specific benchmark scaffold: synthetic data generation, method-agnostic evaluation, and baseline scoring for the linear counterfactual regression task.
- The official ICCR code release is vendored under [method/iccr](/home/user/method/iccr) and the active submission path now routes through that code instead of the local simplified scaffold.
- [scripts/run.sh](/home/user/scripts/run.sh) now performs a bounded GPU smoke run of the released one-head Transformer config and then calls [scripts/method.sh](/home/user/scripts/method.sh) to train, evaluate, and merge a proposed-method score into [scoring/scores.json](/home/user/scoring/scores.json) if the run succeeds.
- [scripts/evaluate.sh](/home/user/scripts/evaluate.sh) still rebuilds the canonical baseline entries and now merges method JSON outputs rather than replacing the whole score file.
- [scripts/baseline.sh](/home/user/scripts/baseline.sh) and [scripts/reproduce.sh](/home/user/scripts/reproduce.sh) now align with that same contract: the baseline path is method-agnostic and the learned-model path goes only through the vendored official implementation.
- [environment/container.def](/home/user/environment/container.def) and [environment/setup.sh](/home/user/environment/setup.sh) are back in the required split: OS-level packages only in the container definition, Python dependencies only in setup.

## Results Achieved

- No valid learned-method result is available yet.
- The canonical [scoring/scores.json](/home/user/scoring/scores.json) currently records only `variance_baseline` and `ols_optimal` for `counterfactual_regression_main`.
- `python validate.py` passes, so the environment package and score contract are structurally usable even before the first successful official-method run.

## Issues Encountered

- Earlier local training and evaluation code drifted away from the released implementation and was not strong enough to support a method-faithful milestone claim.
- The environment packaging had regressed: `environment/container.def` contained merged Python-install logic that belonged in `setup.sh`.
- The active score import path previously overwrote `scoring/scores.json`, which would have discarded baseline entries after a successful method run.

## Issues Fixed In This Turn

- Re-audited the workspace against the paper and the vendored upstream release before spending more GPU budget.
- Removed the invalid Python-install payload from [environment/container.def](/home/user/environment/container.def) so it again contains only the base image and OS-level setup.
- Expanded [environment/setup.sh](/home/user/environment/setup.sh) to install the Python packages required by the vendored ICCR code path.
- Replaced [scripts/method.sh](/home/user/scripts/method.sh) with an entrypoint that trains the released ICCR code under `method/iccr/src`, evaluates the resulting checkpoint with [method/iccr_eval_official.py](/home/user/method/iccr_eval_official.py), and merges the produced score into the canonical score file.
- Replaced [scripts/run.sh](/home/user/scripts/run.sh) with a smoke-submit wrapper that checks runtime imports and then executes the official-method path.
- Updated [scripts/evaluate.sh](/home/user/scripts/evaluate.sh) so external score JSON files are merged into the existing canonical score file instead of replacing it.
- Removed the stale learned-baseline path from [scripts/baseline.sh](/home/user/scripts/baseline.sh) so shipped baselines no longer train the local simplified scaffold.
- Updated [scripts/reproduce.sh](/home/user/scripts/reproduce.sh) and the briefing docs so the packaged end-to-end path consistently treats the vendored release as the authoritative method.

## What Remains

- Complete the submitted GPU smoke run and confirm it produces `checkpoints/iccr_runs/official_one_head_smoke/state.pt`.
- Verify that the smoke evaluation writes a proposed-method result under `depth_comparison -> full_8layer_1head` in [scoring/scores.json](/home/user/scoring/scores.json).
- If the smoke run succeeds, scale from the one-head slice to the main paper setting and then extend coverage to the attention-only and MLP-only comparisons needed for `core_claim`.

## Deviations From Paper

- The next submitted run uses the released one-head configuration (`conf/one_head.yaml`) as a low-cost smoke test, not the paper’s full main setting. That is appropriate only for validating the official pipeline and does not support `core_claim`.
- The current benchmark output contains only baseline comparators until an official-method checkpoint finishes successfully.
