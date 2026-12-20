# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-12-20] - core_claim (hardening)
- The hidden test now scores eval-built networks from submitted weights (12 slots, per-slot architecture and parameter budget, `weights_only` loading). Its prompts come from a 128-bit secret. Any failed slot fails the run, and every metric then gets its worst value. `log_mse` is the scored metric.
- The main reference was retrained to a fixed 480k steps with the official trainer. Hidden-test MSE at 20 / 35 / 50 examples: 0.349 / 0.219 / 0.198 (was 0.430 / 0.320 / 0.537). It now beats least squares at every context length (1.469 / 0.771 / 0.533).
- A better variant (lr annealing) beats the reference by 0.28 `log_mse` at 35 examples (paired SE 0.007). Weaker variants and every tested shortcut score below the reference; details in `HARDENING.md`.
- The milestone stays `core_claim`: the ablation and depth models are still far from the paper's absolute numbers.

### [2026-04-24 14:46] - core_claim
- Completed final verification of the packaged workspace and kept the milestone at `core_claim`.
- Confirmed that `eval/` remains independent from `method/`, the score files align across reference/public/train/test, and no committed `shared/` paths leak into portable code.
- Rewrote the top-level verification and progress records so future scientist agents see one consistent benchmark state instead of stale historical `majority`/`full` claims.

### [2026-04-24 14:40] - core_claim
- Patched the vendored SDE sampler so validation prompts use validation event-time seeds instead of the train split.
- Made the released `conf/sde.yaml` self-consistent for standalone use by setting `training_loss: masked_mse` and `poisson: 0`, matching the paper's official SDE launcher.
- Added a dedicated official SDE train/eval wrapper and switched `scripts/run.sh` to a small resumable SDE smoke job.
- Kept the milestone at `core_claim`: the SDE branch is now wired for compute, but no new SDE result can be claimed until the submitted job finishes.

### [2026-04-24 00:00] - core_claim
- Final verification found that `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` were still coupled to the shipped ICCR checkpoints instead of accepting the same generic method-score JSON contract as `scripts/evaluate.sh`.
- Replaced those wrappers with lightweight, method-agnostic score-merging entry points and smoke-tested both against the existing split score files.
- Kept the central result: the main GPT-2 reproduction still beats both the variance and OLS baselines on the primary task.
- Downgraded the reported milestone from `majority` to `core_claim` because several scored secondary results remain more than 10x away from the paper reference values, so they are not strong enough to justify a broader milestone claim.

### [2026-04-23 22:20] - majority
- Completed the first real train/test design run on compute job `8d6d7f63-799`.
- Produced `scoring/scores_train.json` and `scoring/scores_test.json` from frozen-checkpoint re-inference rather than copied `scores.json` values.
- Verified `validate.py --post-design`: both split score files are structurally valid, method keys match exactly across slices, and train/test values are differentiated.
- Kept the milestone at `majority`: the benchmark split is now usable and anti-shortcut, but the broader paper coverage is still limited to the scored families already documented in the existing audit.

### [2026-04-17 07:20] - majority
- Completed final verification with the stricter paper-level checklist.
- Confirmed validation and standalone evaluation pass, and removed tracked generated `jobs/` and `trajectory/` artifacts from the repository index.
- Kept the milestone at `majority`: the gym is usable and the core claim is reproduced, but unscored paper result families and large secondary ablation/depth numerical gaps prevent an honest `full` milestone.

### [2026-04-17 07:15] - majority
- Re-audited the inherited `full` claim against the paper, not only against the local reference contract.
- Confirmed the official ICCR implementation supports the core claim and covers the main linear task, context sweep, attention ablation, depth comparison, and nonlinear extensions.
- Downgraded the self-reported milestone from `full` to `majority` because the paper's SDE/cyclic-sequence, diversity/OOD, and probing/noise-head result families are not reproduced in the reusable score contract.

### [2026-04-17 07:37] - full
- Completed final verification of the `full` workspace.
- Moved solution-side helper code out of `eval/` so the reusable evaluation package stays method-agnostic.
- Tightened public problem and scoring documentation to avoid leaking the paper method to from-scratch scientist agents.
- Added `relative_mse_to_ols` to canonical evaluation outputs and re-ran `python validate.py --compare`; all checks pass.

### [2026-04-17 06:38] - full
- Verified `scoring/reference.json` and `scoring/scores.json` with `python validate.py --compare`.
- All 23 reference methods across 6 experiments are scored from the released ICCR method path or method-agnostic baselines.
- Primary GPT-2 reproduction beats both variance and OLS comparators on the 35-example counterfactual regression task.
- Context sweep, attention ablation, depth comparison, and nonlinear extension experiments are covered.
- Removed obsolete simplified method entry points so future runs use the vendored official ICCR implementation under `method/iccr/`.

### [2026-04-17 06:43] - full
- Re-audited the continued workspace after the milestone reset and confirmed the active method path still launches the vendored official ICCR implementation.
- Re-ran `python validate.py --compare`; scoring and structure checks passed.
- Smoke-tested `scripts/evaluate.sh` standalone with a temporary output file.
- Fixed `scripts/run.sh` so a bare job defaults to the core train/evaluate path instead of an attention-ablation resume path.
- The strict paper-number audit still finds several secondary ablation scores far above the paper's plotted values, but they are produced by the official algorithm, preserve the relevant ordering, and the full score contract is covered.

### [2026-04-17 07:04] - full
- Re-checked the paper-method path with parallel sub-agent audits and local validation.
- Confirmed the core reproduction still supports the central claim: the official GPT-2 ICCR checkpoint beats both OLS and variance baselines on the main 35-example counterfactual regression task.
- Removed Python package installation from `environment/container.def`; `environment/setup.sh` now handles a missing `uv` binary inside the setup overlay.
- Noted that root `README.md` and `manifest.json` are bind-mounted character devices in this harness and cannot be restored from inside the workspace.

## Stop Justification
- Completed at milestone `core_claim`.
