# Verification Report

## Initial Assessment

The workspace started this verification turn at milestone `full`. That milestone is justified: `scoring/scores.json` contains reproduced results for all six experiments in `scoring/reference.json`, including the main counterfactual-regression result, context-length sweep, ablation comparisons, depth comparison, and nonlinear extensions. The core learned method result beats both the variance and prompt-only regression baselines on the primary 35-example task.

## Issues Found

- **Critical:** `eval/` contained solution-side model and checkpoint aggregation helpers (`eval/model.py`, `eval/aggregate_scores.py`). The active evaluator did not import them, but their presence leaked the paper method into the from-scratch problem surface.
- **Major:** The method-agnostic briefing and scoring guide documents still named or implied the paper's architecture and component choices in a few places.
- **Major:** `scoring/reference.json` defined `relative_mse_to_ols` for the context-length experiments, but canonical `scripts/evaluate.sh` did not add that metric to `scoring/scores.json`.
- **Minor:** Existing harness artifacts leave unrelated dirty status in `jobs/`, `trajectory/`, `README.md`, and `manifest.json`. Those are system artifacts, not gym files changed by this verification.

## Fixes Applied

- Moved solution-side helpers from `eval/` into `method/reproduction_helpers/` and updated their imports so `eval/` remains method-agnostic.
- Tightened `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, and `scoring/CONSTRAINTS.md` to describe the task, metrics, and constraints without exposing the paper's specific architecture or implementation choices.
- Updated `scripts/evaluate.sh` to compute `relative_mse_to_ols` whenever an `ols_optimal` baseline is present, then regenerated `scoring/scores.json`.
- Re-ran `python validate.py --compare`; all scoring and structure checks pass.
- Smoke-tested `scripts/evaluate.sh` with canonical scores merged into a temporary output path; it completed successfully.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can run the packaged paper method and compare against all reproduced scores. From-scratch agents can use the problem, data, evaluation scripts, and scoring guidance without seeing method code in the `eval/` surface. The remaining limitation is numerical match quality on some ablation/depth variants: they preserve the paper's qualitative ordering but are worse than visually extracted paper values. This is documented in `PROGRESS.md` and does not invalidate the full coverage milestone because the scores come from the released method path rather than a surrogate.

- Milestone: full
- Ready for gym use: yes
- Confidence: high
- Key limitation: Some ablation/depth scores are directionally correct but not numerically close to the paper's plotted values.
