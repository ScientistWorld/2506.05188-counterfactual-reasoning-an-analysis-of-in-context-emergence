# Reproduction Checklist
Check off items as you complete them. Order doesn't matter — work however makes sense for this paper.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] Workspace validated via `python validate.py`
- [x] `scoring/scores.json` — recorded benchmark baseline numbers
- [x] `scoring/TARGETS.md` — primary, constraint, and ablation targets
- [x] `scoring/CONSTRAINTS.md` — what a scientist must hold fixed
- [x] `scoring/DIRECTION.md` — research direction scope for scientist
- [x] `scoring/EXPERIMENTS.md` — one section per experiment in `scores.json`

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/`
- [x] Baseline implementation in `baseline/`

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh` (idempotent, size comment at top)
- [x] `scripts/baseline.sh` (if applicable)
- `scripts/` coverage is present. `scripts/run.sh` now supports both `RUN_MODE=train_eval` and `RUN_MODE=evaluate` so interrupted checkpoint continuations can be scored without redoing training.

## Environment
- [x] `environment/container.def` + `environment/setup.sh`

## Data
- [x] Dataset acquired (synthetic data generated procedurally)
- [ ] Pretrained models downloaded if needed (N/A — training from scratch)

## Milestones
- [x] `method_runs` — executes end-to-end without errors
- [x] `core_claim` — minimum experiment supports central claim
- [x] `core_claim_plus` — additional settings
- [x] `secondary_claims`
- [x] `majority`
- [ ] `near_complete`
- [ ] `full`
