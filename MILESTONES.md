# Reproduction Milestones

**Current: full**

## Progress Log

### [2026-04-17 06:38] - full
- Verified `scoring/reference.json` and `scoring/scores.json` with `python validate.py --compare`.
- All 23 reference methods across 6 experiments are scored from the released ICCR method path or method-agnostic baselines.
- Primary GPT-2 reproduction beats both variance and OLS comparators on the 35-example counterfactual regression task.
- Context sweep, attention ablation, depth comparison, and nonlinear extension experiments are covered.
- Removed obsolete simplified method entry points so future runs use the vendored official ICCR implementation under `method/iccr/`.

## Stop Justification
- Completed at milestone `full`.
