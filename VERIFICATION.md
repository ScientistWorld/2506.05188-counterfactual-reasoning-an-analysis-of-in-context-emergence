# Verification Report

## Initial Assessment

The workspace arrived with a previously claimed `full` milestone, but the active milestone files had already been corrected to `majority` after a stricter paper-level audit. The local gym is functional: the official ICCR code release is vendored under `method/`, the reusable score contract covers six experiments, `scoring/scores.json` contains entries for every method in `scoring/reference.json`, and `python validate.py --compare` passes.

The `full` claim is not justified against the complete paper. The score contract does not include every reported result family, and several secondary ablation/depth scores are more than 10x away from the visually extracted reference values. The central claim is reproduced: the learned method beats both variance and OLS baselines on the main counterfactual-regression setting.

## Issues Found

- **Major:** The prior `full` milestone overstated paper-level coverage. The reusable score contract omits the SDE/cyclic-sequence, data-diversity/OOD, and residual-probing/noise-head result families.
- **Major:** Several reproduced attention/depth ablation values are directionally aligned but more than 10x worse than the paper's plotted references. These scores come from the released method path, but they should not be treated as a numerically complete reproduction.
- **Minor:** `jobs/` and `trajectory/` artifacts were tracked even though they are generated workflow logs and should stay out of the reusable gym repository.
- **Minor:** The train/test split is lightweight. It uses different deterministic samples for baselines, but learned-method scores are merged from aggregate JSON rather than re-running method inference separately for a hidden split.
- **Cosmetic:** `README.md` and `manifest.json` remain dirty harness artifacts in this environment. They are bind-mounted special files and are not part of the gym content changed by this verification.

## Fixes Applied

- Removed tracked `jobs/` and `trajectory/` artifacts from the git index while leaving the physical ignored files in place for the current harness.
- Confirmed `scripts/download.sh` is self-contained for this synthetic-data gym and contains no `shared/` references or unverified URLs.
- Confirmed committed `method/`, `eval/`, `baseline/`, and `scripts/` code contains no `shared/` path dependencies.
- Confirmed `eval/` and `data/` are independent from `method/`; `python validate.py --compare` reports import-separation checks as passing.
- Smoke-tested `scripts/evaluate.sh` standalone with a temporary output path; it completed successfully and wrote scores.
- Kept the milestone at `majority` because the workspace reproduces the core claim and several secondary experiments, but not the full paper.

## Final Judgment

The workspace is usable as a research gym with clear limitations. Improve-mode agents can run the packaged official-method reproduction and compare against the reproduced score contract. From-scratch agents can use the method-agnostic problem, data, and evaluation surface without depending on `method/`. The benchmark should be understood as a majority reproduction of the paper's accessible scored experiments, not a full reproduction of every reported analysis.

- Milestone: majority
- Ready for gym use: partial
- Confidence: medium
- Key limitation: The score contract omits several paper result families and some secondary ablation/depth numbers are far from the paper's plotted values.
