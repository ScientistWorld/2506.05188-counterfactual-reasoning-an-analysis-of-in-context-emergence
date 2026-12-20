# Verification Report

## Hardening iteration (2026-12-20)

This supersedes the evaluation description below. The earlier
"score-merging" evaluators never scored a method: every graded run produced
the same file. The current evaluator scores submitted weights in eval-owned
code on a secret-seeded hidden test. `HARDENING.md` gives the before / after
numbers for the reference, the better and weaker variants, and the shortcuts.
`python validate.py`, `--post-design` and `--post-reproducer` all pass.


## Initial Assessment

The workspace started at a defensible `core_claim` milestone. The main linear counterfactual-regression result is present, structurally valid, and produced by the paper's released ICCR method rather than a surrogate. The benchmark split artifacts (`eval/train`, `eval/test`, `scores_train.json`, `scores_test.json`) already existed and were wired through method-agnostic evaluators.

The main issue was documentation hygiene: the top-level progress records still contained stale historical claims such as `majority` and `full`, which no longer matched the current conservative milestone.

## Issues Found

- Minor: `PROGRESS.md` and the prior verification report contained superseded milestone claims that could mislead future scientist agents about the current state of the gym.
- Minor: `scripts/run.sh` and `action.yaml` were still set up for a previously submitted SDE smoke job, which is not the right final state for a completed verification turn.

No critical structural issue was found in the current gym surface:

- `eval/` is independent from `method/`
- no committed `shared/` paths appear in `method/`, `eval/`, `baseline/`, or `scripts/`
- `scripts/download.sh` is self-contained and correctly states that no external downloads are required for the shipped benchmark
- train/test score files use matching experiment and method keys
- no scored metric measures deviation from the paper's published numbers

## Fixes Applied

- Rewrote `PROGRESS.md` into a concise, current-state summary that reflects the actual verified milestone and documented limitations.
- Replaced the stale `VERIFICATION.md` with this final report.
- Added a fresh `core_claim` verification entry to `MILESTONES.md`.
- Updated `action.yaml` to the final `done` state for this verification turn.

## Final Judgment

This workspace is ready to serve as a gym at the `core_claim` level. From-scratch mode is viable because the problem definition, evaluation code, data generator, and scoring documents are method-agnostic. Improve mode is also viable because the official method path, baselines, and score contract are present and the split evaluators remain generic.

The main limitation is scope, not correctness: the gym's strongest reproduced evidence is the main linear counterfactual-regression claim. Several secondary scored families, especially attention/depth ablations, are directionally sensible but still numerically far from the paper references, so they should be treated as exploratory baselines rather than paper-faithful secondary reproductions.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: Secondary ablation and depth scores remain far from the paper references, so only the main core claim is strongly reproduced.
