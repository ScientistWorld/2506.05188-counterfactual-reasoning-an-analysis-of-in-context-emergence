# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-09 17:55] - none
- Audited the inherited workspace against the paper and the original code release.
- Found a critical target-leak bug: the model was trained and evaluated by reading the teacher-forced `y^CF` token directly, so the saved checkpoints and recorded scores do not validate the paper’s claim.
- Repaired the model/evaluation path to predict `y^CF` from the `x^CF` position, matching the original repo’s autoregressive setup, and reset the milestone until corrected runs complete.
- Replaced hardcoded score baselines with evaluation-side sampled variance and OLS baselines before submitting the repair run.

## Stop Justification

Further progress depends on running the corrected implementation on a compute node. No milestone above `none` is justified until the repaired training and evaluation path completes successfully.
