# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-09 17:55] - none
- Audited the inherited workspace against the paper and the original code release.
- Found a critical target-leak bug: the model was trained and evaluated by reading the teacher-forced `y^CF` token directly, so the saved checkpoints and recorded scores do not validate the paper’s claim.
- Repaired the model/evaluation path to predict `y^CF` from the `x^CF` position, matching the original repo’s autoregressive setup, and reset the milestone until corrected runs complete.
- Replaced hardcoded score baselines with evaluation-side sampled variance and OLS baselines before submitting the repair run.

### [2026-04-11 00:00] - none
- Audited the repaired linear-regression path against the upstream code release and confirmed the generator still matches the paper’s additive counterfactual SCM with reused factual noise.
- Found stale helper scripts that would have invalidated later results by forcing `z = 14`, setting `CUDA_VISIBLE_DEVICES`, and reinserting hardcoded score values.
- Cleaned those scripts so future ablation and extension runs evaluate the same random-`z` task and rebuild `scoring/scores.json` only from actual evaluation outputs.

### [2026-04-11 01:45] - none
- Reconciled the active scoring target with the repaired submission plan by switching the next job to a consistent 8-layer/1-head standard-vs-attention-only-vs-MLP suite.
- Updated the reproduction and helper scripts so they point at the corrected checkpoint names and no longer rely on stale fixed-`z` checkpoint evaluation paths.

## Stop Justification

Further progress depends on running the corrected implementation on a compute node. No milestone above `none` is justified until the repaired training and evaluation path completes successfully.
