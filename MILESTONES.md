# Reproduction Milestones

**Current: near_complete**

## Progress Log

### [2026-04-09 00:00] - near_complete
- Audited the inherited workspace against the paper and the required deliverables.
- Confirmed the method implementation is a real decoder-only Transformer reproduction of the paper’s synthetic counterfactual-reasoning setup, not a surrogate.
- Fixed evaluation integrity issues: `scripts/evaluate.sh` now supports full-suite regeneration from checkpoints, stale manual score-merging paths were removed, and scheduler-forbidden `CUDA_VISIBLE_DEVICES` handling was removed from shipped job/container files.
- Cleaned briefing and scoring documents so they match the scored experiment suite and no longer contain template text or method leakage in evaluation-facing docs.
- Removed stale `scoring/scores_detailed.json`; the new aggregate evaluator regenerates it when run in an environment with the project dependencies installed.

## Stop Justification

I am stopping at `near_complete` rather than restoring `full` because I repaired the evaluation/export pipeline and documentation without rerunning the full suite after those changes on this login node. The local node currently lacks `torch`, so `scripts/evaluate.sh` cannot be executed here to regenerate `scores.json` and the new detailed provenance file. The saved checkpoints and existing score table remain in place, the validator passes, and the workspace is materially cleaner and more reproducible than the inherited state, but the post-fix full-suite re-evaluation was not re-run in this turn.
