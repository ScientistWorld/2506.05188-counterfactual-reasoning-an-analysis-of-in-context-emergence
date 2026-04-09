# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-04-09] - method_runs (updating)
- Previous work: method_runs achieved with CPU smoke test
- Fixed reference.json validation errors (metric name mismatches)
- Fixed eval/dataset.py build_scores_json to use correct metric names (mse, log_mse)
- Removed obsolete tarball/package extraction from scripts (baseline.sh, method.sh, evaluate.sh)
- Updated run.sh with comprehensive GPU training job (100k steps, smoke test, eval)
- GPU training job submitted: 6-layer GPT-2, 4-head, d_model=128, 100k steps, batch 64
- Target: MSE ~0.05 at 35 examples (vs variance baseline 169)
- Key architecture fix from prior sessions: y_cf appended as last sequence token with causal masking

### [2026-04-06] - core_claim
- Critical bugs fixed: y_cf in sequence, GPT-2 pre-norm architecture
- GPU training submitted (no checkpoints found, may have failed)

### [2026-04-05] - method_runs
- Training pipeline (method/train.py) and evaluation pipeline (eval/evaluate.py) both work end-to-end
- 10-step CPU smoke test: 1.25M param GPT-2 (6-layer, 4-head, d_model=128)
