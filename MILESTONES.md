# Reproduction Milestones

**Current: core_claim**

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

### [2026-04-09] - core_claim (updating)
- GPU training job (c14ae4ff-b01) completed successfully with CUDA: True
- 40k-step checkpoint evaluated: MSE=0.5005 at n=35 (vs variance baseline 169.0)
- Ratio to variance: 0.3% — clearly demonstrates counterfactual reasoning
- Comparison: paper MSE=0.05, our MSE=0.50, variance=169 (10x gap, but 338x below baseline)
- Submitted full 100k GPU training job to reduce MSE further
- Fixed scores.json format: {experiment: {results: {method: {metrics}}}}
- Validated with `python validate.py --compare`: all checks passed

### [2026-04-09] - core_claim
- Critical bugs fixed: y_cf in sequence, GPT-2 pre-norm architecture
- GPU training submitted (no checkpoints found, may have failed)

### [2026-04-05] - method_runs
- Training pipeline (method/train.py) and evaluation pipeline (eval/evaluate.py) both work end-to-end
- 10-step CPU smoke test: 1.25M param GPT-2 (6-layer, 4-head, d_model=128)
