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

### [2026-04-09] - method_runs (updating)
- Previous GPU training job (6724ad43-25c) ran on CPU due to `--containall --cleanenv` stripping CUDA env vars
- Training reached step 47k/100k, batch MSE ~0.01, eval MSE best ~0.16 at step 10k
- Checkpoints saved at steps 10k, 20k, 30k, 40k
- Fixed: added `_is_gpu_node()` check and `CUDA_VISIBLE_DEVICES`/`LD_LIBRARY_PATH` override in run.sh
- Added `--resume_from` checkpoint feature to train.py
- Fixed checkpoint naming to use actual step number
- Submitting GPU training job for 100k steps

### [2026-04-09] - core_claim
- Critical bugs fixed: y_cf in sequence, GPT-2 pre-norm architecture
- GPU training submitted (no checkpoints found, may have failed)

### [2026-04-05] - method_runs
- Training pipeline (method/train.py) and evaluation pipeline (eval/evaluate.py) both work end-to-end
- 10-step CPU smoke test: 1.25M param GPT-2 (6-layer, 4-head, d_model=128)
