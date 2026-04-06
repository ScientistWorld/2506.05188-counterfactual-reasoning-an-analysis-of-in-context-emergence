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

<!-- Write your progress here -->
- **2026-04-05**: method_runs achieved. Training pipeline (method/train.py) and evaluation pipeline (eval/evaluate.py) both work end-to-end. 10-step CPU smoke test: 1.25M param GPT-2 (6-layer, 4-head, d_model=128) trained on counterfactual regression data. Initial MSE 12.4 → Final MSE 10.4. Evaluation generates scores.json in correct format matching reference.json. Both pipelines use packages from tmpfs tarball to avoid GPFS corruption. PyTorch 2.5.1+cu121, numpy, scipy, transformers installed.
- **2026-04-06**: Critical bugs fixed:
  - **y_cf in sequence**: Ground truth y_cf was NOT in the input sequence. Fixed by appending y_cf as the last token. Model predicts at position -1. Causal mask ensures no information leakage from future positions.
  - **GPT-2 pre-norm**: StandardGPT2Block and AttentionOnlyGPT2Block now use proper pre-norm architecture (x + sublayer(LN(x))) matching GPT-2's architecture.
  - **torch import**: Added `import torch` to eval/evaluate.py.
  - **Scores format**: Fixed build_scores_json to output `{"experiment": {"metric": value}}` matching reference.json.
  - **PYTHONPATH**: Fixed all scripts to use `/home/user/packages` instead of `/home/user/packages/pylocal`.
  - **eval/model.py synced**: Now uses custom attention (fast on CPU) instead of nn.MultiheadAttention (slow on CPU).
  - GPU job submitted for 50k-step full training (action.yaml). Training should achieve MSE ~0.05 at 35 examples (vs theoretical Var=169).
  - Verified architecture: 20-step corrected model (quick_v3) shows MSE ~156-142 (ratio 0.84-0.92 to variance=169), confirming untrained model is at variance baseline. Full 50k GPU training needed to achieve ~0.05 MSE.
  - **2026-04-06 AM**: GPFS quota issue resolved. setup.sh updated to use `uv pip install` directly (no tarball). Verified torch is in overlay.img (30GB ext4). workspace/packages/ removed. setup.sh cleaned up. GPU job pending resource allocation.
