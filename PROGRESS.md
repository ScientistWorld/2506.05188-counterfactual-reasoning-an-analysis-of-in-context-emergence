# Progress

## What Works

- Paper fully analyzed: "Counterfactual reasoning: an analysis of in-context emergence" (Miller et al. 2025)
- Paper's code cloned from https://github.com/mrtzmllr/iccr into method/iccr/
- All briefing documents written (problem.md, evaluation.md, method.md, overview.md)
- scoring/reference.json written with paper's reported numbers
- scoring/TARGETS.md, DIRECTION.md, CONSTRAINTS.md written
- Self-contained method implementation written:
  - method/dataset.py: CounterfactualDataGenerator for synthetic data (z-index clamping fixed)
  - method/model.py: GPT-2 Transformer (standard, AO, MLP variants) with pre-norm architecture
  - method/train.py: Training script with curriculum learning
- eval/ evaluation module written (independent from method/):
  - eval/dataset.py: Same as method/dataset.py (copied and synced)
  - eval/model.py: Same as method/model.py (copied and synced)
  - eval/evaluate.py: Standalone evaluation script with correct scores.json format
- All shell scripts written and tested (run.sh, method.sh, evaluate.sh, baseline.sh, reproduce.sh, download.sh)
- Environment configured (container.def + setup.sh with tmpfs package extraction)

## Critical Fixes Applied

- **y_cf in sequence**: Ground truth y_cf was NOT in the input sequence (was returned separately). Fixed by appending y_cf as the last token in sample_sequence. Model predicts at position -1 with causal masking.
- **GPT-2 pre-norm**: StandardGPT2Block and AttentionOnlyGPT2Block now use proper pre-norm architecture (x + sublayer(LN(x))) matching GPT-2's architecture.
- **torch import**: Added `import torch` to eval/evaluate.py (was missing).
- **Scores format**: Fixed build_scores_json to output `{"experiment": {"metric": value}}` format.
- **PYTHONPATH**: Fixed all scripts to use `/home/user/packages` instead of `/home/user/packages/pylocal`.
- **eval/model.py**: Synced with corrected method/model.py, uses custom attention (fast on CPU) instead of nn.MultiheadAttention.

## Results

- method_runs achieved: Training and evaluation pipelines work end-to-end
  - 10-step CPU smoke test: GPT-2 (6-layer, 4-head, d_model=128) MSE 12.4→10.4
  - 20-step CPU test (corrected architecture): Training works, eval MSE ~120-160
  - GPU training job submitted (action.yaml): 50k steps, 6-layer GPT-2, full training

## GPU Training Status

- **Job submitted**: action.yaml configured for GPU training
- **Config**: 6-layer, 4-head, d_model=128, 50k steps, batch 64, lr 0.0001, AdamW
- **Goal**: MSE ~0.05 at 35 examples (vs theoretical variance 169)
- **Milestone**: core_claim

## Remaining

- Wait for GPU training to complete
- Evaluate and compare to paper's numbers
- Run baseline experiments (MLP-only, AO Transformer)
- Validate core_claim milestone

## Deviations from Paper

- Model: GPT-2 with 6 layers, 4 heads, 128 dim (smaller than paper's 12 layers, 8 heads, 256 dim)
- Training: 50k steps (same as paper), curriculum learning (n_points 2→50)
- Data: Same synthetic setup as paper (linear regression SCM with θ ~ U([-6,6]^5), β|θ ~ N(θ,I))
- z-index: Fixed z=14 (paper uses this for some experiments)
