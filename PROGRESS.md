# Progress

## What Works

- Paper fully analyzed: "Counterfactual reasoning: an analysis of in-context emergence" (Miller et al. 2025)
- Paper's code cloned from https://github.com/mrtzmllr/iccr into method/iccr/
- Self-contained method implementation in method/:
  - method/dataset.py: CounterfactualDataGenerator for synthetic data
  - method/model.py: GPT-2 Transformer (standard, AO, MLP variants) with pre-norm architecture
  - method/train.py: Training script with curriculum learning
- eval/ evaluation module (independent from method/):
  - eval/dataset.py: Same as method/dataset.py (copied and synced)
  - eval/model.py: Same as method/model.py (copied and synced)
  - eval/evaluate.py: Standalone evaluation script with scores.json output
- All shell scripts: run.sh, method.sh, evaluate.sh, baseline.sh, reproduce.sh, download.sh
- Environment: container.def + setup.sh with uv pip install
- scoring/reference.json: Validated structure with 4 experiments, 17 methods
- All scripts cleaned up to remove obsolete tarball references

## Critical Fixes Applied (from prior sessions)

- **y_cf in sequence**: Ground truth y_cf appended as the last token in sample_sequence. Model predicts at position -1 with causal masking.
- **GPT-2 pre-norm**: StandardGPT2Block and AttentionOnlyGPT2Block use proper pre-norm architecture (x + sublayer(LN(x))) matching GPT-2's architecture.
- **Scores format**: Fixed build_scores_json to output `{"experiment": {"metric": value}}` matching reference.json.
- **PYTHONPATH**: Fixed all scripts to not reference `/home/user/packages/pylocal`.

## GPU Training Status

- **Job submitted**: action.yaml configured for GPU training
- **Config**: 6-layer, 4-head, d_model=128, 100k steps, batch 64, lr 0.0001, AdamW
- **Goal**: MSE ~0.05 at 35 examples (vs theoretical variance 169)
- **Target milestone**: core_claim

## Remaining

- Wait for GPU training to complete
- Evaluate and compare to paper's numbers
- Run baseline experiments (MLP-only, AO Transformer)
- Validate core_claim milestone
- Expand to additional experiments (attention ablation, depth comparison, nonlinear)

## Deviations from Paper

- Model: GPT-2 with 6 layers, 4 heads, 128 dim (smaller than paper's 12 layers, 8 heads, 256 dim)
- Training: 100k steps (vs paper's 50k) to compensate for smaller model
- Data: Same synthetic setup as paper (linear regression SCM with θ ~ U([-6,6]^5), β|θ ~ N(θ,I))
- z-index: Fixed z=14 (same as paper's fixed-z experiments)
