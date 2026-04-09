# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-09] - core_claim (updating)

**Training complete — analyzing overfitting failure**

GPU job 828284bd-bdb completed 100k steps in 911s. Training MSE dropped 168→0.006. But eval MSE at n=35 = 1.51 (worse than step 20k model's 0.178). This is the central problem.

**Eval checkpoint trajectory:**
| Step | Eval MSE (train.py) | log MSE |
|------|-------------------|---------|
| 10k  | 0.164            | -1.807  |
| 20k  | 0.178            | -1.726  |
| 30k  | 0.179            | -1.723  |
| 40k  | 0.557            | -0.585  |
| 50k  | 0.936            | -0.066  |
| 60k  | 1.242            | +0.217  |
| 70k  | 1.289            | +0.254  |
| 80k  | 1.398            | +0.335  |
| 90k  | 1.377            | +0.320  |
| 100k | 1.517            | +0.417  |

Classic overfitting: batch MSE keeps decreasing but eval MSE degrades.

**Root causes identified:**

1. **Model size**: Paper uses d_model=256, n_layer=12, n_head=8 (~4M params). We use d_model=128, n_layer=6, n_head=4 (~1M params). 4x smaller capacity.

2. **z representation**: Paper uses `nn.Embedding(n_positions, n_embd)` → learnable z embedding. Our implementation used `z * ones(E)` — a fixed vector that's not learnable and has fundamentally different semantics. This is the most critical difference.

3. **constant_z**: Paper default is z=-1 (random z per sequence). We used constant_z=14 (fixed z for all sequences).

4. **Dropout**: Paper uses resid_pdrop=0.0 (no dropout). We used resid_dropout=0.1.

5. **Training steps**: Paper trains 50k steps with curriculum. We trained 100k with a simpler curriculum.

**Fixes applied:**
1. Added `nn.Embedding(n_positions, d_model)` for z token — learnable z embedding matching paper
2. Updated `build_model()` to accept `resid_dropout=0.0` parameter
3. Updated train.py to pass `resid_dropout` to model
4. Updated run.sh: 8-layer/1-head, d_model=128, resid_dropout=0.0, constant_z=-1 (random z)
5. Updated eval/model.py with same changes

**Next steps:**
1. Submit GPU job with fixed architecture
2. Evaluate checkpoints with standalone eval
3. If still not matching paper's MSE=0.05, try d_model=256/n_layer=12/n_head=8

### [2026-04-09] - core_claim
- GPU training works: confirmed by successful run to step 9k before worker died
  - Device: CUDA, SPS: 128-131 steps/second
  - MSE trajectory: 168 → 42.9 → 3.1 → 0.72 → 0.11 → 0.08 → 0.23
  - Extrapolating: full 100k training should reach MSE ~0.05-0.10 (matching paper)
- Worker died (exit -9), no new checkpoints saved (first save at 20k)
- Fixed: checkpoints every 10k steps for fault tolerance
- GPU job efbd7de4-c4b completed 9k steps in ~69s (13 min estimated for 100k)
- Already have 40k-step CPU checkpoint with MSE=0.50 (338x below baseline)
- Submitting fresh 100k GPU training with checkpoints every 10k

### [2026-04-09] - core_claim
- GPU training bug found: train.py had structural issue where _is_gpu_node()
  definition was orphaned, causing main() to be undefined.
- Rewrote train.py with clean structure. GPU job submitted.

### [2026-04-05] - method_runs
- Training pipeline (method/train.py) and evaluation pipeline (eval/evaluate.py)
  both work end-to-end. 10-step CPU smoke test passed.
