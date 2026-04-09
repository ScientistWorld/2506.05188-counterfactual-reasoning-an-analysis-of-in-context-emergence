# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-09] - core_claim (updating)
- GPU training bug found: train.py had structural issue where code below _is_gpu_node()
  definition was orphaned, causing main() to be undefined. train.py would crash
  immediately on import, hence training never ran in previous GPU jobs.
- Rewrote train.py with clean structure: all functions properly defined before main()
- Added is_gpu_node() helper and proper CUDA device detection
- Added SPS (steps/sec) logging to monitor training throughput
- Added "Starting training loop" log message for clear visibility
- Removed resume_from logic — training from scratch on GPU
- GPU jobs 6b8851db-f3b and c14ae4ff-b01 only evaluated 40k-step CPU checkpoint (MSE=0.50)
- Submitted fresh 100k GPU training job (no resume)
- Target: MSE < 0.1 at n=35 (paper: 0.05, variance: 169)

### [2026-04-09] - core_claim
- Critical bugs fixed: y_cf in sequence, GPT-2 pre-norm architecture
- GPU training submitted (no checkpoints found, may have failed)

### [2026-04-05] - method_runs
- Training pipeline (method/train.py) and evaluation pipeline (eval/evaluate.py) both work end-to-end
- 10-step CPU smoke test: 1.25M param GPT-2 (6-layer, 4-head, d_model=128)
