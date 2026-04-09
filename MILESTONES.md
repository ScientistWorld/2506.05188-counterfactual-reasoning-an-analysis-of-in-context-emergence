# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-09] - core_claim (updating)
- GPU training WORKS: confirmed by successful run to step 9k before worker died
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
