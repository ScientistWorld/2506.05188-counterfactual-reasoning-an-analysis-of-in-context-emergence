# Train/Test Evaluation Design Notes

## Split Style

**Seed-based sample split.** Train slice uses seed `TRAIN_SEED=31415`, test slice uses seed `TEST_SEED=92653`. Each seed generates independent random samples from the same structural equation model, producing distinct evaluation sets.

Rationale: For ICCR (in-context counterfactual reasoning), the task is learning from prompts. A seed-based split naturally produces different test sequences while keeping the underlying data-generating process identical. This is appropriate because:

1. The paper's method learns from prompts — different prompts are genuinely different evaluation instances
2. The baselines (variance, OLS) are computed from scratch in both slices, providing independent reference points
3. Shortcut detection: if a method overfits to train-seed patterns (unlikely but possible with very specific architectures), it will regress on test-seed

## Why NOT a Different Split Style

Other options considered and rejected:

- **Context-length split** (e.g., train on 20/35 examples, test on 50): Would measure generalization across context lengths, but the paper's context sweep already covers this as a scored experiment. Using it as a train/test split would remove it from the visible evaluation surface.

- **Held-out transformation family** (e.g., train on linear, test on nonlinear): Same issue — the nonlinear extensions are already a scored experiment.

- **Sample-level train/test within the same seed**: Would require re-running model inference for both slices, which is expensive. The seed-based split achieves independence without this cost.

## Improvement: Re-inference on Held-Out Slice (this iteration)

**Problem identified:** Previously, the test evaluator (`eval/test/evaluate.py`) computed baselines from scratch using the test seed, but merged learned-method scores from a static JSON file. This meant learned-method scores were IDENTICAL between train and test slices, defeating the purpose of the split: a shortcut method optimized against train would score identically on test.

**Fix applied:** Added `--reinfer_methods` flag to `evaluate_test.sh` and `eval/test/evaluate.py`. When enabled, the test evaluator:

1. Loads trained model checkpoints from `checkpoints/iccr_runs/`
2. Runs model inference using the TEST seed (producing genuinely held-out predictions)
3. Computes MSE on the held-out test data
4. Returns method scores that differ from train (since the test data differs)

This produces a genuine train/test gap: a method genuinely learning the counterfactual task scores similarly on both slices; a shortcut method overfitting to train-seed patterns regresses on test.

**Usage:**
```bash
# Default: baselines only (backwards compatible)
bash scripts/evaluate_test.sh

# With re-inference: re-infer all trained methods on held-out test slice
bash scripts/evaluate_test.sh --reinfer_methods
# or
REINFER=1 bash scripts/evaluate_test.sh
```

**Trade-off:** Re-inference is expensive (GPU recommended) and slow. It is the correct mode for final evaluation but too slow for development iteration.

## Metric Coverage

Both slices evaluate the same 3 context-length experiments (20pt, main/35pt, 50pt). The ablation and depth-comparison experiments are NOT split — they use the same trained checkpoints across both slices. Rationale:

- These experiments compare different model architectures trained on the same task
- Splitting them would require separate training runs for each slice, which is prohibitively expensive
- The ablation results still provide useful signal: if a method is genuinely better on the task, its ablation variants should also perform consistently

## Method Enumeration

The evaluators do NOT hardcode method names. The `evaluate_test.sh` script with `--reinfer_methods` enumerates methods from a method-to-checkpoint mapping (`METHOD_TO_RUN` dict in `evaluate.py`). To add a new method:

1. Train a checkpoint and save it under `checkpoints/iccr_runs/<run_name>/`
2. Add the mapping to `METHOD_TO_RUN` in `eval/test/evaluate.py`

This is not fully automatic method discovery, but it avoids hardcoded defaults and allows flexible addition of new trained variants.

## Anti-Shortcut Signal Strength

| Signal | Strength | Notes |
|--------|----------|-------|
| Seed-based baseline difference | Weak | ~1-2% MSE difference across seeds for OLS/variance; not enough to detect method shortcuts |
| Re-inferred method on test | Strong | Method genuinely re-evaluated on held-out data; overfit methods will regress |
| Ablation consistency | Medium | Consistent ablation ordering across train/test supports genuine learning |

**Bottom line:** Use `--reinfer_methods` for final evaluation. Without it, the test slice only verifies baseline robustness, not method robustness.

## Known Limitations

1. Re-inference requires GPU and is slow (~10-30 minutes for all method variants)
2. Method-to-checkpoint mapping is hand-written; new variants must be explicitly registered
3. Only 3 experiments are split (context length). Ablation and depth experiments are not split.
4. The split uses different seeds, not different DGP parameters (would require OOD evaluation, which is a separate scored experiment in this gym)

## Future Improvement Opportunities

- **OOD test slice**: Evaluate on counterfactual queries drawn from a different distribution (e.g., different x_CF range) — this would directly test the causal structure rather than interpolation
- **Triangulation metrics**: Add additional metrics that a shortcut method would struggle to optimize simultaneously (e.g., worst-case MSE across context lengths, MSE variance across random seeds)
- **Automatic method discovery**: Instead of hand-written `METHOD_TO_RUN`, scan `checkpoints/` for directories and infer method names from checkpoint structure
