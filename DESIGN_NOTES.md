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

## Improvement: Full Train/Test Re-Inference (this iteration)

**Problem identified:** Previously, `scripts/run.sh` built both split score files by copying learned-method numbers out of `scoring/scores.json`. That meant the visible train slice was not produced by a real evaluation run, and the held-out slice only differed in its baselines unless a separate re-inference flag was wired in correctly.

**Fix applied:** `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` now both:

1. Enumerate the benchmark's registered checkpoint-backed methods under `checkpoints/iccr_runs/`
2. Re-run those frozen checkpoints on the slice's own sampler seed
3. Write method-only numeric JSONs under `tmp/`
4. Invoke the slice-local evaluator in `eval/train/` or `eval/test/` to merge those method scores with slice-specific baselines

This makes both `scores_train.json` and `scores_test.json` real outputs of checkpoint evaluation, not copied paper values.

**Seed handling:** The scripts now pass distinct sampler seeds into the ICCR data generator itself, so train and test differ at the actual prompt-generation level rather than only in post-hoc baseline computation.

**Usage:**
```bash
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
```

`scripts/run.sh` now executes exactly those two commands, then runs `validate.py --post-design`.

## Metric Coverage

Both slices now score all six experiments in `scoring/reference.json`.

- The three context-length experiments use the same checkpoint with different `n_points`
- The ablation, depth, and non-linear experiments re-run their own frozen checkpoints on the slice seed as well
- This keeps method identifiers aligned across `scores_train.json` and `scores_test.json` for every experiment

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

**Bottom line:** The default train/test scripts now perform the correct full split evaluation. There is no separate re-inference mode to remember to enable.

## Known Limitations

1. Full checkpoint re-inference requires GPU and is slow
2. Method-to-checkpoint mapping is still hand-written; new variants must be explicitly registered
3. The split still uses different seeds, not different DGP parameters (OOD remains a separate evaluation target)

## Future Improvement Opportunities

- **OOD test slice**: Evaluate on counterfactual queries drawn from a different distribution (e.g., different x_CF range) — this would directly test the causal structure rather than interpolation
- **Triangulation metrics**: Add additional metrics that a shortcut method would struggle to optimize simultaneously (e.g., worst-case MSE across context lengths, MSE variance across random seeds)
- **Automatic method discovery**: Instead of hand-written `METHOD_TO_RUN`, scan `checkpoints/` for directories and infer method names from checkpoint structure
