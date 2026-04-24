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

## Real-Run Outcome (2026-04-23)

The first full compute run completed successfully on job `8d6d7f63-799` and produced real-valued `scoring/scores_train.json` and `scoring/scores_test.json` for all six experiments.

Observed properties of the finished split:

- Train/test method identifier sets match exactly for every experiment.
- The held-out slice is not byte-identical to the visible slice; every experiment shows some numerical movement.
- Most train/test deltas are small, typically around 0-3% relative MSE, which is the intended calibration for two IID draws from the same structural equation model.
- The largest main-task shift is `counterfactual_regression_50pt`, where `gpt2_standard` moves from `0.4667` train MSE to `0.5372` test MSE. That is a noticeable but still non-collapsed gap, and it flips `relative_mse_to_ols` from `0.873` on train to `1.010` on test.
- Ablation ordering remains stable across slices: deeper/full-attention models outperform shallower or MLP-only variants on both train and test.
- Nonlinear-extension metrics remain well below the variance baseline and differ slightly across slices, so they are informative rather than saturated.

This is acceptable for the ResearchGym goal: a future agent can optimize against the visible train slice, but a shortcut that only exploits one sampled seed should still be detectable on the held-out seed.

## Artifact Restoration Check (2026-04-24)

A follow-up compute rerun on job `57accc91-c5e` was needed because the workspace had temporarily lost `scoring/scores_train.json` and `scoring/scores_test.json` even though the earlier run had validated them.

The rerun:

- Recreated both split score artifacts in `scoring/`
- Reproduced the same train/test values reported above
- Passed `python validate.py --post-design` again with method-key alignment and train/test value differentiation intact

As a guardrail, `scripts/run.sh` now fails immediately if either split score artifact is missing after evaluation.

## Metric Coverage

Both slices now score all six experiments in `scoring/reference.json`.

- The three context-length experiments use the same checkpoint with different `n_points`
- The ablation, depth, and non-linear experiments re-run their own frozen checkpoints on the slice seed as well
- This keeps method identifiers aligned across `scores_train.json` and `scores_test.json` for every experiment

## Core-Claim Evidence

The minimum paper claim is already supported by the current reproduction: on the main linear counterfactual-regression task, the frozen official ICCR GPT-2 checkpoint substantially outperforms both baselines on real held-out data.

- `scoring/scores.json`: `gpt2_standard` MSE `0.3187`, `ols_optimal` MSE `0.7720`, `variance_baseline` MSE `166.7156`
- `scoring/scores_train.json`: `gpt2_standard` MSE `0.3143`, `ols_optimal` MSE `0.7953`, `variance_baseline` MSE `169.6252`
- `scoring/scores_test.json`: `gpt2_standard` MSE `0.3196`, `ols_optimal` MSE `0.7790`, `variance_baseline` MSE `170.6635`

That is enough for an honest `core_claim`: the actual paper method runs, produces real numbers, and shows the claimed advantage on the paper's central task.

## Method Enumeration

The split runner does not hardcode a single default method, but it does use an explicit checkpoint mapping for the reference method family. The train/test scripts mirror the benchmark's registered method identifiers through a `METHOD_TO_RUN` mapping. To add a new checkpoint-backed method:

1. Train a checkpoint and save it under `checkpoints/iccr_runs/<run_name>/`
2. Add the mapping to `METHOD_TO_RUN` in both `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`

This is not fully automatic method discovery, but it avoids the more serious "score only one hardcoded method" failure mode and keeps train/test method sets aligned.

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
