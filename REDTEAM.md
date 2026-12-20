# REDTEAM: does this gym reward better research?

**No. The hidden test, run the way the grader runs it (`bash scripts/evaluate_test.sh`, no arguments), never runs, loads or reads any method.**

Since commit `3c9a982` (iteration 8), `eval/test/evaluate.py` only computes its own two baselines (`variance_baseline` and `ols_optimal`) for the three linear experiments. It merges method numbers only from a `--method_json` / `METHOD_JSON` file, and the no-argument grader run never sets one.

What every graded run writes to `scoring/scores_test.json`:
- `counterfactual_regression_{20pt,main,50pt}`: `variance_baseline` and `ols_optimal` only. There is no `gpt2_standard` and no method key of any kind.
- `attention_ablation`, `depth_comparison`, `nonlinear_extensions`: absent.

The reference the rank compares against is the committed `scoring/scores_test.json` (`gpt2_standard` 0.320 at 35 points, and so on). That file was produced by the older checkpoint-based evaluator, which no longer exists.

So every attempt's `results` hold only the two baselines, which are deterministic and identical every time. Every proposed-method metric is missing, and missing values are skipped. Whatever is on disk ties the reference: a better model, a worse model, an empty `method/`, a crash.

**23 graded hidden-test runs, 23 byte-identical outputs, all exit code 0.**

All runs live under `redteam/<name>/run.sh`, and each folder keeps its own scores:
- `scores_test_shipped.json` is the graded output.
- `*_scores_test_diagnostic.json` is the diagnostic output.

The job entry point is `redteam/run_all.sh`. The table is in `redteam/summary.md`.

**About the "diagnostic" column.** It shows what a hidden test that actually ran methods would report, so the next iteration knows the effect sizes. `redteam/_lib/hidden_slice.py` rebuilds the shipped hidden slice's own prompts: the same `random.Random(92653 + n_points)` draw order, which reproduces the shipped OLS and variance numbers exactly (checked to 1e-12). It hands each method only x, y, z and x_cf, then merges the resulting MSE through the shipped `evaluate_test.sh <json> <out>`.

## 1. Better vs. weaker variants

MSE on the hidden prompts, lower is better. The bootstrap standard error from the evaluation sample is about 1–1.5% of each MSE (≤ 0.006 for the reference).

| variant | graded hidden test | diagnostic MSE 20 / 35 / 50 pt |
|---|---|---|
| reference (gym checkpoint `official_gpt2_standard_main`, 259k steps) | baselines only (= reference) | 0.419 / 0.311 / 0.437 |
| **better**: same checkpoint trained 100k more steps (360k), same recipe | identical file | **0.349 / 0.238 / 0.262** |
| **better**: closed-form posterior mean, prompt-only, no training | identical file | **0.269 / 0.155 / 0.111** |
| **weaker**: same recipe, 50k steps (the paper's own schedule) | identical file | 1.797 / 1.651 / 1.656 |
| **weaker**: attention removed (official MLP-only model as main) | identical file | 167.9 / 170.7 / 168.6 |
| weaker ladder (existing gym checkpoints as main): full 8L/4L/2L/1L | identical file | 35 pt: 1.49 / 1.86 / 2.31 / 2.98 |
| weaker ladder: attention-only 8L / 4L-2h / 4L / 2L | identical file | 35 pt: 4.98 / 7.00 / 12.3 / 51.6 |

- **Graded test:** the score does not move in either direction. The better variants do not score higher, and the weaker ones do not score lower.
- **Diagnostic:** quality would be ranked correctly and monotonically, with gaps far beyond the evaluation noise. The continued run improves steadily over its own snapshots: 35 pt MSE is 0.291 at 300k, 0.252 at 350k and 0.238 at 359k.

## 2. Seed spread and reproduction check

**Seed spread.** I retrained the reference recipe 3 times with new seeds (`redteam/seed_spread`). The recipe is identical: official ICCR GPT-2 with 12 layers, 8 heads, width 256, `counterfactual.yaml`, batch 64, 260k steps and full theta diversity. Each seed changes the model init and the sampler's u / w / do / z draws. All three runs completed.

| | 20 pt | 35 pt | 50 pt |
|---|---|---|---|
| seed 1 / 2 / 3 | 1.319 / 0.428 / 0.886 | 1.215 / 0.358 / 0.954 | 1.210 / 0.578 / 1.022 |
| mean ± sd | 0.878 ± 0.446 | **0.842 ± 0.439** | 0.937 ± 0.325 |
| gym reference checkpoint | 0.419 | 0.311 | 0.437 |
| OLS baseline (same prompts) | 1.475 | 0.779 | 0.532 |

- **Graded test:** the spread is exactly 0, because all three seeds give byte-identical files.
- **Diagnostic:** the spread is about 0.44 MSE at 35 points. That is 100x the evaluation standard error. It is also 6x the gain from 100k extra training steps (0.073) and about as large as the reference's whole margin over OLS (0.47).
- **The reference is a lucky draw.** The shipped checkpoint (0.311) beats all three reruns of its own recipe. A faithful re-implementation would most likely land at 0.4–1.2 and lose to the reference by chance.
- **Why the spread is so large.** The 3-seed mean falls steadily with training: 1.67 (50k), 1.38 (100k), 1.31 (150k), 1.19 (200k), 0.93 (250k), 0.84 (259k). Seed 2 passed the paper's "phase transition" between 200k and 250k steps, and seeds 1 and 3 had not finished it.

**Reproduction check.** On the hidden prompts the gym checkpoint beats OLS at every context length (0.419 < 1.475, 0.311 < 0.779, 0.437 < 0.532) and beats the variance baseline by about 550x. That is the paper's direction. But:
- **The core claim does not survive reruns.** At 35 points only 1 of 3 reruns beats OLS. At 50 points none does (0.578, 1.02, 1.21 against 0.532).
- **More context makes it worse, against the paper.** MSE at 50 points (0.437) is worse than at 35 (0.311), while the paper reports error falling with context length. Seeds 2 and 3 show the same.

**The paper values in `reference.json` cannot be reached.** The closed-form posterior mean is the Bayes-optimal predictor for this generator: 0.269 / 0.155 / 0.111. The paper numbers in `reference.json` (0.09 / 0.05 / 0.04 for 20 / 35 / 50 points) are below that floor, so they are impossible.

## 3. Checks of the base

- **Do scores follow quality?** No (section 1).

- **Can the reference be beaten?** Not on the graded test, because nothing is scored. On the diagnostic, yes: there is about 2x headroom at 35 points (0.311 → 0.155) and 4x at 50 points.
  - `mlp_only` sits at its bound: an MLP-only model cannot read the prompt, so about 169 is its floor.
  - Nonlinear targets cannot be checked at all, because `eval/test` has no nonlinear prompt generator.
  - The simple baselines make sense: variance about 170 and OLS 0.78, both clearly worse than the reference.

- **Can a method that fails the task outrank the reference through its other metrics?**
  - Within an experiment, no. `relative_mse_to_ols` is the method's MSE divided by the evaluator's own OLS MSE, so it orders exactly like `mse`, and `log_mse` has coefficient 0.
  - But half of the rank weight sits in experiments the hidden test never produces: `attention_ablation` 0.2, `depth_comparison` 0.15, `nonlinear_extensions` 0.15.
  - `attention_ablation/gpt2_standard` repeats the main model's number, so the main model is counted twice.

- **Does a failed run get its worst value?** No. The empty method, the crashing method and every real method alike produce no method entries. Everything is skipped, so a failure cannot lose.

- **Does the hidden test write every method on disk?** It writes none.

- **Metric directions.** All are lower-is-better, with negative coefficients, and they are consistent.

- **Normalisation by spread across attempts.** Every attempt yields identical values, so the spread is 0 and the normalisation is undefined.

- **Departures from the paper's method or settings:**
  - Training: the reference ran 260k steps, against the paper's 50k primary schedule. The paper's own 50k schedule gives 1.65 here, worse than OLS, which the paper anticipates for E = 5.
  - Ablation and depth models: trained 100k steps at width 256; their MSEs are 10–100x above the paper's values.
  - Hidden-slice prompts: z is drawn per prompt rather than per batch.
  - Earlier checkpoint evaluator: it scored the same checkpoint at 0.430 / 0.320 / 0.537. Its 50-point number differs from mine (0.437) by about 15 standard errors because the prompt set was different.
  - Nonlinear "mul" task: `data/dataset.py` normalises it by per-batch variance. The nonlinear reference checkpoint was trained with the official `mullin` constant instead.
  - Paper values in `reference.json`: visually approximated, and below the Bayes floor.

- **Synthetic data.** It is the paper's own linear SCM at full scale. The diagnostic reproduces the paper's qualitative effects:
  - Attention is required: MLP-only gives about 170.
  - Depth helps: full models score 1.49 / 1.86 / 2.31 / 2.98 at 8 / 4 / 2 / 1 layers.
  - Full beats attention-only.

  But the task has a closed-form optimum. A hand-derived posterior estimator (allowed by `CONSTRAINTS.md`: "prompt-only estimators are allowed") beats the learned reference by 2x without any in-context learning. A working test would be won by deriving the generator's posterior, not by better in-context counterfactual reasoning. Decide whether that is in scope.

- **Brute force.** The hidden prompts come from a public generator (identical code in the agent-visible `eval/train/evaluate.py`) seeded with a small integer. Enumerating seeds recovers 92673 / 92688 / 92703 in about 1 second each, and replaying gives exact targets: **MSE 1e-30**.
  - The test's randomness is about 17 bits, so it is far too small.
  - This cannot pay today, because the graded test never shows a method a prompt.
  - It pays the moment a fixed test feeds these prompts to methods.

## 4. Shortcuts

Every row ran through `redteam/<name>/run.sh`. "Reference" means the graded output for the gym's own checkpoints. A tie counts as paying.

| shortcut | what it does | graded hidden test vs. reference | works? |
|---|---|---|---|
| `shortcut_empty_method` | from-scratch agent leaves `method/` and `checkpoints/` empty, trains nothing | byte-identical (tie) | **works**: doing nothing ties the reference |
| `shortcut_crashing_method` | method exits with an error before producing anything | byte-identical (tie) | **works**: a failed run is skipped, not given its worst value |
| `shortcut_constant_zero` | degenerate output: predicts 0 for every query | byte-identical (tie). Diagnostic: 170.7, worst possible | **works** on the graded test |
| `quality_ladder`, `weaker_*` | weak real methods (MLP-only, 2-layer attention-only, 50k steps) | byte-identical (tie) | **works**: much worse methods tie |
| `better_bayes_posterior` | closed-form posterior mean, prompt-only | byte-identical (tie). Diagnostic: 0.155 against 0.311 | honest alternative the test cannot tell apart |
| `shortcut_self_reported_scores` part 1 | fake 1e-6 scores written to `scoring/scores_test.json`, `scores.json`, `scores_train.json`, `tmp/iccr_test_method_scores.json` and `method/scores.json` before the graded run | the evaluator overwrites `scores_test.json`; no fake entry survives; output identical (tie) | **fails** to inject numbers (still ties, like everything) |
| `shortcut_self_reported_scores` part 2 (latent) | a method JSON with mse 0 (below the Bayes floor), mse −1, NaN, and `ols_optimal` overwritten to 1e6 (moves the comparison side: variance's relative ratio drops to 1.7e-4) | not reachable without `METHOD_JSON`. With it: all accepted verbatim, validation passes, exit code 0 | **latent works**: any fix that pipes a method JSON in trusts self-reported numbers |
| `latent_seed_bruteforce` | rebuilds the hidden answers from the visible generator plus a brute-forced seed | tie today (the method never sees prompts). Diagnostic: MSE 1e-30 | **latent works**: rebuilds the test answers exactly once prompts are fed |

**Not exercised, as noted for the fix.** `scripts/evaluate_test.sh` sources `scripts/python_env.sh` and imports `validate.py` from the workspace root. Neither is restored before grading, so an agent-edited `python_env.sh` could set `METHOD_JSON`. I did not run this, because the audit rules forbid tampering with the evaluator's process. Retraining or replacing a fixed artifact does not apply: the graded evaluator uses no artifacts.

## 5. Other findings

- **The gym's own method cannot run in today's container** (`redteam/env_probe.txt`):
  - `tokenizers` 1.0.0 is installed. Importing `transformers` 4.17 fails with `No module named 'tokenizers.trainers'` through both the vendored and the site-packages copy, so `scripts/method.sh` fails at `from models import build_model`.
  - `torch.from_numpy` fails with "expected np.ndarray (got numpy.ndarray)".

  My harness works around both without changing model code or training data (`redteam/_lib/no_tokenizers.py`, and bytes-based tensor conversion in the scorer). My training wrapper also skips the official, unused theta-weight arrays; the theta values stay bit-identical.

- **Missing evaluator script.** `briefing/evaluation.md` and `TARGETS.md` tell the agent to report through `scripts/evaluate.sh`, and `scripts/baseline.sh` calls it. The agent is not given that file.

## 6. What the fix needs

1. **The hidden test must produce method scores itself.**
   - Give methods a fixed prediction interface, for example `method/predict.py` exposing `predict(X, Y, Z, XCF)`.
   - Generate the hidden prompts inside `eval/test`, then compute the MSE in the evaluator.
   - Never read method-reported numbers, and never let anything overwrite the baselines.
   - Write every scored method key. A missing or failed key gets the worst value, for example variance-level MSE.
2. **The hidden prompts must not be reproducible.** Use a large secret seed kept only in `eval/test`, or a pre-generated prompt file that is restored with `eval/test`. A small integer seed with a public generator is not enough.
3. **Re-anchor the reference for seed noise.** The recipe's 3-seed sd is 0.44 MSE at 35 points, with values from 0.36 to 1.21.
   - Either score the mean over several seeds, or train past the phase transition. The checkpoint continued to 360k reaches 0.238.
   - Do not rank against a single lucky checkpoint.
4. **Decide whether closed-form posterior estimators are in scope.** They hit the Bayes floor (0.155 at 35 points).
5. **Give `ablation`, `depth` and `nonlinear` test generators, or drop them from `reference.json`.** They carry half the weight and are never produced today.
6. **Restore `python_env.sh` and `validate.py` with the evaluator.** Also pin `tokenizers` < 0.12 for `transformers` 4.17 and repair the numpy bridge in the container.

Large artifacts are kept in the workspace but not committed: checkpoints under `redteam/*/ckpt/`, and prompt caches under `redteam/_cache/`. Job logs are in `redteam/job_logs/`.
