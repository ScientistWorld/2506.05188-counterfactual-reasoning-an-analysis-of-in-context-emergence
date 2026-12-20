# Progress

## Status

Current state: `core_claim` (hardening iteration complete; see `HARDENING.md`).

The gym scores weights of the paper's model families in eval-owned code on a
secret-seeded hidden test. The reference is the paper's released ICCR
training code (`method/iccr`, run through `scripts/method.sh`), and
`scripts/run.sh` = `scripts/reproduce.sh` rebuilds it end to end.

## Current results (hidden test, `scoring/scores_test.json`, MSE)

| setting | reference | least squares | best constant |
|---|---|---|---|
| main task, 35 examples | 0.219 | 0.771 | 169.6 |
| 20 examples | 0.349 | 1.469 | 171.8 |
| 50 examples | 0.198 | 0.533 | 169.4 |

- Attention-only 8L / 4L / 2L (1 head): 5.01 / 12.0 / 50.9.
- Full GPT-2 8L / 4L / 2L / 1L: 1.47 / 1.87 / 2.38 / 3.03; attention-only 4L/2H: 6.98.
- Nonlinear SCMs (8L/1H): tanh 0.0047, sigmoid 0.00056, multiplicative 0.0108
  (constant: 0.35 / 0.040 / 1.00).
- Paper's direction holds everywhere: the transformer beats least squares at
  every context length, removing attention (MLP-only) gives ~170, and deeper
  is better.

## What remains

- Ablation / depth / nonlinear reference models are 99k-step checkpoints, far
  from the paper's plotted numbers and above least squares on the linear SCM.
- The paper's absolute GPT-2 numbers (0.05 at 35 examples) are below the
  Bayes-optimal floor of the same process (~0.16) and are kept under
  `_paper_results` in `scoring/reference.json`.
- Out-of-distribution, cyclic-sequence (SDE) and probing results are not scored.

## Deviations from the paper

- Main model trained 480k steps (the paper trains up to 1M). At the earlier
  260k steps the recipe was mid phase transition and its seed spread exceeded
  the effect.
- Ablation models trained 100k steps (state at 99k used).
