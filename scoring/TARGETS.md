# Evaluation Targets

Every scored experiment, its slots and the reference numbers a new method has
to beat. Scored metric: `log_mse` (lower is better) on the hidden test
(`bash scripts/evaluate_test.sh`); `mse` is reported alongside. Develop on the
visible train slice (`bash scripts/evaluate.sh`), which is equally hard.
Weights are in `scoring/reference.json`. A run in which any slot fails its
checks scores the worst value everywhere (see `briefing/evaluation.md`).

Reference = the gym's reproduction (hidden test, `scoring/scores_test.json`).

## Main task: additive linear SCM, slot `gpt2_standard`

| experiment | examples | reference MSE | least squares | constant | approx. floor |
|---|---|---|---|---|---|
| counterfactual_regression_main | 35 | 0.219 | 0.771 | 169.6 | ~0.16 |
| counterfactual_regression_20pt | 20 | 0.349 | 1.469 | 171.8 | ~0.27 |
| counterfactual_regression_50pt | 50 | 0.198 | 0.533 | 169.4 | ~0.11 |

One model is scored at all three context lengths; any family within the
parameter budget of the paper's STANDARD model.

## attention_ablation: additive linear SCM, 35 examples

| slot | reference MSE |
|---|---|
| ao_8layer_1head | 5.015 |
| ao_4layer_1head | 12.01 |
| ao_2layer_1head | 50.85 |

## depth_comparison: additive linear SCM, 35 examples

| slot | reference MSE |
|---|---|
| full_8layer_1head | 1.475 |
| full_4layer_2head | 1.872 |
| full_2layer_4head | 2.379 |
| full_1layer_8head | 3.028 |
| ao_4layer_2head | 6.978 |

The reference models of these two experiments are trained ~5x shorter than the
main model and are still far from the floor (and above the least-squares
comparison point), so there is large headroom in-class.

## nonlinear_extensions: 35 examples

| slot | SCM | reference MSE | constant |
|---|---|---|---|
| full_transformer_tanh | tanh | 0.00473 | 0.347 |
| full_transformer_sigmoid | sigmoid | 0.000559 | 0.0402 |
| full_transformer_multiplicative | multiplicative | 0.0108 | 1.004 |

## Comparison points (fixed by the evaluator, not submitted)

- `variance_baseline`, `variance_tanh`, `variance_sigmoid`,
  `variance_multiplicative`: the best prompt-ignoring constant. Also the
  failure value.
- `ols_optimal`: per-prompt least squares with the noise taken at example z
  (linear SCM only).

## What counts as progress

Lower hidden-test `log_mse` in the scored slots under the constraints, as a
paired improvement larger than the noise (a `log_mse` difference SE of about
0.01 between two models on the same prompts; about 0.09 seed-to-seed for the
reference recipe). Constraint side: the slot architecture / parameter budget,
plain-tensor weights, and prompt-only prediction are enforced by the
evaluator; the rules in `scoring/CONSTRAINTS.md` are checked by review.
