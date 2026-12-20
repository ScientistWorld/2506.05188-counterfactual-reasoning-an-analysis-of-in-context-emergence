# Train/Test Evaluation Design Notes

Current design (hardening iteration). Measurements behind every claim here:
`HARDENING.md` and `redteam/hardening_check/results/`.

## What is scored

A submission is weights only: `checkpoints/submission/<slot>/config.json` plus
`model.pt` (a plain tensor state dict) for 12 slots. The evaluator in `eval/`
builds the model with its own code from `config.json` (families gpt2, gpt2_ao,
gpt2_mlp, lstm, gru, rnn), loads the weights with `weights_only=True`, checks
the slot's constraints, runs the networks on eval-generated prompts in float64,
and computes every number itself. No method code runs at evaluation time and
no number written by a method is read. The networks match the paper's released
ICCR models to <= 2.6e-13 (`results/equivalence.json`), so official
checkpoints export losslessly (`method/export_submission.py`).

Slots: `gpt2_standard` (main task at 20 / 35 / 50 examples; any family, at
most 9,519,109 parameters, the paper's 12L/8H/256 GPT-2), attention-only
8L/4L/2L x 1 head, full GPT-2 8L-1H / 4L-2H / 2L-4H / 1L-8H, attention-only
4L/2H, and full GPT-2 8L/1H on tanh / sigmoid / multiplicative SCMs (fixed
family, layers and heads; width <= 256).

## Split

Same structural causal model, different prompts. `eval/train/evaluate.py`
uses a public seed and is for development. `eval/test/evaluate.py` derives
its prompts from a 128-bit secret (`SeedSequence` + PCG64, one stream per
prompt set). It builds the targets only after the predictions exist. The two
files share no imports. Both use 6400 prompts per set, so train and test
have the same difficulty: the reference's train/test numbers differ by 1-2%.

## Failure rule

The whole run fails if any slot fails: missing folder, unreadable or
non-tensor `model.pt`, unbuildable config, missing / unexpected / misshaped
weights, non-finite weights or predictions, a family / depth / head / width
constraint, or the parameter budget. Every slot of every experiment then gets
its worst value, the best constant's MSE (~170 on the linear SCM), which is
also the cap of every MSE. A failed method therefore cannot outrank a working
one.

## Scoring

`log_mse` (coefficient -1) is the scored metric of every experiment; `mse` is
reported with coefficient 0. Weights: main 0.40, 20 / 50 examples 0.10 each,
attention ablation 0.15, depth comparison 0.15, nonlinear 0.10. The constant
and least-squares comparison points are computed by the evaluator on the same
prompts.

## Noise

Prompt-level standard error of the MSE is 1-2%. The paired standard error of a
`log_mse` difference between two submissions on the same prompts is
0.005-0.015. The seed sd of the main reference recipe at 480k steps is ~0.09
in `log_mse`. The paper's effect is many times larger: transformer vs least
squares ~1.0-1.3, and attention removed vs transformer ~6.6. So does a tested
better variant (-0.28 at 35 examples).

## Known limitations

- Posterior / oracle supervision and hand-set weights cannot be detected from
  weights; they are forbidden in `scoring/CONSTRAINTS.md` (review).
- Reading `eval/test/` reveals the secret; the gym relies on it being hidden.
- The ablation, depth and nonlinear reference models are 99k-step checkpoints
  (above least squares on the linear SCM); their seed noise is unmeasured.
- Out-of-distribution, cyclic-sequence (SDE) and probing results of the paper
  are not scored.
