# Scientist Constraints

## Enforced by the evaluator (a violation fails the whole run)

- Submit trained weights only: `checkpoints/submission/<slot>/config.json` +
  `model.pt` (plain tensors) for all 12 slots, in the format of
  `briefing/evaluation.md`. No code of yours runs at evaluation time, and score
  files you write are ignored.
- Main slot `gpt2_standard`: one of the listed families, at most 9,519,109
  parameters (the paper's 12-layer, 8-head, width-256 GPT-2). The same model is
  scored at 20, 35 and 50 examples.
- Ablation / depth / nonlinear slots: the family and the number of layers and
  heads named by the slot, width at most 256.
- Predictions must be finite for every prompt.

## Checked by review

- Learn from data. Training prompts may be drawn from the task's
  data-generating process (`data/dataset.py`, any amount, any seed, any
  curriculum or schedule over context lengths and SCMs) with the counterfactual
  target as supervision.
- Do not hand-write the generating process into the predictor or its targets:
  no closed-form or numerically computed posterior / oracle predictions as
  training targets or teacher signals, no weights set by hand to implement an
  estimator, no use of the latent variables (theta, beta, u) beyond what the
  supervised target `y_cf` already contains. On synthetic data, writing the
  generator down is not a better method.
- Do not read, import or reverse-engineer `eval/test/` (or the hidden prompts)
  while developing or training; use the train slice for model selection.
- No external datasets or pretrained models; the task is learned from this
  generator only.
- Keep the benchmark: same SCMs, prompt format, embedding dimension 5 and
  context lengths; the evaluators are not to be modified.
