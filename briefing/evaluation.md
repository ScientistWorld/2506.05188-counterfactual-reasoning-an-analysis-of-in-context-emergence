# Evaluation

## What is submitted

A submission is a directory `checkpoints/submission/` with one sub-directory
per **slot** (12 slots, listed below). Each slot holds exactly:

- `config.json`: `{"family": ..., "n_layer": L, "n_head": H, "n_embd": D}`
- `model.pt`: a state dict of tensors (`torch.save(model.state_dict())`;
  optionally under the key `model_state_dict`), loaded with
  `torch.load(weights_only=True)` - plain tensors only, at most 1 GB.

The evaluators **build the network themselves** from `config.json` and load
the weights into it; no submitted code is imported or executed, and no score
file written by a method is read. Every number is recomputed from the
network's predictions.

### Families (the evaluators' own implementations)

All transformer families embed `x_i`, `y_i` and `x_cf` with one linear map
`_read_in` (5 -> D), embed `z` with a lookup table `_z_embed` (>= 50 rows),
add learned positions (`_backbone.wpe`, >= 102 rows), run L blocks over the
token sequence `x_1, y_1, ..., x_n, y_n, z, x_cf` with causal attention, and
read the prediction off the last token with `_read_out` (D -> 5). Blocks follow
GPT-2 (pre-LayerNorm, eps 1e-5; Conv1D weights stored as (in, out); gelu_new;
attention scaled by 1/sqrt(D/H)).

| family | block | final LayerNorm |
|---|---|---|
| `gpt2` | `x + attn(ln_1(x))`, then `x + mlp(ln_2(x))` | none |
| `gpt2_ao` | `x + attn(ln_1(x))` (no MLP) | none |
| `gpt2_mlp` | `x + mlp(ln_1(x))` (no attention) | `_backbone.ln_f` |
| `lstm`, `gru`, `rnn` | `torch.nn.LSTM/GRU/RNN` (`_backbone`, L layers, hidden D) on the raw tokens, `z` fed as the vector z * 1_5 | - |

Parameter names follow the official ICCR release
(`_backbone.h.<i>.attn.c_attn.weight`, ...); `scripts/method.sh` /
`method/export_submission.py` write this format, and
`eval/train/evaluate.py` is the reference for every shape. Extra tensors are
rejected, except ones the forward pass provably ignores (probe heads
`_read_beta/_x/_y/_xcf/_xdiff/_bx`, `_backbone.wte`, attention-mask buffers,
the unused `ln_2` of `gpt2_mlp`).

### Slots and constraints

| experiment (weight) | slot | constraint | prompts |
|---|---|---|---|
| counterfactual_regression_main (0.40) | `gpt2_standard` | any family, <= 9,519,109 parameters (the paper's 12-layer, 8-head, width-256 GPT-2) | additive linear, 35 examples |
| counterfactual_regression_20pt (0.10) | `gpt2_standard` (same model) | same | additive linear, 20 examples |
| counterfactual_regression_50pt (0.10) | `gpt2_standard` (same model) | same | additive linear, 50 examples |
| attention_ablation (0.15) | `ao_8layer_1head`, `ao_4layer_1head`, `ao_2layer_1head` | `gpt2_ao`, L x H fixed by the name, D <= 256 | additive linear, 35 |
| depth_comparison (0.15) | `full_8layer_1head`, `full_4layer_2head`, `full_2layer_4head`, `full_1layer_8head`, `ao_4layer_2head` | `gpt2` / `gpt2_ao` as named, L x H fixed, D <= 256 | additive linear, 35 |
| nonlinear_extensions (0.10) | `full_transformer_tanh`, `full_transformer_sigmoid`, `full_transformer_multiplicative` | `gpt2`, 8 layers x 1 head, D <= 256 | tanh / sigmoid / multiplicative SCM, 35 |

The parameter count is that of the evaluator's network (tables included);
ignored extra tensors do not count.

### Failed runs

The run is all-or-nothing. If **any** slot is missing, unreadable, not plain
tensors, violates its constraint, has missing / misshaped / non-finite weights
or unexpected tensors, or produces a non-finite or misshaped prediction, the
run is failed and **every slot of every experiment** gets the worst value: the
MSE of the best prompt-ignoring constant on those prompts (~170 for the linear
SCM). Every reported MSE is also capped at that value.

## Metrics

Per prompt set (6400 prompts, five output dimensions each):

| metric | definition | scored |
|---|---|---|
| `log_mse` | natural log of the MSE over prompts and dimensions | yes (primary, lower is better) |
| `mse` | the same error before the log | no (reported) |

Each score file also reports two fixed references per experiment, computed by
the evaluator on the same prompts: `variance_baseline` / `variance_*` (best
constant) and, for the linear SCM, `ols_optimal` (per-prompt least squares with
the noise taken at example z).

## Slices and commands

- `bash scripts/evaluate.sh` (= `scripts/evaluate_train.sh` + copy to
  `scoring/scores.json`): the visible train slice, prompts from a public seed.
  `--slots gpt2_standard` scores only some slots during development (the rest
  get the worst value but do not fail the run).
- `bash scripts/evaluate_test.sh` (no arguments): the hidden test, same
  measurement on prompts only `eval/test/` can generate; writes
  `scoring/scores_test.json`. The two slices are equally hard (reference
  35-example MSE 0.221 train vs 0.219 test).
- Noise: the prompt-sampling standard error of one model's MSE is about 1-2%
  (`scoring/scores_test_details.json`); for two models compared on the same
  prompts the standard error of their `log_mse` difference is about
  0.005-0.015. Retraining the
  reference recipe with another seed moves the 35-example `log_mse` by about
  0.09 (see `HARDENING.md`).
