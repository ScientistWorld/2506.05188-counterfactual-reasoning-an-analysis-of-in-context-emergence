# Problem: In-Context Counterfactual Prediction

## Task

A model reads a prompt of factual observations from one structural causal
model (SCM), plus an index token and a hypothetical input, and must predict the
**counterfactual** outcome: what the indexed observation's output would have
been had its input been the hypothetical one, with that observation's own noise
kept fixed. The SCM's parameters differ from prompt to prompt and are never
shown; everything has to be inferred from the prompt itself.

## Prompt format

```
(x_1, y_1, x_2, y_2, ..., x_n, y_n, z, x_cf)  ->  y_cf
```

- `x_i, y_i`: real vectors of dimension E = 5 (five independent one-dimensional
  problems that share one prompt).
- `z`: an integer in `{0, ..., n-1}` naming the factual example the query refers to.
- `x_cf`: the hypothetical input (vector of dimension 5).
- `y_cf`: the counterfactual target (vector of dimension 5).

## Data-generating process

Per prompt and per dimension (all draws independent across prompts and dimensions):

```
theta ~ U(-6, 6)                              latent, never shown
beta  = theta + N(0, 1)                       mechanism, never shown
x_i   = theta + N(0, 1),  u_i = theta + N(0, 1),   i = 1..n
y_i   = f(x_i, beta, u_i)
x_cf  ~ U(-6, 6),  z ~ U{0, ..., n-1}
y_cf  = f(x_cf, beta, u_z)                    same noise as example z
```

with `f` one of

| SCM | f(x, beta, u) |
|---|---|
| additive linear (main task) | `beta * x + u` |
| tanh | `tanh((beta * x + u) / 13)` |
| sigmoid | `sigmoid((beta * x + u) / 13)` |
| multiplicative | `beta * x * u / sqrt(3410.4)` |

`data/dataset.py` draws prompts from exactly this process (any number, any
seed) for training and quick checks.

## What makes it hard

The prompt has to be used twice: to infer the prompt-specific mechanism from n
noisy examples, and to recover the noise of the indexed example so it can be
carried over to the hypothetical input. The noise and the mechanism are both
centred on the same unseen latent, so a good predictor also has to combine the
prompt with the prior over prompts. Shorter prompts (20 examples) are harder
than longer ones (50).

## Scale of the errors (additive linear SCM, mean squared error)

| predictor | 20 ex. | 35 ex. | 50 ex. |
|---|---|---|---|
| best constant (ignores the prompt) | ~170 | ~170 | ~170 |
| per-prompt least squares, noise taken at example z | ~1.47 | ~0.77 | ~0.53 |
| Bayes-optimal posterior mean (approximate floor) | ~0.27 | ~0.16 | ~0.11 |

The floor is the error of the exact posterior mean under the process above;
no prompt-only predictor can beat it on average.
