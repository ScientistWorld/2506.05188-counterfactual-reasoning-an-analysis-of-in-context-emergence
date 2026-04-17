# Problem: In-Context Counterfactual Reasoning

## Task Definition

Given a sequence of in-context examples from a bivariate regression setting, the model must predict counterfactual outcomes: given a hypothetical new input, predict what the output would have been had the input been different — while keeping the noise from the factual observation intact.

## Data Format

Each training example is a sequence:
```
(x_1, y_1, x_2, y_2, ..., x_n, y_n, z, x^CF) -> y^CF
```

- `(x_i, y_i)` are in-context examples generated from a shared latent parameter θ
- `z` is an index token indicating which factual observation to condition on
- `x^CF` is the counterfactual input
- `y^CF` is the target counterfactual output

## Data Generation

The benchmark uses a synthetic structural regression task with additive noise:

```
X := U_X
Y := beta * X + U_Y
```

For each prompt, a latent vector `theta` defines the distribution of the observed examples. Inputs, additive noise, and regression coefficients are sampled conditionally on this latent vector, and the counterfactual query input is sampled independently from a bounded uniform range.

The counterfactual target keeps the additive noise from the indexed factual observation while changing the input to `x^CF`.

## Problem Difficulty

The task requires using the factual examples in the prompt to infer the relationship governing the current sequence, then applying the indexed factual residual to the counterfactual query. Methods should solve the task from the visible prompt alone; they must not access generator internals at evaluation time.

## Evaluation Metric

**Primary metric**: Mean Squared Error (MSE) on counterfactual predictions, log-transformed for readability. Lower is better.

The baseline of predicting the constant mean yields MSE around the variance of the counterfactual targets, approximately 169 in the main benchmark.

A strong prompt-only regression baseline provides an additional comparison point across context lengths.
