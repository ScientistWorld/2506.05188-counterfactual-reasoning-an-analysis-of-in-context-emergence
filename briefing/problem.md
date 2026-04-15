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

## Data Generation (Linear Regression, Additive Noise)

**SCM**: X := U_X, Y := β · X + U_Y

where:
- U_X | θ ~ N(θ, I_E) (E-dimensional)
- U_Y | θ ~ N(θ, I_E)
- β | θ ~ N(θ, I_E)
- X^CF ~ U([-6, 6]^E)

**Key property**: counterfactual target is y^CF = β · x^CF + U_Y = β · (x^CF - x_z) + y_z

## Problem Difficulty

The task requires:
1. Identifying the latent parameter θ from in-context examples
2. Inferring the noise U_Y consistent with the observed (x_z, y_z)
3. Computing the counterfactual prediction using the noise and new input

## Evaluation Metric

**Primary metric**: Mean Squared Error (MSE) on counterfactual predictions, log-transformed for readability. Lower is better.

The baseline of predicting the constant mean yields MSE ≈ Var(y^CF) ≈ 169 (log ≈ 5.13).

The estimated optimal MSE using OLS estimation ranges from ~0.47 to ~0.61 (for 30-50 in-context examples).
