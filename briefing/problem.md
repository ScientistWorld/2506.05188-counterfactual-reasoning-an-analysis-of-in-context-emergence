# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

This paper studies **in-context counterfactual reasoning** in neural language models: the ability to predict consequences of hypothetical scenarios given only a context of observations.

## Research Question

Given a sequence of observational data points `(x₁, y₁), (x₂, y₂), ..., (xₙ, yₙ)` generated from an unknown data-generating process, and a factual observation `(xⱼ, yⱼ)` at index `j`, can a language model predict the outcome `y^CF` that would have been observed had the input been `x^CF` instead of `xⱼ`, while keeping the noise consistent with the factual observation?

This requires:
1. **Noise abduction**: infer the latent noise `u_y` that explains the factual observation `(xⱼ, yⱼ)`
2. **Intervention**: consider the hypothetical input `x^CF`
3. **Prediction**: predict `y^CF` using `x^CF` and the abduced noise `u_y`

Formally, for data generated from `y = f(x, u_y)` with invertible `T` such that `y = T(f(x), u_y)`, the counterfactual is `y^CF = T(f(x^CF), T⁻¹(f(xⱼ), yⱼ))`.

## Why It Matters

Counterfactual reasoning is a core component of causal thinking — the ability to ask "what would have happened if...?" This is fundamental to:
- Scientific reasoning and discovery
- Decision-making under uncertainty
- Fairness analysis (what if this individual received different treatment?)
- Safe AI deployment (predicting consequences of hypothetical actions)

Understanding whether and how language models can perform counterfactual reasoning is essential for building AI systems that can reason causally rather than merely pattern-matching.

## Success Criteria

A successful solution must:
1. Accurately predict counterfactual outcomes — the predicted `ŷ^CF` should match the true counterfactual `y^CF`
2. Perform noise abduction correctly — the solution must infer the unobserved noise from factual observations
3. Generalize to unseen distributions — the ability should transfer to new data from the same causal structure
4. Work with in-context examples only — no gradient updates or fine-tuning at test time

Performance is measured by **Mean Squared Error (MSE)** between predicted and true counterfactual outcomes. Lower MSE = better counterfactual reasoning. The theoretical floor is the MSE achieved by an optimal estimator (e.g., OLS for linear functions).
