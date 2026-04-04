# Overview

- **Paper ID:** 2506.05188
- **Title:** Counterfactual reasoning: an analysis of in-context emergence
- **Authors:** Moritz Miller, Bernhard Schölkopf, Siyuan Guo
- **Domain:** Causal Reasoning / Language Models / In-Context Learning
- **TL;DR:** Transformer language models can perform in-context counterfactual reasoning (predicting outcomes of hypothetical scenarios) through noise abduction, with self-attention, model depth, and pre-training data diversity as key drivers.

## Short Summary

This paper studies whether large language models can perform **in-context counterfactual reasoning** — predicting consequences of hypothetical changes — using only observational data as context. The authors use a controlled synthetic setup based on linear regression where each sequence contains in-context examples `(x, y)` from an unknown regression, a factual observation `(x_z, y_z)`, a hypothetical input `x^CF`, and the ground truth counterfactual output `y^CF`. The model must predict `y^CF` by abducting the noise from the factual observation and applying it to the hypothetical input. The authors show that GPT-2 Transformers can perform this task, that self-attention (not MLPs) is responsible, that model depth and pre-training data diversity are critical, and that a "noise abduction head" emerges in specific layers. Results extend to Lotka-Volterra stochastic differential equations, providing evidence for counterfactual story generation.

## Key Results

- **GPT-2 Transformer** achieves MSE ≈ 0.05–0.3 on counterfactual regression (vs. variance ≈ 169 for random guessing), approaching the OLS baseline of ~0.47–0.61
- **Attention is sufficient**: Attention-only Transformers match full Transformers; MLP-only Transformers completely fail (constant at variance level)
- **Model depth and data diversity**: Deeper models and more diverse pre-training data (larger effective support size of latent θ) lead to significantly lower MSE and better OOD generalization
- **Emergent behavior**: A "noise abduction head" emerges at layer 7 of GPT-2, specifically attending to the relevant factual (x_z, y_z) pair
- **Lotka-Volterra SDEs**: GPT-2 achieves MSE ≈ 0.0025 on counterfactual prediction for predator-prey dynamics, significantly below RNN baselines
