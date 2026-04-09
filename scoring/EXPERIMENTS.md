# Experiment Overview

This file documents the scientific purpose of each experiment in `scores.json`. It is
intended for future scientist agents who need to understand what each experiment
establishes, without learning the method itself.

Rules:
- Section headings must EXACTLY match the experiment-name keys in `scores.json`
- Describe the scientific purpose, not the implementation details
- Do NOT describe the method, architecture, algorithm, loss, or training recipe
- Do NOT include numerical results from the paper or reproduction

---

## counterfactual_regression_main

Primary benchmark (Figure 2 in the paper). Tests whether a transformer-based system
can learn in-context counterfactual reasoning: given a causal system with observed
inputs, outputs, and latent noise, predict what the output would have been under a
counterfactual (different) noise realization. The evaluation uses 35 in-context
example pairs and measures mean squared error against the theoretical counterfactual
target. Baselines include a naive predictor (always predict the mean, which stays at
the noise variance level) and an optimal linear regression that knows the true noise.

This experiment establishes whether the proposed approach can outperform simple
baselines and approach the task at all.

---

## attention_ablation

Component ablation study (Figure 3a). Tests whether the attention mechanism is the
component responsible for counterfactual reasoning ability, versus the MLP/feedforward
layers. Two variants are tested: (1) Full GPT-2 with both attention and MLP sublayers,
and (2) Attention-Only (AO) Transformers where MLP sublayers are removed, leaving only
attention and residual connections. An MLP-only baseline (no attention, position-wise
MLPs with residual connections) tests whether MLPs alone suffice.

This experiment determines which architectural component actually enables the
counterfactual reasoning capability.

---

## depth_comparison

Model depth and head-count study (Figure 3b). Tests whether the number of transformer
layers and attention heads affects counterfactual reasoning performance, using both
Full and Attention-Only variants. Configurations vary from shallow/wide (1 layer, 8 heads)
to deep/narrow (8 layers, 1 head). The evaluation uses 6400 sequences with 35 in-context
examples per sequence.

This experiment establishes how model scale (in depth vs width) influences the
emergence and quality of counterfactual reasoning.

---

## nonlinear_extensions

Extension to non-linear causal mechanisms (Table 1 and Appendix). The main experiment
uses linear causal relationships; this study tests whether the approach generalizes
to non-linear ones. Three non-linear transformation types are tested. Evaluation
measures MSE against theoretical counterfactual targets and compares against the
empirical variance of the naive baseline.

This experiment establishes whether the counterfactual reasoning capability extends
beyond the linear setting to non-linear causal mechanisms.
