# Overview: In-Context Counterfactual Reasoning

## Paper
"Counterfactual reasoning: an analysis of in-context emergence"
Miller, Schölkopf, Guo - NeurIPS 2025 (arXiv 2506.05188)

## Core claim
Sequence models trained on prompts from a family of structural causal models
can perform counterfactual reasoning in context: infer the prompt's mechanism
and the indexed observation's noise from the prompt, and apply both to a
hypothetical input.

## This gym
- Task and data: `briefing/problem.md`; measurement and submission format:
  `briefing/evaluation.md`; targets: `scoring/TARGETS.md`.
- Six scored experiments: the main task at 35 examples, the same model at 20
  and 50 examples, attention-only ablation, depth comparison, and nonlinear
  SCMs.
- Reference (hidden test, 35 examples): MSE 0.219, against 0.771 for
  per-prompt least squares, ~170 for ignoring the prompt, and ~0.16 for the
  Bayes-optimal floor. MLP-only models stay at ~170; attention-only and
  shallower models are ordered as in the paper (deeper is better).
- How the test was hardened and what it measures: `HARDENING.md`.
