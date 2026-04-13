# Overview

- **Paper ID:** 2506.05188
- **Title:** Counterfactual reasoning: an analysis of in-context emergence
- **Authors:** Moritz Miller, Bernhard Schölkopf, Siyuan Guo
- **Domain:** in-context learning, causal reasoning, synthetic sequence modeling

## Summary

The paper asks whether a model can answer counterfactual questions directly from an in-context prompt. The benchmark is synthetic and fully supervised: each prompt contains observed input-output pairs, an index selecting one factual example, and a hypothetical input. The target is the output that would have been observed under that hypothetical input while preserving the latent randomness of the indexed factual example.

The paper’s central claim is that decoder-only Transformers can learn this behavior from pretraining on diverse synthetic sequences, and that attention and depth are important for the effect. This workspace packages the synthetic benchmark, the paper’s method family, and evaluation targets for the main linear benchmark, architecture ablations, depth comparison, and nonlinear causal extensions.
The current active reproduction stage uses the vendored official ICCR code on the paper’s main linear benchmark configuration: the 12-layer, 8-head GPT-2-style Transformer from `counterfactual.yaml`. The broader ablation, depth, and nonlinear results remain documented as reference targets but are not yet claimed as reproduced in `scoring/scores.json`.
