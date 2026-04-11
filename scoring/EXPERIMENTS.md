# Experiment Overview

This file describes the currently scored experiments at a task level and intentionally avoids prescribing any model design.

## counterfactual_regression_main

Establishes whether a model can solve the benchmark’s main counterfactual prediction task on held-out linear-regression prompts. This is the core experiment used to judge whether the paper’s central claim holds at all.

The `attention_ablation` experiment remains part of the paper reference suite, but it is intentionally excluded from the active scored contract until corrected ablation checkpoints exist for the current implementation.
