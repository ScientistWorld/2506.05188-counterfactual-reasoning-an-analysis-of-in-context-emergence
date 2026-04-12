# Experiment Overview

This file describes the currently scored experiments at a task level and intentionally avoids prescribing any model design.

## counterfactual_regression_main

Establishes whether a model can solve the benchmark’s main counterfactual prediction task on held-out linear-regression prompts. This is the core experiment used to judge whether the paper’s central claim holds at all.

The current canonical `scores.json` only contains this experiment. Additional experiments should be documented here only when they also appear in `scores.json`, so the method-agnostic experiment guide stays aligned with the actively scored subset.
