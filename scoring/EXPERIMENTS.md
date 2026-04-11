# Experiment Overview

This file describes the currently scored experiments at a task level and intentionally avoids prescribing any model design.

## counterfactual_regression_main

Establishes whether a model can solve the benchmark’s main counterfactual prediction task on held-out linear-regression prompts. This is the core experiment used to judge whether the paper’s central claim holds at all.

Additional experiments may be scored when they appear in `scoring/scores.json`, but the primary task interpretation should remain the same: improve counterfactual prediction quality without changing the benchmark itself.
