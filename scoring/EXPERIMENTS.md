# Experiment Overview

This file describes the currently scored experiments at a task level and intentionally avoids prescribing any model design.

## counterfactual_regression_main

Establishes whether a model can solve the benchmark’s main counterfactual prediction task on held-out linear-regression prompts. This is the core experiment used to judge whether the paper’s central claim holds at all.

## counterfactual_regression_20pt

Tests the same counterfactual prediction task with fewer factual examples in the prompt. This setting checks whether performance degrades gracefully when the prompt gives the evaluator less evidence about the latent relationship.

## counterfactual_regression_50pt

Tests the same counterfactual prediction task with more factual examples in the prompt. This setting checks whether additional context continues to improve held-out counterfactual prediction.
