# Experiment Overview

This file describes the currently scored experiments at a task level and intentionally avoids prescribing any model design.

## counterfactual_regression_main

Establishes whether a model can solve the benchmark’s main counterfactual prediction task on held-out linear-regression prompts. This is the core experiment used to judge whether the paper’s central claim holds at all.

## counterfactual_regression_20pt

Tests the same counterfactual prediction task with fewer factual examples in the prompt. This setting checks whether performance degrades gracefully when the prompt gives the evaluator less evidence about the latent relationship.

## counterfactual_regression_50pt

Tests the same counterfactual prediction task with more factual examples in the prompt. This setting checks whether additional context continues to improve held-out counterfactual prediction.

## attention_ablation

Compares constrained candidate classes on the same counterfactual prediction task. The experiment tests whether restricting how a candidate can combine information across the prompt harms prediction accuracy, with lower MSE indicating better counterfactual prediction.

## depth_comparison

Compares candidate classes with different processing budgets on the same counterfactual prediction task. The experiment tests whether more multi-step computation improves held-out counterfactual prediction under otherwise comparable conditions.

## nonlinear_extensions

Tests held-out counterfactual prediction when the target relationship is nonlinear rather than linear. This experiment checks whether the benchmark method generalizes beyond the simplest structural equations while keeping the same lower-is-better MSE metric.
