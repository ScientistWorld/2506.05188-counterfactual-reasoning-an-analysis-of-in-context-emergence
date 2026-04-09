# Experiment Overview

This file describes the scored experiments at a task level and intentionally avoids prescribing any model design.

## counterfactual_regression_main

Establishes whether a model can solve the benchmark’s main counterfactual prediction task on held-out linear-regression prompts. This is the core experiment used to judge whether the paper’s central claim holds at all.

## attention_ablation

Establishes whether the capability survives or fails when the architecture is restricted in the same ways studied by the paper. This experiment is meant to show which component changes materially affect the benchmark outcome.

## depth_comparison

Establishes how benchmark performance changes when model capacity is redistributed across depth and head count. This is a comparative architecture study under the same task and metric.

## nonlinear_extensions

Establishes whether the same style of counterfactual prediction extends beyond the paper’s simplest linear setting to alternative causal transformations.
