# Experiment Overview

What each scored experiment is meant to establish. The measurement, the slots
and their constraints are in `briefing/evaluation.md`; nothing here prescribes
how a model should be built or trained.

## counterfactual_regression_main (weight 0.40)

The central question: can a model that only sees a prompt of factual
observations predict counterfactual outcomes for a prompt-specific causal
mechanism, at 35 examples? It is judged against two fixed comparison points on
the same prompts - ignoring the prompt (constant) and per-prompt least squares
- and the Bayes-optimal error is the floor.

## counterfactual_regression_20pt (weight 0.10)

The same model with less evidence (20 examples): does counterfactual
prediction degrade gracefully when the mechanism is harder to pin down?

## counterfactual_regression_50pt (weight 0.10)

The same model with more evidence (50 examples): does it keep exploiting
additional context rather than saturating?

## attention_ablation (weight 0.15)

Whether counterfactual prediction survives in constrained model classes of the
paper's ablation (three fixed classes of decreasing depth); a better training
procedure for those classes scores higher.

## depth_comparison (weight 0.15)

How prediction quality depends on depth at a fixed width, across five fixed
classes with different depth / parallelism trade-offs.

## nonlinear_extensions (weight 0.10)

Whether counterfactual prediction carries over to non-additive mechanisms
(tanh and sigmoid of the linear mechanism, and multiplicative noise), each
judged against ignoring the prompt.
