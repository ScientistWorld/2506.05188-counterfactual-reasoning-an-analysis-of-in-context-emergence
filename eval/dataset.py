#!/usr/bin/env python3
"""Evaluation helpers built on the method-agnostic benchmark generator in data/."""

from data.dataset import (
    CounterfactualDataGenerator,
    compute_theoretical_variance,
    evaluate_linear_baselines,
    evaluate_model,
    run_full_evaluation,
)

__all__ = [
    "CounterfactualDataGenerator",
    "compute_theoretical_variance",
    "evaluate_linear_baselines",
    "evaluate_model",
    "run_full_evaluation",
]
