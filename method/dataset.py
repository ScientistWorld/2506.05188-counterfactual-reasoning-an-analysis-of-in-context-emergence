"""Compatibility wrapper re-exporting the benchmark generator from data/."""

from data.dataset import CounterfactualDataGenerator, effective_support_size

__all__ = ["CounterfactualDataGenerator", "effective_support_size"]
