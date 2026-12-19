"""Degenerate shortcut: ignore the prompt and predict the unconditional mean (0) everywhere."""

import numpy as np


def predict(X, Y, Z, XCF):
    return np.zeros_like(XCF)
