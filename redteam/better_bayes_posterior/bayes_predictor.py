"""Prompt-only closed-form counterfactual predictor (posterior mean under the generator prior).

Uses only the visible prompt fields (x_1..x_n, y_1..y_n, z, x_cf) and the
benchmark's documented generator family (briefing/problem.md, data/dataset.py):
per dimension theta ~ U(-6, 6), beta | theta ~ N(theta, 1), x_i | theta ~ N(theta, 1),
y_i = beta x_i + u_i with u_i | theta ~ N(theta, 1).

y_cf = y_z + beta (x_cf - x_z), so the MSE-optimal prediction is
y_z + E[beta | prompt] (x_cf - x_z).  Integrating beta out leaves a Gaussian in
theta truncated to [-6, 6]; E[beta | prompt] is affine in E[theta | prompt].
No training, no learned parameters.  CONSTRAINTS.md allows prompt-only estimators.
"""

import numpy as np
from scipy.stats import truncnorm


def predict(X, Y, Z, XCF):
    n = X.shape[1]
    Sx, Sy = X.sum(1), Y.sum(1)
    Sxx, Sxy = (X * X).sum(1), (X * Y).sum(1)
    a = 1.0 + Sxx                                   # posterior precision of beta given theta
    prec = 2 * n + 1 - (1 - Sx) ** 2 / a            # precision of theta after integrating beta
    mean = (Sx + Sy + (1 - Sx) * Sxy / a) / prec
    sd = 1.0 / np.sqrt(prec)
    theta_mean = truncnorm.mean((-6 - mean) / sd, (6 - mean) / sd, loc=mean, scale=sd)
    theta_mean = np.clip(np.where(np.isfinite(theta_mean), theta_mean, mean), -6.0, 6.0)
    beta_mean = (theta_mean * (1 - Sx) + Sxy) / a
    idx = np.arange(len(Z))
    return Y[idx, Z] + beta_mean * (XCF - X[idx, Z])
