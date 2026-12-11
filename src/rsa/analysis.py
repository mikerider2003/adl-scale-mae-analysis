"""Pairwise rank statistics for descriptive RSA."""

import numpy as np
from scipy.stats import rankdata


# Center and normalize ranks so their dot product gives Spearman correlation.
def rank_vectors(values):
    ranks = rankdata(values, axis=-1)
    centered = ranks - ranks.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    return np.divide(
        centered, norms, out=np.full_like(centered, np.nan), where=norms > 0
    )


# Calculate rank correlation, using average ranks for tied values.
def spearman(x, y):
    return np.sum(rank_vectors(x) * rank_vectors(y), axis=-1)


# Measure convergence versus confusion and cross-resolution RDM stability.
def compare(base, reduced):
    d0, q0 = base
    d1, q1 = reduced
    return spearman(d0 - d1, q1 - q0), spearman(d0, d1)
