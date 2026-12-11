"""Cosine dissimilarity for one or more matrices of class means."""

import numpy as np


# Calculate pairwise cosine distances between class centroids.
def cosine_rdm(centroids):
    # Reject centroids whose directions cannot be defined.
    norms = np.linalg.norm(centroids, axis=-1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("Undefined centroid direction")
    # Normalize centroids so dot products give cosine similarities.
    unit = centroids / norms
    rdm = np.clip(1 - unit @ unit.swapaxes(-1, -2), 0, 2)
    # Set self-distances to zero to remove floating-point rounding effects.
    diagonal = np.arange(unit.shape[-2])
    rdm[..., diagonal, diagonal] = 0
    return rdm
