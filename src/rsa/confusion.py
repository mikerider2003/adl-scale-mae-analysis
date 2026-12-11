"""Validate saved probe predictions and recover symmetric class confusion."""

import numpy as np


# Average both directions of confusion for each class pair.
def symmetric(matrix):
    return (matrix + matrix.swapaxes(-1, -2)) / 2


# Validate held-out predictions before calculating class confusion.
def load_predictions(path, ids, labels, nclasses):
    with np.load(path) as archive:
        # Require the saved samples and labels to match the feature cache.
        if not (
            np.array_equal(archive["sample_ids"], ids)
            and np.array_equal(archive["labels"], labels)
        ):
            raise ValueError(f"{path}: held-out sample order or labels differ")
        # Reject predictions with invalid shapes or class indices.
        pred = archive["predictions"]
        if (
            pred.shape != labels.shape
            or pred.dtype.kind not in "iu"
            or np.any((pred < 0) | (pred >= nclasses))
        ):
            raise ValueError(f"{path}: invalid predictions")
        # Rebuild row-normalized confusion from the individual predictions.
        counts = np.zeros((nclasses, nclasses), dtype=int)
        np.add.at(counts, (labels, pred), 1)
        rates = counts / counts.sum(axis=1, keepdims=True)
        # Check that stored confusion matrices agree with the rebuilt values.
        if not (
            np.array_equal(counts, archive["confusion"])
            and np.allclose(rates, archive["normalized_confusion"], atol=1e-12, rtol=0)
        ):
            raise ValueError(f"{path}: saved confusion disagrees with predictions")
    return pred, symmetric(rates)
