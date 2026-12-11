"""Read the held-out portion of a trusted local probing cache."""

import hashlib
import json
import pickle

import numpy as np


# Recover the cache identity, held-out samples, and class ordering.
def read_manifest(root):
    metadata = json.loads((root / "metadata.json").read_text())
    identity = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    ids, labels = map(np.asarray, zip(*metadata["samples"]["test"]))
    classes = np.asarray(metadata["classes"])
    # Require the expected EuroSAT evaluation set and unique class labels.
    if (
        len(ids) != 5400
        or len(np.unique(ids)) != len(ids)
        or len(classes) != 10
        or len(np.unique(classes)) != len(classes)
        or not np.array_equal(np.unique(labels), np.arange(len(classes)))
    ):
        raise ValueError("Invalid held-out EuroSAT sample or class manifest")
    return identity, ids, labels, classes


# Read cached features and retain only the held-out representations.
def load_features(root, scale, identity, labels):
    path = root / f"features_{scale}.pkl"
    with path.open("rb") as stream:
        cached_identity, train, train_labels, features, held_labels = pickle.load(
            stream
        )
    del train, train_labels
    # Reject features from a different manifest or evaluation ordering.
    if cached_identity != identity or not np.array_equal(labels, held_labels):
        raise ValueError(f"{path}: incompatible manifest or evaluation labels")
    return features


# Average held-out image features within each class using double precision.
def class_means(features, groups):
    return np.stack(
        [features[group].mean(axis=0, dtype=np.float64) for group in groups]
    )
