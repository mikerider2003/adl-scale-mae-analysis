"""Run EuroSAT RSA from completed linear probing artifacts."""

import csv
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
import sklearn

from .analysis import compare
from .confusion import load_predictions
from .rdm import cosine_rdm
from .representations import class_means, load_features, read_manifest


# Save records with a header derived from their field names.
def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


# Compare class geometry and probe confusion across resolutions.
def run(config, args, destination=None):
    # Validate the requested layers and require a 64-pixel baseline.
    scales = sorted(set(args.scales), reverse=True)
    layers = sorted(set(args.layers))
    if scales not in ([64, 32], [64, 16], [64, 32, 16]):
        raise ValueError("Select 64 px and at least one of 32 and 16 px")
    if not layers or not set(layers) <= {6, 12, 18, 24}:
        raise ValueError("Select layers from 6, 12, 18, 24")

    # Keep subset runs in separate output directories.
    root = config.output_path / "linear_probing"
    output = destination or config.output_path / "rsa"
    if layers != [6, 12, 18, 24] or len(scales) != 3:
        output /= (
            "layers_" + "-".join(map(str, layers)) + "_px_" + "-".join(map(str, scales))
        )
    output.mkdir(parents=True, exist_ok=True)

    # Match class groups and unique class pairs to the held-out manifest.
    identity, ids, labels, classes = read_manifest(root)
    groups = [np.flatnonzero(labels == c) for c in range(len(classes))]
    pairs = np.triu_indices(len(classes), 1)

    # Collect baseline matrices, comparison summaries, and class-pair records.
    baselines = {}
    observations, summaries = [], []

    # Stage results so incomplete calculations do not overwrite saved files.
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        # Load each resolution once and analyze all requested layers.
        for scale in scales:
            features = load_features(root, scale, identity, labels)
            for layer in layers:
                name = f"scale{scale}_layer{layer}"
                logging.info("Analyzing %s", name)
                x = features.get(layer)
                if x is None or x.shape != (len(ids), 1024) or not np.isfinite(x).all():
                    raise ValueError(f"{name}: missing or invalid held-out features")

                # Recover validated confusion rates and build the class-centroid RDM.
                _, confusion = load_predictions(
                    root / f"{name}.npz", ids, labels, len(classes)
                )
                centroids = class_means(x, groups)
                try:
                    rdm = cosine_rdm(centroids)
                except ValueError as exc:
                    raise ValueError(f"{name}: {exc}") from exc

                # Store each condition with its class order and sample counts.
                archive = {
                    "centroids": centroids,
                    "rdm": rdm,
                    "confusion": confusion,
                    "counts": np.array(list(map(len, groups))),
                    "classes": classes,
                }
                # Retain the original-resolution matrices for subsequent comparisons.
                if scale == 64:
                    baselines[layer] = rdm, confusion
                else:
                    # Compare distance decreases with confusion increases over unique pairs.
                    d0, q0 = baselines[layer]
                    convergence, increase = d0 - rdm, confusion - q0
                    archive.update(convergence=convergence, confusion_increase=increase)
                    rho, stability = compare(
                        (d0[pairs], q0[pairs]), (rdm[pairs], confusion[pairs])
                    )
                    # Record descriptive correlations and flag undefined rank correlations.
                    row = {
                        "layer": layer,
                        "resolution": scale,
                        "baseline": 64,
                        "pair_count": len(pairs[0]),
                        "rho": rho,
                        "status": "ok" if np.isfinite(rho) else "constant_input",
                        "stability_rho": stability,
                    }
                    summaries.append(row)
                    # Save the underlying values for every matched class pair.
                    for i, j in zip(*pairs):
                        observations.append(
                            {
                                "layer": layer,
                                "resolution": scale,
                                "class_i": classes[i],
                                "class_j": classes[j],
                                "distance_64": d0[i, j],
                                "distance_low": rdm[i, j],
                                "confusion_64": q0[i, j],
                                "confusion_low": confusion[i, j],
                                "convergence": convergence[i, j],
                                "confusion_increase": increase[i, j],
                            }
                        )

                # Write the condition matrices into the temporary results directory.
                np.savez(stage / f"{name}.npz", **archive)
            del features, x

        # Save the summary correlations and detailed pairwise observations.
        write_csv(stage / "summary.csv", summaries)
        write_csv(stage / "pairs.csv", observations)

        # Record cache provenance, analysis definitions, and library versions.
        metadata = {
            "input_identity": identity,
            "scales": scales,
            "layers": layers,
            "distance": "cosine of held-out class means in cached CLS feature space",
            "change": "distance64-distance_low; confusion_low-confusion64",
            "versions": {
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit-learn": sklearn.__version__,
            },
        }

        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2))
        # Publish the completed analysis files to the destination directory.
        for path in stage.iterdir():
            path.replace(output / path.name)

    return output
