"""Log exact saved experiment values as JSON records."""

import csv
import json
import logging
from itertools import groupby


# Read saved numeric strings without changing their precision.
def read_csv(path):
    if not path.is_file():
        logging.getLogger(__name__).warning("Missing results %s", path)
        return []

    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


# Log one named record in JSON format for table preparation.
def emit(section, record):
    logging.getLogger(__name__).info(
        "%s %s", section, json.dumps(record, ensure_ascii=False)
    )


# Gather saved configuration, scores, correlations, and class-pair rankings.
def run(config):
    probe = config.output_path / "linear_probing"
    rsa = config.output_path / "rsa"

    # Read dataset and RSA metadata for the experimental configuration record.
    manifest = json.loads((probe / "metadata.json").read_text())
    metadata = json.loads((rsa / "metadata.json").read_text())

    # Report the model, data, preprocessing, and probe settings.
    emit(
        "configuration",
        {
            "model": "Frozen Scale-MAE ViT-Large",
            "dataset": "EuroSAT",
            "layers": metadata["layers"],
            "effective_resolutions_px": metadata["scales"],
            "encoder_input_px": 64,
            "patch_size_px": 16,
            "representation": "LayerNorm CLS",
            "dimensions": 1024,
            "train_images": len(manifest["samples"]["train"]),
            "evaluation_images": len(manifest["samples"]["test"]),
            "classes": manifest["classes"],
            "unique_class_pairs": 45,
            "preprocessing": manifest["preprocessing"],
            "classifier": "StandardScaler and multinomial logistic regression",
            "C_candidates": [0.001, 0.01, 0.1, 1, 10, 100],
            "tuning_fraction": 0.2,
            "tuning_seed": 42,
            "checkpoint_sha256": manifest["checkpoint"],
            "rsa": metadata,
        },
    )

    # Select reproduction scores from the direct-input evaluation protocol.
    reproduction = config.output_path / "reproduction" / "results.csv"
    saved = read_csv(reproduction) if reproduction.is_file() else []
    matching = [
        row
        for row in saved
        if float(row["base_resolution"]) == 1.0 and row["use_gsd"] == "False"
    ]
    completed = {int(row["scale"]) for row in matching}
    missing = [scale for scale in metadata["scales"] if scale not in completed]

    # Calculate only the required resolutions that have no saved kNN score.
    if missing:
        from src.reproduction.eval_eurosat_mps import evaluate_eurosat

        logger = logging.getLogger(__name__)
        logger.info("Calculating missing direct-input kNN results at %s px", missing)
        evaluate_eurosat(config, logger, missing, base_resolution=1.0, use_gsd=False)
        matching = [
            row
            for row in read_csv(reproduction)
            if float(row["base_resolution"]) == 1.0 and row["use_gsd"] == "False"
        ]

    # Emit the matching kNN scores in descending resolution order.
    for row in sorted(matching, key=lambda row: -int(row["scale"])):
        if int(row["scale"]) in metadata["scales"]:
            emit("knn_reproduction", row)

    # Report exact probe metrics for every saved condition.
    for row in read_csv(probe / "metrics.csv"):
        emit("linear_probing", row)

    # Report descriptive RSA correlations with their comparison identifiers.
    for row in read_csv(rsa / "summary.csv"):
        common = {
            key: row[key] for key in ("layer", "resolution", "baseline", "pair_count")
        }

        emit("rdm_stability", {**common, "stability_rho": row["stability_rho"]})
        emit(
            "convergence_confusion",
            {**common, "rho": row["rho"], "status": row["status"]},
        )

    # Group class-pair changes by encoder layer and reduced resolution.
    pairs = read_csv(rsa / "pairs.csv")
    pairs.sort(key=lambda row: (int(row["layer"]), -int(row["resolution"])))

    for _, group in groupby(pairs, key=lambda row: (row["layer"], row["resolution"])):
        rows = list(group)

        # Rank pairs separately by confusion increase and representational convergence.
        for section, key in (
            ("pairs_by_confusion_increase", "confusion_increase"),
            ("pairs_by_convergence", "convergence"),
        ):
            ordered = sorted(
                rows, key=lambda row: (-float(row[key]), row["class_i"], row["class_j"])
            )

            for rank, row in enumerate(ordered, 1):
                emit(section, {"rank": rank, **row})
