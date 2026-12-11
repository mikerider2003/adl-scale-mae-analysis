"""Per-class recall and resolution-related recall losses from saved probes."""

import csv
import json
import logging
import math
from pathlib import Path


def plot_class_metrics(results_path: Path, figures_path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    logger = logging.getLogger(__name__)
    with (results_path / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    if not rows:
        logger.info("Skipping per-class plots: no completed probes")
        return

    recalls = {}
    classes = None
    for row in rows:
        scale, layer = int(float(row["scale"])), int(float(row["layer"]))
        path = results_path / f"scale{scale}_layer{layer}.json"
        report = json.loads(path.read_text(encoding="utf-8"))["report"]
        names = [name for name, value in report.items()
                 if isinstance(value, dict) and "recall" in value and "precision" in value]
        if classes is None:
            classes = names
        if set(names) != set(classes):
            raise ValueError(f"Inconsistent class names in {path}")
        recalls[scale, layer] = [100 * report[name]["recall"] for name in classes]

    scales = sorted({scale for scale, _ in recalls}, reverse=True)
    layers = sorted({layer for _, layer in recalls})
    figures_path.mkdir(parents=True, exist_ok=True)

    with sns.axes_style("white"), sns.plotting_context("paper", font_scale=1.1):
        columns = min(2, len(layers))
        fig, axes = plt.subplots(
            math.ceil(len(layers) / columns), columns,
            figsize=(12, 4.5 * math.ceil(len(layers) / columns)), squeeze=False,
        )
        minimum = min(min(values) for values in recalls.values())
        for ax, layer in zip(axes.flat, layers):
            values = np.array([
                recalls.get((scale, layer), [np.nan] * len(classes)) for scale in scales
            ]).T
            sns.heatmap(
                values, ax=ax, annot=True, fmt=".1f", cmap="YlGnBu",
                vmin=minimum, vmax=100, xticklabels=[f"{s}px" for s in scales],
                yticklabels=classes, cbar_kws={"label": "Recall (%)"},
            )
            ax.set(title=f"Layer {layer}", xlabel="Effective resolution", ylabel="")
            ax.tick_params(axis="y", rotation=0)
        for ax in list(axes.flat)[len(layers):]:
            ax.set_visible(False)
        fig.suptitle("Per-class recall under reduced image detail")
        fig.tight_layout()
        destination = figures_path / "linear_probing_class_recall.png"
        fig.savefig(destination, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved plot to %s", destination)

        paired_layers = [layer for layer in layers if (64, layer) in recalls and (16, layer) in recalls]
        if not paired_layers:
            logger.info("Skipping recall-drop plot: no paired 64px and 16px results")
            return

        drops = np.array([
            np.array(recalls[64, layer]) - np.array(recalls[16, layer])
            for layer in paired_layers
        ]).T
        bound = max(float(np.abs(drops).max()), 0.1)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            drops, ax=ax, annot=True, fmt="+.1f", cmap="RdBu_r",
            center=0, vmin=-bound, vmax=bound,
            xticklabels=paired_layers, yticklabels=classes,
            cbar_kws={"label": "Recall loss (percentage points)"},
        )
        ax.set(title="Recall loss: 64px minus 16px", xlabel="Encoder layer", ylabel="")
        ax.tick_params(axis="y", rotation=0)
        fig.tight_layout()
        destination = figures_path / "linear_probing_class_recall_drop.png"
        fig.savefig(destination, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved plot to %s", destination)
