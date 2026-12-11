"""Per-class recall and resolution-related recall losses from saved probes."""

import csv
import json
import logging
import math
from pathlib import Path


# Plot class recall and the loss caused by reduced spatial detail.
def plot_class_metrics(results_path: Path, figures_path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    # Read the completed probe conditions and skip empty experiments.
    logger = logging.getLogger(__name__)
    with (results_path / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    if not rows:
        logger.info("Skipping per-class plots: no completed probes")
        return

    # Collect per-class recall in percent and check consistent class labels.
    recalls = {}
    classes = None
    for row in rows:
        scale, layer = int(float(row["scale"])), int(float(row["layer"]))
        path = results_path / f"scale{scale}_layer{layer}.json"
        report = json.loads(path.read_text(encoding="utf-8"))["report"]
        names = [
            name
            for name, value in report.items()
            if name not in {"macro avg", "weighted avg", "micro avg", "samples avg"}
            and isinstance(value, dict)
            and "recall" in value
            and "precision" in value
        ]
        if classes is None:
            classes = names
        if set(names) != set(classes):
            raise ValueError(f"Inconsistent class names in {path}")
        recalls[scale, layer] = [100 * report[name]["recall"] for name in classes]

    # Determine the shared resolution order and layer panels.
    scales = sorted({scale for scale, _ in recalls}, reverse=True)
    layers = sorted({layer for _, layer in recalls})
    figures_path.mkdir(parents=True, exist_ok=True)

    # Draw one recall heatmap per layer using a shared color scale.
    with sns.axes_style("white"), sns.plotting_context("paper", font_scale=1.1):
        columns = min(2, len(layers))
        fig, axes = plt.subplots(
            math.ceil(len(layers) / columns),
            columns,
            figsize=(12, 4.5 * math.ceil(len(layers) / columns)),
            squeeze=False,
        )
        minimum = min(min(values) for values in recalls.values())
        for ax, layer in zip(axes.flat, layers):
            values = np.array(
                [
                    recalls.get((scale, layer), [np.nan] * len(classes))
                    for scale in scales
                ]
            ).T
            sns.heatmap(
                values,
                ax=ax,
                annot=True,
                fmt=".1f",
                cmap="YlGnBu",
                vmin=minimum,
                vmax=100,
                xticklabels=[f"{s}px" for s in scales],
                yticklabels=classes,
                cbar_kws={"label": "Recall (%)"},
            )
            ax.set(title=f"Layer {layer}", xlabel="Effective resolution", ylabel="")
            ax.tick_params(axis="y", rotation=0)
        # Hide unused panels and save the per-class recall figure.
        for ax in list(axes.flat)[len(layers) :]:
            ax.set_visible(False)
        fig.suptitle("Per-class recall under reduced image detail")
        fig.tight_layout()
        destination = figures_path / "linear_probing_class_recall.png"
        fig.savefig(destination, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved plot to %s", destination)

        # Restrict recall-loss comparisons to layers with both endpoint resolutions.
        paired_layers = [
            layer
            for layer in layers
            if (64, layer) in recalls and (16, layer) in recalls
        ]
        if not paired_layers:
            logger.info("Skipping recall-drop plot: no paired 64px and 16px results")
            return

        # Compute percentage-point losses and rank classes by their mean loss.
        drops = np.array(
            [
                np.array(recalls[64, layer]) - np.array(recalls[16, layer])
                for layer in paired_layers
            ]
        ).T
        order = np.argsort(-drops.mean(axis=1), kind="stable")
        bound = max(float(np.abs(drops).max()), 0.1)
        # Draw the ranked recall losses with a color scale centered on zero.
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            drops[order],
            ax=ax,
            annot=True,
            fmt="+.1f",
            cmap="RdBu_r",
            center=0,
            vmin=-bound,
            vmax=bound,
            xticklabels=paired_layers,
            yticklabels=[classes[i] for i in order],
            cbar_kws={"label": "Recall loss (percentage points)"},
        )
        # Label and save the recall-loss comparison.
        ax.set(
            title="Recall loss from 64 to 16 px\nRanked by mean loss across layers",
            xlabel="Encoder layer",
            ylabel="",
        )
        ax.tick_params(axis="y", rotation=0)
        fig.tight_layout()
        destination = figures_path / "linear_probing_class_recall_drop.png"
        fig.savefig(destination, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved plot to %s", destination)
