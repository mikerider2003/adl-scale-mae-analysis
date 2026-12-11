"""Compare recall losses for exploratory visual-detail class groups."""

import csv
import json
import logging
from pathlib import Path

# Define the exploratory class groups used to assess sensitivity to detail.
DETAIL_GROUPS = {
    "Higher detail": ("Residential", "PermanentCrop", "Highway"),
    "Lower detail": (
        "SeaLake",
        "Forest",
        "AnnualCrop",
        "Industrial",
        "River",
        "Pasture",
        "HerbaceousVegetation",
    ),
}


# Compare group-average and individual recall losses across encoder layers.
def plot_detail_groups(results_path: Path, figures_path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    # Find layers with saved results at both 64 and 16 pixels.
    logger = logging.getLogger(__name__)
    with (results_path / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        conditions = {
            (int(float(row["scale"])), int(float(row["layer"])))
            for row in csv.DictReader(stream)
        }
    layers = sorted(
        layer
        for scale, layer in conditions
        if scale == 64 and (16, layer) in conditions
    )
    if not layers:
        logger.info("Skipping detail groups: no paired 64px and 16px results")
        return

    # Calculate each class recall loss in percentage points within its group.
    losses = {group: [] for group in DETAIL_GROUPS}
    for layer in layers:
        reports = {
            scale: json.loads(
                (results_path / f"scale{scale}_layer{layer}.json").read_text(
                    encoding="utf-8"
                )
            )["report"]
            for scale in (64, 16)
        }
        for group, classes in DETAIL_GROUPS.items():
            losses[group].append(
                [
                    100 * (reports[64][name]["recall"] - reports[16][name]["recall"])
                    for name in classes
                ]
            )

    # Show faint class curves alongside the bold group-average curves.
    with sns.axes_style("whitegrid"), sns.plotting_context("paper", font_scale=1.2):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for (group, classes), color in zip(
            DETAIL_GROUPS.items(), sns.color_palette("colorblind", len(DETAIL_GROUPS))
        ):
            values = np.asarray(losses[group])
            for index in range(len(classes)):
                ax.plot(layers, values[:, index], color=color, alpha=0.25, linewidth=1)
            sns.lineplot(
                x=layers,
                y=values.mean(axis=1),
                color=color,
                marker="o",
                linewidth=2.5,
                estimator=None,
                label=f"{group} (n={len(classes)})",
                ax=ax,
            )

        # Label the group comparison and save the completed figure.
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        ax.set(
            title="Recall loss by exploratory visual-detail group",
            xlabel="Encoder layer",
            ylabel="Recall at 64px − recall at 16px (percentage points)",
        )
        ax.set_xticks(layers)
        ax.legend(title="Bold: class mean · faint: individual classes", fontsize=10)
        fig.tight_layout()
        figures_path.mkdir(parents=True, exist_ok=True)
        destination = figures_path / "linear_probing_detail_groups.png"
        fig.savefig(destination, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved plot to %s", destination)
