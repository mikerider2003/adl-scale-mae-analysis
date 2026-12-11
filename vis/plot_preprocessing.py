"""Show effective resolution changes on the same EuroSAT tiles."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from src.linear_probing.features import resize_for_probe
from src.loaders import EuroSATLoader


# Illustrate the same tiles under each effective resolution condition.
def plot_preprocessing(dataset: EuroSATLoader, destination: Path) -> None:
    # Choose the higher-detail classes and the three probe resolutions.
    classes = ("Highway", "PermanentCrop", "Residential")
    scales = (64, 32, 16)
    with sns.axes_style("white"), sns.plotting_context("paper", font_scale=1.2):
        fig, axes = plt.subplots(
            len(classes), len(scales), figsize=(5, 5.2), layout="compressed"
        )
        # Apply the probe resizing procedure to one tile from each class.
        for name, row in zip(classes, axes):
            label = dataset.dataset.class_to_idx[name]
            index = dataset.dataset.targets.index(label)
            image = dataset[index]["image_rgb"].unsqueeze(0)
            for ax, scale in zip(row, scales):
                resized = resize_for_probe(image, scale)[0].permute(1, 2, 0)
                ax.imshow(resized.numpy(), interpolation="nearest")
                ax.set(xticks=[], yticks=[])
                sns.despine(ax=ax, left=True, bottom=True)
            row[0].set_ylabel(name)
        # Label the resolution columns and save the comparison figure.
        for ax, scale in zip(axes[0], scales):
            ax.set_title(f"{scale} px")
        fig.suptitle(
            "Effective resolution of EuroSAT images\nAll inputs shown at 64 × 64 pixels"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=300, bbox_inches="tight")
        plt.close(fig)
