"""Create and save a EuroSAT sample grid with labels above the images."""

import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.loaders import EuroSATLoader


def create_class_samples_figure(
    dataset: EuroSATLoader,
    output_path: Path,
    logger: logging.Logger,
) -> Path:
    """Save one RGB sample per class and return the figure path."""
    first_indices: dict[int, int] = {}
    for index, (_, label) in enumerate(dataset.dataset.samples):
        first_indices.setdefault(int(label), index)

    samples = []
    for label, class_name in enumerate(dataset.dataset.classes):
        if label not in first_indices:
            logger.warning("No sample found for class %s", class_name)
            continue
        sample = dataset[first_indices[label]]
        image = sample["image_rgb"].numpy().transpose(1, 2, 0)
        samples.append((class_name, image))

    if not samples:
        raise ValueError("No EuroSAT class samples were found")

    columns = min(5, len(samples))
    rows = math.ceil(len(samples) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(12, 6),
        squeeze=False,
    )
    for axis in axes.flat:
        axis.set_axis_off()
    for axis, (class_name, image) in zip(axes.flat, samples):
        axis.imshow(np.clip(image, 0, 1), interpolation="nearest")
        axis.set_title(class_name)

    figure.suptitle("EuroSAT - one sample per class")
    figure.tight_layout(h_pad=3.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path)
    plt.close(figure)
    logger.info("Saved class sample figure to %s", output_path)
    return output_path
