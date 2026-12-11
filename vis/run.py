"""Run project visualizations using the shared configuration."""

import logging

from src.config import Config
from src.loaders import EuroSATLoader
from vis.plot_class_samples import create_class_samples_figure


def run_visualizations(config: Config) -> None:
    logger = logging.getLogger(__name__)
    dataset = EuroSATLoader(config.data_path)
    create_class_samples_figure(
        dataset, config.figures_path / "eurosat_class_samples.png", logger
    )
