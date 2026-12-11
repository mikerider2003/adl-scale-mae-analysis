"""Run project visualizations using the shared configuration."""

import logging

from src.config import Config
from src.loaders import EuroSATLoader
from vis.plot_class_samples import create_class_samples_figure
from vis.plot_probing_results import plot_results
from vis.probing_results import log_results
from vis.plot_detail_groups import plot_detail_groups
from vis.plot_class_metrics import plot_class_metrics


def run_visualizations(config: Config) -> None:
    logger = logging.getLogger(__name__)
    dataset = EuroSATLoader(config.data_path, splits_path=config.splits_path)
    create_class_samples_figure(
        dataset, config.figures_path / "eurosat_class_samples.png", logger
    )

    results_path = config.output_path / "linear_probing"
    if (results_path / "metrics.csv").is_file():
        log_results(results_path)
        plot_results(results_path, config.figures_path / "linear_probing.png")
        plot_class_metrics(results_path, config.figures_path)
        plot_detail_groups(results_path, config.figures_path)
    else:
        logger.info("Skipping probing results: run python main.py probe first")
