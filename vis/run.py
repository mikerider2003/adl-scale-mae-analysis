"""Run project visualizations using the shared configuration."""

import logging

from src.config import Config
from src.loaders import EuroSATLoader
from vis.plot_class_metrics import plot_class_metrics
from vis.plot_class_samples import create_class_samples_figure
from vis.plot_detail_groups import plot_detail_groups
from vis.plot_preprocessing import plot_preprocessing
from vis.plot_probing_results import plot_results
from vis.plot_rsa_results import plot_rsa_results
from vis.probing_results import log_results


# Create the available dataset, probing, and RSA figures.
def run_visualizations(config: Config) -> None:
    logger = logging.getLogger(__name__)
    # Load the training tiles for sample and preprocessing illustrations.
    dataset = EuroSATLoader(config.data_path, splits_path=config.splits_path)
    create_class_samples_figure(
        dataset, config.figures_path / "eurosat_class_samples.png", logger
    )

    plot_preprocessing(dataset, config.figures_path / "eurosat_preprocessing.png")

    # Plot probe metrics only when saved experiment results exist.
    results_path = config.output_path / "linear_probing"
    if (results_path / "metrics.csv").is_file():
        log_results(results_path)
        plot_results(results_path, config.figures_path / "linear_probing.png")
        plot_class_metrics(results_path, config.figures_path)
        plot_detail_groups(results_path, config.figures_path)
    else:
        logger.info("Skipping probing results: run python main.py probe first")

    # Include complete RSA runs and any saved layer or resolution subsets.
    rsa_path = config.output_path / "rsa"
    for run_path in [rsa_path, *sorted(rsa_path.glob("layers_*_px_*"))]:
        if (run_path / "summary.csv").is_file():
            plot_rsa_results(
                run_path, config.figures_path / run_path.relative_to(rsa_path)
            )
