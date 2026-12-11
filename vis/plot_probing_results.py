"""Plot saved probe metrics without loading the encoder."""

import argparse
import csv
import logging
from pathlib import Path

from src.config import Config


# Compare saved accuracy and macro-F1 across layers and resolutions.
def plot_results(results_path: Path, output_path: Path) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    # Read completed probe scores without loading encoder features.
    with (results_path / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    if not rows:
        raise ValueError("No completed probe results found")

    scales = sorted({int(float(row["scale"])) for row in rows}, reverse=True)
    layers = sorted({int(float(row["layer"])) for row in rows})

    # Choose shared score limits with enough room around the plotted values.
    scores = [float(row[metric]) for row in rows for metric in ("accuracy", "macro_f1")]
    padding = max((max(scores) - min(scores)) * 0.15, 0.005)
    limits = (max(0, min(scores) - padding), min(1, max(scores) + padding))

    with sns.axes_style("whitegrid"), sns.plotting_context("paper", font_scale=1.2):
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = sns.color_palette("colorblind", len(scales))

        # Use color for resolution and line style for the evaluation metric.
        for scale, color in zip(scales, colors):
            selected = sorted(
                [row for row in rows if int(float(row["scale"])) == scale],
                key=lambda row: float(row["layer"]),
            )
            for metric, linestyle in (("accuracy", "-"), ("macro_f1", "--")):
                sns.lineplot(
                    x=[int(float(row["layer"])) for row in selected],
                    y=[float(row[metric]) for row in selected],
                    marker="o",
                    color=color,
                    linestyle=linestyle,
                    legend=False,
                    estimator=None,
                    ax=ax,
                )

        # Format the percentage axis and explain both visual encodings.
        ax.set(xlabel="Encoder layer", ylabel="Score", ylim=limits)
        ax.set_xticks(layers)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.legend(
            handles=[
                Line2D([], [], color=color, label=f"{scale}px")
                for scale, color in zip(scales, colors)
            ] + [
                Line2D([], [], color="0.3", linestyle="-", label="Accuracy"),
                Line2D([], [], color="0.3", linestyle="--", label="Macro-F1"),
            ],
            loc="upper left",
            fontsize=9,
            title_fontsize=10,
        )
        # Save the finished probe comparison and release the figure.
        fig.suptitle("Linear probing under reduced image detail")
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    logging.getLogger(__name__).info("Saved plot to %s", output_path)


# Allow the probe figure to be generated as a standalone command.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-path", type=Path, default=Config().output_path / "linear_probing"
    )
    parser.add_argument(
        "--output-path", type=Path, default=Config().figures_path / "linear_probing.png"
    )
    args = parser.parse_args()

    # Report missing or invalid results as a command-line error.
    try:
        plot_results(args.results_path, args.output_path)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")


# Run the standalone plotting command when this file is executed directly.
if __name__ == "__main__":
    main()
