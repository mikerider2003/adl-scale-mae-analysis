"""Plot saved probe metrics without loading the encoder."""

import argparse
import csv
import logging
from pathlib import Path

from src.config import Config


def plot_results(results_path: Path, output_path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import seaborn as sns

    with (results_path / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    if not rows:
        raise ValueError("No completed probe results found")

    scales = sorted({int(float(row["scale"])) for row in rows}, reverse=True)
    layers = sorted({int(float(row["layer"])) for row in rows})

    scores = [float(row[metric]) for row in rows for metric in ("accuracy", "macro_f1")]
    padding = max((max(scores) - min(scores)) * 0.15, 0.005)
    limits = (max(0, min(scores) - padding), min(1, max(scores) + padding))

    with sns.axes_style("whitegrid"), sns.plotting_context("paper", font_scale=1.2):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

        for scale, color in zip(scales, sns.color_palette("colorblind", len(scales))):
            selected = sorted(
                [row for row in rows if int(float(row["scale"])) == scale],
                key=lambda row: float(row["layer"]),
            )
            for ax, metric in zip(axes, ("accuracy", "macro_f1")):
                sns.lineplot(
                    x=[int(float(row["layer"])) for row in selected],
                    y=[float(row[metric]) for row in selected],
                    marker="o", color=color, label=f"{scale}px",
                    estimator=None, ax=ax,
                )

        for ax, title in zip(axes, ("Accuracy", "Macro-F1")):
            ax.set(title=title, xlabel="Encoder layer", ylim=limits)
            ax.set_xticks(layers)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
            ax.legend(
                title="Effective resolution", loc="upper left",
                fontsize=9, title_fontsize=10,
            )

        axes[0].set_ylabel("Score")
        fig.suptitle("Linear probing under reduced image detail")
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    logging.getLogger(__name__).info("Saved plot to %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-path", type=Path, default=Config().output_path / "linear_probing")
    parser.add_argument("--output-path", type=Path, default=Config().figures_path / "linear_probing.png")
    args = parser.parse_args()

    try:
        plot_results(args.results_path, args.output_path)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
