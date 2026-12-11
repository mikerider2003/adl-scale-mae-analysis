"""Paper figures for representation geometry and confusion associations."""

import json
import logging
from pathlib import Path

import numpy as np
import seaborn as sns
from matplotlib.figure import Figure


# Generate RSA figures from saved correlations and class-pair changes.
@sns.axes_style("whitegrid")
@sns.plotting_context("paper", font_scale=1.2)
def plot_rsa_results(results_path: Path, figures_path: Path) -> None:
    # Load the analyzed conditions, summary correlations, and pairwise observations.
    metadata = json.loads((results_path / "metadata.json").read_text())
    scales = metadata["scales"]
    layers = metadata["layers"]
    summaries = np.genfromtxt(
        results_path / "summary.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
        ndmin=1,
    )
    observations = np.genfromtxt(
        results_path / "pairs.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
        ndmin=1,
    )
    figures_path.mkdir(parents=True, exist_ok=True)
    # Use layer 18 for example geometry plots when it is available.
    example = 18 if 18 in layers else layers[0]
    with np.load(results_path / f"scale64_layer{example}.npz") as archive:
        classes = archive["classes"]
    plot_pairwise_changes(results_path, figures_path, layers, scales[1:], classes)
    # Plot each correlation across depth with a consistent color per resolution.
    colors = dict(zip(scales[1:], sns.color_palette("colorblind", len(scales) - 1)))
    for metric, prefix, title in [
        ("rho", "rho", "Convergence and confusion"),
        ("stability_rho", "stability", "Cross-resolution RDM stability"),
    ]:
        fig = Figure(figsize=(6, 3.8), layout="constrained")
        ax = fig.subplots()
        for offset, scale in enumerate(scales[1:]):
            rows = summaries[summaries["resolution"] == scale]
            x = rows["layer"] + (offset - (len(scales) - 2) / 2) * 0.35
            sns.lineplot(
                x=x,
                y=rows[metric],
                marker="o",
                color=colors[scale],
                estimator=None,
                label=f"64 to {scale} px",
                ax=ax,
            )
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set(
            title=title,
            xlabel="Encoder layer",
            ylabel="Spearman ρ",
            ylim=(-1.05, 1.05),
            xticks=layers,
        )
        ax.legend()
        fig.savefig(
            figures_path / f"rsa_{prefix}_by_layer.png", dpi=300, bbox_inches="tight"
        )

    # Compare class geometry and convergence at the example layer.
    fig = Figure(figsize=(4.5 * len(scales), 8), layout="constrained")
    axes = fig.subplots(2, len(scales))
    for row, key, selected in [(0, "rdm", scales), (1, "convergence", scales[1:])]:
        matrices = []
        for scale in selected:
            with np.load(results_path / f"scale{scale}_layer{example}.npz") as archive:
                matrices.append(archive[key])
        # Keep heatmap limits consistent across resolutions within each metric.
        limit = max(np.max(np.abs(matrices)), 1e-12)
        for ax, scale, matrix in zip(axes[row], selected, matrices):
            sns.heatmap(
                matrix,
                ax=ax,
                cmap="RdBu_r" if row else "viridis",
                vmin=-limit if row else 0,
                vmax=limit,
                square=True,
                cbar=False,
                xticklabels=classes,
                yticklabels=classes,
            )
            ax.set_title(f"64 to {scale} px" if row else f"{scale} px")
            ax.tick_params(axis="x", labelrotation=90, labelsize=8)
            ax.tick_params(axis="y", labelrotation=0, labelsize=8)
        fig.colorbar(
            axes[row, 0].collections[0],
            ax=list(axes[row]),
            shrink=0.7,
            label="Convergence" if row else "Cosine dissimilarity",
        )
    # Hide the unused geometry panel and save the combined heatmaps.
    axes[1, -1].set_visible(False)
    fig.suptitle(f"Class geometry at encoder layer {example}")
    fig.savefig(figures_path / "rsa_geometry.png", dpi=300, bbox_inches="tight")

    # Relate convergence to confusion increase for each unique class pair.
    fig = Figure(figsize=(4.5 * (len(scales) - 1), 3.7), layout="constrained")
    axes = fig.subplots(1, len(scales) - 1, squeeze=False, sharey=True)
    for ax, scale in zip(axes[0], scales[1:]):
        rows = observations[
            (observations["layer"] == example) & (observations["resolution"] == scale)
        ]
        sns.scatterplot(
            x=rows["convergence"],
            y=100 * rows["confusion_increase"],
            color=colors[scale],
            s=25,
            alpha=0.7,
            ax=ax,
        )
        ax.set(
            title=f"Layer {example}, 64 to {scale} px",
            xlabel="Representational convergence",
        )
        ax.axhline(0, color="grey", linewidth=0.7)
        ax.axvline(0, color="grey", linewidth=0.7)
    # Express confusion changes in percentage points and save the scatter plots.
    axes[0, 0].set_ylabel("Confusion increase (percentage points)")
    fig.savefig(figures_path / "rsa_class_pairs.png", dpi=300, bbox_inches="tight")
    logging.getLogger(__name__).info("Saved RSA figures to %s", figures_path)


# Compare convergence and confusion changes side by side for every layer.
def plot_pairwise_changes(results_path, figures_path, layers, reduced_scales, classes):
    # Load change matrices and convert confusion proportions to percentage points.
    changes = {}
    diagonal = np.eye(len(classes), dtype=bool)
    for layer in layers:
        for scale in reduced_scales:
            with np.load(results_path / f"scale{scale}_layer{layer}.npz") as archive:
                changes[layer, scale] = (
                    archive["convergence"],
                    100 * archive["confusion_increase"],
                )

    # Share a range per metric across every layer and resolution comparison.
    limits = np.maximum(
        1e-12,
        np.max(
            [
                [np.abs(matrix[~diagonal]).max() for matrix in pair]
                for pair in changes.values()
            ],
            axis=0,
        ),
    )
    # Draw one figure per layer while masking self-comparisons on the diagonal.
    labels = ("Cosine distance decrease", "Confusion increase (percentage points)")
    for layer in layers:
        fig = Figure(figsize=(10, 4.8 * len(reduced_scales)), layout="constrained")
        axes = fig.subplots(len(reduced_scales), 2, squeeze=False)
        for row, scale in zip(axes, reduced_scales):
            for ax, matrix, bound, label in zip(
                row, changes[layer, scale], limits, labels
            ):
                sns.heatmap(
                    matrix,
                    ax=ax,
                    mask=diagonal,
                    cmap="RdBu_r",
                    center=0,
                    vmin=-bound,
                    vmax=bound,
                    square=True,
                    xticklabels=classes,
                    yticklabels=classes,
                    cbar_kws={"shrink": 0.8},
                )
                ax.set_title(f"64 → {scale} px · {label}")
                ax.tick_params(axis="x", labelrotation=90, labelsize=8)
                ax.tick_params(axis="y", labelrotation=0, labelsize=8)
        # Save the completed pairwise comparison for this encoder layer.
        fig.suptitle(
            f"Representational convergence and pairwise confusion · layer {layer}"
        )
        fig.savefig(
            figures_path / f"rsa_pairwise_changes_layer{layer}.png",
            dpi=300,
            bbox_inches="tight",
        )
