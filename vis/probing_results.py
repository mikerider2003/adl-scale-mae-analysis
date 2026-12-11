"""Log saved probe metrics for the visualize command."""

import csv
import logging
from pathlib import Path


# Print saved probe scores in a consistent condition order.
def log_results(results_path: Path) -> None:
    """Display one row per completed resolution and encoder layer."""
    logger = logging.getLogger(__name__)
    # Require a saved metrics file before preparing the display.
    metrics_path = results_path / "metrics.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"No results found at {metrics_path}. Run python main.py probe first."
        )

    # Load all completed probe measurements.
    with metrics_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    if not rows:
        logger.info("No completed probe results found.")
        return

    # Order resolutions from largest to smallest, then order encoder layers.
    rows.sort(key=lambda row: (-float(row["scale"]), float(row["layer"])))

    # Format the scores and selected regularization strengths for logging.
    lines = [
        f"Results: {metrics_path}",
        f"{'Resolution':>10}  {'Layer':>5}  {'Accuracy':>9}  {'Macro-F1':>9}  {'C':>8}",
        "-" * 49,
    ]

    for row in rows:
        lines.append(
            f"{int(float(row['scale'])):>8}px  "
            f"{int(float(row['layer'])):>5}  "
            f"{float(row['accuracy']):>9.2%}  "
            f"{float(row['macro_f1']):>9.4f}  "
            f"{float(row['C']):>8g}"
        )

    # Write the complete results display as one log message.
    logger.info("\n%s", "\n".join(lines))
