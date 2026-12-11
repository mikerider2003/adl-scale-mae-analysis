import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.loaders import EuroSATLoader


def setup_loggin() -> logging.Logger:
    """Log to the terminal and ``output/main.log``."""
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "main.log", mode="w", encoding="utf-8"),
        ],
        force=True,
    )
    return logging.getLogger(__name__)


def main() -> None:
    logger = setup_loggin()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).parent / "data",
        help="EuroSAT data directory (default: ./data)",
    )
    args = parser.parse_args()

    dataset = EuroSATLoader(args.data)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    logger.info("Device: %s", device)
    logger.info("Images in training split: %s", len(dataset))
    sample = dataset[0]
    logger.info("Normalized image shape: %s", tuple(sample["image"].shape))
    rgb = sample["image_rgb"].numpy().transpose(1, 2, 0)
    plt.imshow(np.clip(rgb, 0, 1))
    plt.title(f"EuroSAT sample, label {sample['label'].item()}")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
