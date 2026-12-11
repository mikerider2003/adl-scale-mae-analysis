import argparse
import logging

from src.config import Config

config = Config()


def setup_logging() -> logging.Logger:
    """Log to the terminal and ``output/logs/main.log``."""
    config.logs_path.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                config.logs_path / "main.log", mode="w", encoding="utf-8"
            ),
        ],
        force=True,
    )
    return logging.getLogger(__name__)


def load_data(logger: logging.Logger) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    from src.loaders import EuroSATLoader

    dataset = EuroSATLoader(config.data_path, splits_path=config.splits_path)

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
    image_path = config.figures_path / "eurosat_sample.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(image_path)
    logger.info("Saved sample visualization to %s", image_path)
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale-MAE project commands")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("load", help="Load and preview a EuroSAT sample")
    commands.add_parser("visualize", help="Save class sample and available probing figures")
    reproduce = commands.add_parser(
        "reproduce", help="Evaluate the checkpoint on EuroSAT"
    )
    reproduce.add_argument("--scales", type=int, nargs="+", default=[16, 32, 64])
    reproduce.add_argument("--base-resolution", type=float, default=1.0)
    reproduce.add_argument("--gsd", action="store_true")
    reproduce.add_argument("--batch-size", type=int, default=32)
    reproduce.add_argument("--workers", type=int, default=4)
    probe = commands.add_parser("probe", help="Train frozen encoder linear probes")
    probe.add_argument("--scales", type=int, nargs="+", default=[64, 32, 16])
    probe.add_argument("--layers", type=int, nargs="+", default=[6, 12, 18, 24])
    probe.add_argument("--batch-size", type=int, default=32)
    probe.add_argument("--workers", type=int, default=4)
    probe.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    logger = setup_logging()
    if args.command == "probe":
        from src.linear_probing.run import run

        run(config, args)
    elif args.command == "visualize":
        from vis.run import run_visualizations

        run_visualizations(config)
    elif args.command == "load":
        load_data(logger)
    elif args.command == "reproduce":
        from src.reproduction.eval_eurosat_mps import evaluate_eurosat

        evaluate_eurosat(
            config,
            logger,
            args.scales,
            args.base_resolution,
            args.gsd,
            args.batch_size,
            args.workers,
        )


if __name__ == "__main__":
    main()
