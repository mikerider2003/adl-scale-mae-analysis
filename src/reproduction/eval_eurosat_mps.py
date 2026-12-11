"""Run the released Scale-MAE checkpoint on the authors' EuroSAT splits."""

import csv
import logging
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import Config
from src.loaders import EuroSATLoader
from src.mae import models_mae


# Reproduce classification scores with weighted nearest neighbours on frozen features.
def evaluate_eurosat(
    config: Config,
    logger: logging.Logger,
    scales: list[int],
    base_resolution: float = 1.0,
    use_gsd: bool = False,
    batch_size: int = 32,
    workers: int = 4,
) -> None:
    """Evaluate kNN accuracy on Scale-MAE's train and validation splits."""
    # Fail early when the pretrained checkpoint is unavailable.
    if not config.checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {config.checkpoint_path}. "
            "Set checkpoint_path in src/config.py."
        )

    # Choose the compute device and load the authors' train and validation splits.
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    train = EuroSATLoader(
        config.data_path, split="train", splits_path=config.splits_path
    )
    validation = EuroSATLoader(
        config.data_path, split="val", splits_path=config.splits_path
    )
    classes = train.dataset.classes
    logger.info(
        "EuroSAT splits loaded: %d train, %d validation, %d classes",
        len(train),
        len(validation),
        len(classes),
    )

    # Restore the released model and check for unexpected checkpoint differences.
    model = models_mae.mae_vit_large_patch16(
        fixed_output_size=224,
        target_size=[224],
        decoder_depth=3,
        independent_fcn_head=True,
        fcn_layers=2,
        fcn_dim=512,
    )
    checkpoint = torch.load(
        config.checkpoint_path, map_location="cpu", weights_only=False
    )
    result = model.load_state_dict(checkpoint.get("model", checkpoint), strict=False)
    if set(result.missing_keys) != {"mask_token_decoder"} or result.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint mismatch. Missing: {result.missing_keys}; "
            f"unexpected: {result.unexpected_keys}"
        )
    model.to(device).eval()
    logger.info("Evaluating checkpoint on %s", device)

    # Extract unit-length CLS features for one split at a direct input resolution.
    def extract(
        dataset: EuroSATLoader, split_name: str, scale: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
        features, labels = [], []
        started = time.monotonic()
        logger.info("Extracting %s features at %d px", split_name, scale)

        # Resize inputs and apply optional GSD adjustment without computing gradients.
        with torch.inference_mode():
            progress = tqdm(loader, desc=f"{split_name} {scale}px", leave=False)
            for batch in progress:
                images = F.interpolate(
                    batch["image"].to(device), (scale, scale), mode="area"
                )
                resolution = base_resolution * (224 / scale if use_gsd else 1)
                feature = model(
                    images,
                    input_res=torch.full((len(images),), resolution, device=device),
                    knn_feats=True,
                )
                features.append(F.normalize(feature, dim=1).cpu())
                labels.append(batch["label"].cpu())
                progress.set_postfix(elapsed=f"{time.monotonic() - started:.0f}s")

        logger.info(
            "Finished %s feature extraction at %d px in %.1f sec",
            split_name,
            scale,
            time.monotonic() - started,
        )
        return torch.cat(features), torch.cat(labels)

    # Evaluate each resolution independently using matching train and validation features.
    for scale in scales:
        logger.info("Starting evaluation at %d px", scale)
        scale_started = time.monotonic()
        train_features, train_labels = extract(train, "train", scale)
        val_features, val_labels = extract(validation, "validation", scale)

        correct = 0

        # Weight the 20 most similar training examples by temperature-scaled cosine similarity.
        for start in range(0, len(val_labels), 128):
            similarities = val_features[start : start + 128] @ train_features.T
            values, indices = similarities.topk(20, dim=1)
            scores = torch.zeros(len(indices), len(classes))
            scores.scatter_add_(1, train_labels[indices], (values / 0.07).exp())
            correct += (
                (scores.argmax(dim=1) == val_labels[start : start + 128]).sum().item()
            )

        logger.info(
            "RESULT scale=%d resolution=%g accuracy=%.6f (%d/%d)",
            scale,
            base_resolution * (224 / scale if use_gsd else 1),
            correct / len(val_labels),
            correct,
            len(val_labels),
        )

        # Prepare an exact result record including counts and evaluation settings.
        results_path = config.output_path / "reproduction" / "results.csv"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "scale",
            "base_resolution",
            "use_gsd",
            "input_resolution",
            "k",
            "temperature",
            "correct",
            "total",
            "accuracy",
        ]

        # Load earlier results so other evaluation settings remain available.
        existing = []
        if results_path.is_file():
            with results_path.open(newline="", encoding="utf-8") as stream:
                existing = list(csv.DictReader(stream))

        row = {
            "scale": scale,
            "base_resolution": base_resolution,
            "use_gsd": use_gsd,
            "input_resolution": base_resolution * (224 / scale if use_gsd else 1),
            "k": 20,
            "temperature": 0.07,
            "correct": correct,
            "total": len(val_labels),
            "accuracy": correct / len(val_labels),
        }

        # Replace any earlier record for this same resolution and GSD configuration.
        key = ("scale", "base_resolution", "use_gsd")
        existing = [
            saved
            for saved in existing
            if any(str(saved[field]) != str(row[field]) for field in key)
        ]

        # Save the updated results table for reporting and later reuse.
        with results_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(existing + [row])

        logger.info(
            "Scale %d px finished in %.1f sec", scale, time.monotonic() - scale_started
        )
