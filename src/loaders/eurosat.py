"""EuroSAT loader with both RGB and normalized image tensors."""

import logging
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchgeo.datasets import EuroSAT

from src.config import Config

# These RGB channel statistics follow the authors' original EuroSAT
# dataloader (mae/dataloaders/eurosat.py). The repository defines the values,
# but does not document how they were derived.
MEAN = torch.tensor([0.34436897, 0.38029233, 0.40777751]).view(3, 1, 1)
STD = torch.tensor([0.20368513, 0.13663637, 0.11484352]).view(3, 1, 1)


# Match the authors' RGB conversion before applying channel normalization.
def preprocess_rgb(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert reflectance RGB to [0, 1] RGB and normalized model input."""
    image_rgb = torch.floor(image * (254.0 / 2750.0) + 1.5).clamp(0, 255) / 255.0
    return image_rgb, (image_rgb - MEAN) / STD


# Wrap TorchGeo image decoding with the authors' sample splits and preprocessing.
class EuroSATLoader(Dataset):
    """Load EuroSAT RGB samples in converted and normalized forms.

    Each sample contains ``image_rgb`` in [0, 1], ``image`` normalized by
    ``(image_rgb - MEAN) / STD``, and the integer ``label``.
    """

    # Validate the selected split and load its RGB bands through TorchGeo.
    def __init__(
        self,
        path: str | Path,
        split: str = "train",
        splits_path: str | Path = Config().splits_path,
    ) -> None:
        path = Path(path).expanduser()
        if split not in {"train", "val"}:
            raise ValueError("Scale-MAE EuroSAT split must be 'train' or 'val'")
        split_dir = Path(splits_path)
        split_paths = self._read_scale_mae_splits(split_dir)
        logging.getLogger(type(self).__name__).info(
            "Loading EuroSAT from %s using Scale-MAE split %s",
            path,
            split_dir / f"{split}-eurosat.txt",
        )
        self.dataset = EuroSAT(
            root=str(path),
            split=split,
            bands=("B04", "B03", "B02"),
            download=True,
        )
        self._apply_custom_split(path, split_paths[split])

    # Read safe, unique split entries and ensure training and validation do not overlap.
    @staticmethod
    def _read_scale_mae_splits(split_dir: Path) -> dict[str, list[Path]]:
        """Read and validate the authors' train and validation files."""
        split_paths: dict[str, list[Path]] = {}
        for name in ("train", "val"):
            split_file = split_dir / f"{name}-eurosat.txt"
            entries = [
                Path(line.strip()).with_suffix(".tif")
                for line in split_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if not entries or len(entries) != len(set(entries)):
                raise ValueError(f"Empty or duplicate entries in {split_file}")
            if any(
                p.is_absolute() or len(p.parts) != 2 or ".." in p.parts for p in entries
            ):
                raise ValueError(f"Expected class/image paths in {split_file}")
            split_paths[name] = entries
        if set(split_paths["train"]) & set(split_paths["val"]):
            raise ValueError("Scale-MAE EuroSAT train and validation splits overlap")
        return split_paths

    def _apply_custom_split(self, path: Path, entries: list[Path]) -> None:
        # Keep TorchGeo's download, band selection, and image decoding, but
        # replace its ImageFolder index with the authors' split and ordering.
        image_root = path / self.dataset.base_dir
        samples = []
        for relative_path in entries:
            image_path = image_root / relative_path
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            label = self.dataset.class_to_idx[relative_path.parts[0]]
            samples.append((str(image_path), label))
        # Keep TorchGeo's sample list and label index synchronized with the custom split.
        self.dataset.samples = samples
        self.dataset.imgs = samples
        self.dataset.targets = [label for _, label in samples]

    # Report the number of images in the selected split.
    def __len__(self) -> int:
        return len(self.dataset)

    # Return display RGB, normalized model input, and the class label for one image.
    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.dataset[index]
        image_rgb, image = preprocess_rgb(sample["image"])
        return {
            "image_rgb": image_rgb,
            "image": image,
            "label": sample["label"],
        }
