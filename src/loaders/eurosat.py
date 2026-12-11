"""EuroSAT loader with both RGB and normalized image tensors."""

import logging
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchgeo.datasets import EuroSAT

# These RGB channel statistics follow the authors' original EuroSAT
# dataloader (mae/dataloaders/eurosat.py). The repository defines the values,
# but does not document how they were derived.
MEAN = torch.tensor([0.34436897, 0.38029233, 0.40777751]).view(3, 1, 1)
STD = torch.tensor([0.20368513, 0.13663637, 0.11484352]).view(3, 1, 1)


class EuroSATLoader(Dataset):
    """Load EuroSAT RGB samples in converted and normalized forms.

    Each sample contains ``image_rgb`` in [0, 1], ``image`` normalized by
    ``(image_rgb - MEAN) / STD``, and the integer ``label``.
    """

    def __init__(
        self,
        path: str | Path = Path(__file__).parents[2] / "data",
    ) -> None:
        path = Path(path).expanduser().resolve()
        logging.getLogger(__name__).info(
            "Loading EuroSAT from %s (downloads enabled if data is missing)", path
        )
        self.dataset = EuroSAT(
            root=str(path),
            split="train",
            bands=("B04", "B03", "B02"),
            download=True,
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.dataset[index]
        # Match the authors' conversion from reflectance to 8-bit RGB, then [0, 1].
        image_rgb = torch.floor(sample["image"] * (254.0 / 2750.0) + 1.5)
        image_rgb = image_rgb.clamp(0, 255) / 255.0
        return {
            "image_rgb": image_rgb,
            "image": (image_rgb - MEAN) / STD,
            "label": sample["label"],
        }
