"""Project configuration. Edit these paths to point to different locations."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    data_path: Path = Path("data")
    splits_path: Path = Path("src/mae/splits")
    output_path: Path = Path("output")
    checkpoint_path: Path = Path("checkpoints/scalemae-vitlarge-800.pth")

    @property
    def figures_path(self) -> Path:
        return self.output_path / "figures"

    @property
    def logs_path(self) -> Path:
        return self.output_path / "logs"
