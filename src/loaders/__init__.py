"""Dataset loaders used by the project."""

# Expose the dataset loader and RGB conversion through the package.
from .eurosat import EuroSATLoader, preprocess_rgb

# Define the public names available to package users.
__all__ = ["EuroSATLoader", "preprocess_rgb"]
