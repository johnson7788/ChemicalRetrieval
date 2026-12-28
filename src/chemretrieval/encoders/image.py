"""Small CNN encoder for chemical structure images."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F


def load_structure_image(path: str | Path, *, image_size: int = 64) -> torch.Tensor:
    """Load a grayscale structure image as [1, image_size, image_size] in [-1,1]."""

    with Image.open(path) as image:
        gray = image.convert("L").resize((image_size, image_size))
        arr = np.asarray(gray, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).unsqueeze(0)


def load_dataset_images(
    dataset,
    data_dir: str | Path,
    *,
    image_size: int = 64,
) -> dict[str, torch.Tensor]:
    root = Path(data_dir)
    images: dict[str, torch.Tensor] = {}
    for modality in dataset.modalities:
        if modality.modality != "image":
            continue
        path = root / modality.value
        if path.exists():
            images[modality.entity_id] = load_structure_image(
                path, image_size=image_size
            )
    return images


class StructureImageEncoder(nn.Module):
    """Three-layer CNN with GroupNorm (safe for small batches)."""

    def __init__(
        self,
        output_dim: int = 64,
        hidden_dim: int = 96,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GroupNorm(8, 16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if images.ndim != 4:
            raise ValueError("images must have shape [batch, 1, H, W]")
        return self.head(self.conv(images))
