from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_grayscale_image(path: str | Path, size: int = 224) -> torch.Tensor:
    """Load a preprocessed radiograph as a normalized NCHW tensor."""
    image = Image.open(path).convert("L").resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0).unsqueeze(0)

