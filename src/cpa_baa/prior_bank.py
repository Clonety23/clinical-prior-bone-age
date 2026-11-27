from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ClinicalPriorBank(nn.Module):
    """Developmental prototypes and their corresponding attention maps."""

    def __init__(self, prototypes: torch.Tensor, attention_maps: torch.Tensor) -> None:
        super().__init__()

        if prototypes.ndim != 2:
            raise ValueError("prototypes must have shape [groups, features]")
        if attention_maps.ndim == 3:
            attention_maps = attention_maps.unsqueeze(1)
        if attention_maps.ndim != 4 or attention_maps.shape[1] != 1:
            raise ValueError("attention_maps must have shape [groups, 1, height, width]")
        if prototypes.shape[0] != attention_maps.shape[0]:
            raise ValueError("prototype and attention-map group counts must match")

        self.register_buffer("prototypes", F.normalize(prototypes.float(), dim=1))
        self.register_buffer("attention_maps", attention_maps.float().clamp(0, 1))

    @classmethod
    def from_npz(cls, path: str | Path) -> "ClinicalPriorBank":
        with np.load(path, allow_pickle=False) as data:
            if "prototypes" not in data or "attention_maps" not in data:
                raise ValueError("prior bank must contain prototypes and attention_maps")
            prototypes = torch.from_numpy(data["prototypes"])
            attention_maps = torch.from_numpy(data["attention_maps"])
        return cls(prototypes, attention_maps)

    def select(
        self,
        features: torch.Tensor,
        image_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError("features must have shape [batch, features]")
        if features.shape[1] != self.prototypes.shape[1]:
            raise ValueError(
                f"feature dimension {features.shape[1]} does not match "
                f"prototype dimension {self.prototypes.shape[1]}"
            )

        similarities = F.normalize(features, dim=1) @ self.prototypes.T
        group_index = similarities.argmax(dim=1)
        maps = self.attention_maps.index_select(0, group_index)
        maps = F.interpolate(maps, size=image_size, mode="bilinear", align_corners=False)
        return maps, group_index, similarities

