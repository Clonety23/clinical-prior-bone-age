import torch
from torch import nn
from torchvision.models import resnet18

from .prior_bank import ClinicalPriorBank


class MultiScaleAttention(nn.Module):
    """Compact public multi-scale attention block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(channels // 8, 32)
        self.branch3 = nn.Sequential(
            nn.Conv2d(channels, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.branch5 = nn.Sequential(
            nn.Conv2d(channels, hidden, 5, padding=2, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(hidden * 2, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        weights = self.gate(torch.cat((self.branch3(features), self.branch5(features)), dim=1))
        return features + features * weights


class ClinicalPriorRegressor(nn.Module):
    """Reference inference model with prototype-based prior selection."""

    feature_dim = 512

    def __init__(self) -> None:
        super().__init__()
        backbone = resnet18(weights=None)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])
        self.attention = MultiScaleAttention(self.feature_dim)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.regressor = nn.Linear(self.feature_dim, 1)

    def _encode(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature_map = self.encoder(images)
        features = self.pool(feature_map).flatten(1)
        return feature_map, features

    def forward(
        self,
        images: torch.Tensor,
        prior_bank: ClinicalPriorBank,
    ) -> dict[str, torch.Tensor]:
        if images.ndim != 4 or images.shape[1] not in (1, 3):
            raise ValueError("images must have shape [batch, 1|3, height, width]")
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)

        _, selection_features = self._encode(images)
        prior, group_index, similarities = prior_bank.select(
            selection_features,
            image_size=images.shape[-2:],
        )

        guided_images = images * prior
        feature_map, _ = self._encode(guided_images)
        feature_map = self.attention(feature_map)
        prediction = self.regressor(self.pool(feature_map).flatten(1)).squeeze(1)

        return {
            "prediction": prediction,
            "group_index": group_index,
            "similarities": similarities,
            "prior": prior,
        }

