"""Image-only regressors with one bone-age estimate per image."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


RESNET18_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


class BoneAgeCNN(nn.Module):
    def __init__(self, *, dropout=0.0):
        super().__init__()
        channels = (1, 16, 32, 64, 128)
        blocks = []
        for in_channels, out_channels in zip(channels, channels[1:]):
            blocks.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ))
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(channels[-1] * 4, 1)

    def forward(self, images):
        features = self.pool(self.features(images)).flatten(1)
        return self.head(self.dropout(features)).squeeze(1)


class ResNet18Regressor(nn.Module):
    def __init__(self, *, weights=RESNET18_WEIGHTS):
        super().__init__()
        self.backbone = resnet18(weights=weights)
        feature_count = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.head = nn.Linear(feature_count, 1)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images):
        with torch.no_grad():
            features = self.backbone(images)
        return self.head(features).squeeze(1)


def build_model(name, *, pretrained=True, dropout=0.0):
    if name == "cnn":
        return BoneAgeCNN(dropout=dropout)
    if name == "resnet18":
        if dropout:
            raise ValueError("Dropout is only available for the CNN.")
        return ResNet18Regressor(weights=RESNET18_WEIGHTS if pretrained else None)
    raise ValueError(f"Unknown model {name!r}.")
