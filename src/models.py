"""The three models of the project, built by name.

    simple_cnn       our own small CNN, trained from scratch   (step 2.2)
    mobilenet_v2     ImageNet pre-trained, transfer learning   (details in step 3.1)
    efficientnet_b0  ImageNet pre-trained, transfer learning   (details in step 3.1)
"""

import torch
from torch import nn
from torchvision import models

MODEL_NAMES = ("simple_cnn", "mobilenet_v2", "efficientnet_b0")


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """One block: 3x3 convolution -> batch norm -> ReLU -> 2x2 max pool.

    The convolution keeps the picture size (padding=1); the pool halves it.
    The convolution has no bias because batch norm right after it adds its own.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class SimpleCNN(nn.Module):
    """Our own small CNN (design b, chosen by the team on 3 Dec 2026).

    Shapes for a 224x224 picture (height x width x channels):
        224x224x3 -> block1 -> 112x112x32 -> block2 -> 56x56x64
                  -> block3 -> 28x28x128  -> block4 -> 14x14x256
                  -> global average pool -> 256 -> dropout -> linear -> num_classes
    """

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)  # each of the 256 maps -> its average
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_model(name: str, num_classes: int, pretrained: bool = False) -> torch.nn.Module:
    if name == "simple_cnn":
        if pretrained:
            raise ValueError("simple_cnn is trained from scratch, it has no pre-trained weights")
        return SimpleCNN(num_classes)
    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
    else:
        raise ValueError(f"unknown model {name!r}, choose from {MODEL_NAMES}")
    # The last layer of both networks predicts the 1000 ImageNet classes:
    # replace it with a new layer for our classes.
    last = model.classifier[-1]
    model.classifier[-1] = torch.nn.Linear(last.in_features, num_classes)
    return model
