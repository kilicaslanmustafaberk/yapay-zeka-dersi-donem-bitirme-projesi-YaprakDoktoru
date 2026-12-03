"""The three models of the project, built by name.

    simple_cnn       our own small CNN, trained from scratch   (added in step 2.2)
    mobilenet_v2     ImageNet pre-trained, transfer learning   (details in step 3.1)
    efficientnet_b0  ImageNet pre-trained, transfer learning   (details in step 3.1)
"""

import torch
from torchvision import models

MODEL_NAMES = ("simple_cnn", "mobilenet_v2", "efficientnet_b0")


def build_model(name: str, num_classes: int, pretrained: bool = False) -> torch.nn.Module:
    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
    elif name == "simple_cnn":
        raise NotImplementedError("simple_cnn is designed in step 2.2")
    else:
        raise ValueError(f"unknown model {name!r}, choose from {MODEL_NAMES}")
    # The last layer of both networks predicts the 1000 ImageNet classes:
    # replace it with a new layer for our classes.
    last = model.classifier[-1]
    model.classifier[-1] = torch.nn.Linear(last.in_features, num_classes)
    return model
