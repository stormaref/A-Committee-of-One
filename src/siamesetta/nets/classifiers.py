"""Downstream classifier architectures: the 32x32 registry FinalModelTester builds from."""

from typing import Tuple

import torch.nn as nn
from torchvision import models

from .preact import PreActResNet9, PreActResNet18, PreActResNet34, PreActResNet50, PreActResNet101, PreActResNet152
from .wide_resnet import (WideResNet16_2, WideResNet16_4, WideResNet16_8,
                          WideResNet28_2, WideResNet28_4, WideResNet28_10,
                          WideResNet40_4)

_PREACT_ARCHS = {
    "preactresnet9": PreActResNet9,
    "preactresnet18": PreActResNet18,
    "preactresnet34": PreActResNet34,
    "preactresnet50": PreActResNet50,
    "preactresnet101": PreActResNet101,
    "preactresnet152": PreActResNet152,
}

_WRN_ARCHS = {
    "wrn-16-2": WideResNet16_2,
    "wrn-16-4": WideResNet16_4,
    "wrn-16-8": WideResNet16_8,
    "wrn-28-2": WideResNet28_2,
    "wrn-28-4": WideResNet28_4,
    "wrn-28-10": WideResNet28_10,
    "wrn-40-4": WideResNet40_4,
}

_TORCHVISION_ARCHS = {
    "resnet18": (models.resnet18, "ResNet18_Weights"),
    "resnet34": (models.resnet34, "ResNet34_Weights"),
    "resnet50": (models.resnet50, "ResNet50_Weights"),
}

DOWNSTREAM_ARCHS: Tuple[str, ...] = (tuple(_PREACT_ARCHS) + tuple(_WRN_ARCHS)
                                    + tuple(_TORCHVISION_ARCHS))

ARCH_GRID: Tuple[str, ...] = (
    "preactresnet18", "preactresnet34", "preactresnet50",
    "resnet18", "resnet34", "resnet50",
)


def _adapt_resnet_32x32(net: nn.Module, num_classes: int) -> nn.Module:
    """Torchvision resnet -> 32x32 classifier, the same swap SiameseNetwork makes."""
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net


def build_classifier(arch: str = "preactresnet34", num_classes: int = 10,
                     final_bn: bool = True, resnet_d: bool = False,
                     pretrained: bool = False, dropout: float = 0.0) -> nn.Module:
    """The downstream classifier named by `arch`, sized for 32x32 and `num_classes`."""
    if arch in _PREACT_ARCHS:
        return _PREACT_ARCHS[arch](num_class=num_classes, final_bn=final_bn,
                                   resnet_d=resnet_d)
    if arch in _WRN_ARCHS:
        if resnet_d:
            raise ValueError(
                f"resnet_d does not apply to {arch!r}: WideResNet's shortcut is a plain 1x1 "
                "and the ResNet-D variant is not defined for it; set resnet_d=False")
        return _WRN_ARCHS[arch](num_class=num_classes, drop=dropout)
    if arch in _TORCHVISION_ARCHS:
        if resnet_d:
            raise ValueError(
                f"resnet_d is not implemented for {arch!r} (pre-activation archs only); "
                "set resnet_d=False or choose a preactresnet* arch")
        constructor, weights_enum = _TORCHVISION_ARCHS[arch]
        weights = getattr(models, weights_enum).IMAGENET1K_V1 if pretrained else None
        return _adapt_resnet_32x32(constructor(weights=weights), num_classes)
    raise ValueError(
        f"unknown downstream arch {arch!r}; expected one of {sorted(DOWNSTREAM_ARCHS)}")
