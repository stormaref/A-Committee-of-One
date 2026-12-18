"""Pre-activation ResNet (He et al."""

from typing import List, Type, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _shortcut(in_planes: int, out_planes: int, stride: int, resnet_d: bool) -> nn.Sequential:
    """Projection shortcut for a block that changes shape."""
    if resnet_d and stride != 1:
        return nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=stride, ceil_mode=True, count_include_pad=False),
            nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=1, bias=False),
        )
    return nn.Sequential(nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False))


class PreActBlock(nn.Module):
    """Pre-activation basic block (expansion 1) for ResNet-9/18/34."""

    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1, resnet_d: bool = False):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = _shortcut(in_planes, self.expansion * planes, stride, resnet_d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out) if hasattr(self, "shortcut") else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        return out + shortcut


class PreActBottleneck(nn.Module):
    """Pre-activation bottleneck block (expansion 4) for ResNet-50/101/152."""

    expansion = 4

    def __init__(self, in_planes: int, planes: int, stride: int = 1, resnet_d: bool = False):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = _shortcut(in_planes, self.expansion * planes, stride, resnet_d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out) if hasattr(self, "shortcut") else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out = self.conv3(F.relu(self.bn3(out)))
        return out + shortcut


class PreActResNet(nn.Module):
    """Pre-activation ResNet for 32x32 images."""

    def __init__(
        self,
        block: Type[Union[PreActBlock, PreActBottleneck]],
        num_blocks: List[int],
        num_classes: int = 10,
        final_bn: bool = True,
        resnet_d: bool = False,
    ):
        super().__init__()
        self.in_planes = 64
        self.resnet_d = resnet_d
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.final_act = (
            nn.Sequential(nn.BatchNorm2d(512 * block.expansion), nn.ReLU(inplace=True))
            if final_bn else nn.Identity()
        )
        self.layer5 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s, resnet_d=self.resnet_d))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.final_act(out)
        out = self.layer5(out)
        return self.linear(out)


def PreActResNet9(num_class: int = 10, **kwargs) -> PreActResNet:
    return PreActResNet(PreActBlock, [1, 1, 1, 1], num_classes=num_class, **kwargs)


def PreActResNet18(num_class: int = 10, **kwargs) -> PreActResNet:
    return PreActResNet(PreActBlock, [2, 2, 2, 2], num_classes=num_class, **kwargs)


def PreActResNet34(num_class: int = 10, **kwargs) -> PreActResNet:
    return PreActResNet(PreActBlock, [3, 4, 6, 3], num_classes=num_class, **kwargs)


def PreActResNet50(num_class: int = 10, **kwargs) -> PreActResNet:
    return PreActResNet(PreActBottleneck, [3, 4, 6, 3], num_classes=num_class, **kwargs)


def PreActResNet101(num_class: int = 10, **kwargs) -> PreActResNet:
    return PreActResNet(PreActBottleneck, [3, 4, 23, 3], num_classes=num_class, **kwargs)


def PreActResNet152(num_class: int = 10, **kwargs) -> PreActResNet:
    return PreActResNet(PreActBottleneck, [3, 8, 36, 3], num_classes=num_class, **kwargs)
