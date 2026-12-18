"""WideResNet (Zagoruyko & Komodakis 2016) for the downstream classifier."""

import torch.nn as nn
import torch.nn.functional as F


class WideBasic(nn.Module):
    """Pre-activation basic block with a widen-multiplied channel count."""

    def __init__(self, in_planes: int, planes: int, stride: int, drop: float = 0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.drop = drop
        self.equal_shape = in_planes == planes and stride == 1
        self.shortcut = (None if self.equal_shape else
                         nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False))

    def forward(self, x):
        out = F.relu(self.bn1(x))
        identity = x if self.equal_shape else self.shortcut(out)
        out = self.conv1(out)
        out = F.relu(self.bn2(out))
        if self.drop > 0:
            out = F.dropout(out, p=self.drop, training=self.training)
        return self.conv2(out) + identity


class WideResNet(nn.Module):
    """WRN-`depth`-`widen`."""

    def __init__(self, depth: int = 28, widen: int = 10, num_class: int = 10,
                 drop: float = 0.0, in_channels: int = 3):
        super().__init__()
        if (depth - 4) % 6 != 0:
            raise ValueError(f"WideResNet depth must be 6n+4, got {depth}")
        n = (depth - 4) // 6
        widths = [16, 16 * widen, 32 * widen, 64 * widen]

        self.conv1 = nn.Conv2d(in_channels, widths[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.layer1 = self._make_layer(widths[0], widths[1], n, 1, drop)
        self.layer2 = self._make_layer(widths[1], widths[2], n, 2, drop)
        self.layer3 = self._make_layer(widths[2], widths[3], n, 2, drop)
        self.final_act = nn.Sequential(nn.BatchNorm2d(widths[3]), nn.ReLU(inplace=True))
        self.linear = nn.Linear(widths[3], num_class)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    @staticmethod
    def _make_layer(in_planes: int, planes: int, blocks: int, stride: int, drop: float):
        layers = [WideBasic(in_planes, planes, stride, drop)]
        layers += [WideBasic(planes, planes, 1, drop) for _ in range(blocks - 1)]
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.layer3(self.layer2(self.layer1(self.conv1(x))))
        out = self.final_act(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.linear(out)


def WideResNet16_2(num_class: int = 10, **kw) -> WideResNet:
    return WideResNet(16, 2, num_class, **kw)


def WideResNet16_4(num_class: int = 10, **kw) -> WideResNet:
    return WideResNet(16, 4, num_class, **kw)


def WideResNet28_4(num_class: int = 10, **kw) -> WideResNet:
    return WideResNet(28, 4, num_class, **kw)


def WideResNet16_8(num_class: int = 10, **kw) -> WideResNet:
    return WideResNet(16, 8, num_class, **kw)


def WideResNet28_2(num_class: int = 10, **kw) -> WideResNet:
    return WideResNet(28, 2, num_class, **kw)


def WideResNet28_10(num_class: int = 10, **kw) -> WideResNet:
    return WideResNet(28, 10, num_class, **kw)


def WideResNet40_4(num_class: int = 10, **kw) -> WideResNet:
    return WideResNet(40, 4, num_class, **kw)
