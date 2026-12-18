"""Siamese ResNet with a shared backbone, embedding head and classifier."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .preact import PreActResNet18, PreActResNet34
from .wide_resnet import WideResNet16_4, WideResNet28_2

TORCHVISION_BACKBONES = {
    "resnet18": (models.resnet18, "ResNet18_Weights"),
    "resnet34": (models.resnet34, "ResNet34_Weights"),
    "resnet50": (models.resnet50, "ResNet50_Weights"),
}

NATIVE_BACKBONES = {
    "preactresnet18": PreActResNet18,
    "preactresnet34": PreActResNet34,
    "wrn-16-4": WideResNet16_4,
    "wrn-28-2": WideResNet28_2,
}

BACKBONES = {**TORCHVISION_BACKBONES, **NATIVE_BACKBONES}


INPUT_SIZE = 32


def _feature_width(net: nn.Module) -> int:
    """Flattened width of the adapted backbone at INPUT_SIZE."""
    was_training = net.training
    net.eval()
    with torch.no_grad():
        width = net(torch.zeros(2, 3, INPUT_SIZE, INPUT_SIZE)).shape[1]
    net.train(was_training)
    return int(width)


class SiameseNetwork(nn.Module):
    """ResNet backbone (adapted for 32x32) -> L2-normalized embedding -> classifier."""

    def __init__(
        self,
        embedding_dim: int = 128,
        num_classes: int = 100,
        backbone: str = "resnet18",
        classifier_source: str = "embedding",
        stem_maxpool: bool = False,
        global_pool: bool = True,
        backbone_pretrained: bool = True,
    ):
        super().__init__()

        if backbone not in BACKBONES:
            raise ValueError(
                f"unknown backbone {backbone!r}; expected one of {sorted(BACKBONES)}"
            )
        if classifier_source not in {"embedding", "feature", "parallel"}:
            raise ValueError(
                f"unknown classifier_source {classifier_source!r}; "
                "expected 'embedding', 'feature' or 'parallel'"
            )
        if backbone in NATIVE_BACKBONES:
            if stem_maxpool:
                raise ValueError(
                    f"stem_maxpool=True is meaningless for {backbone!r}: it has no "
                    "ImageNet stem to remove, so the flag would silently do nothing. "
                    "It exists for the torchvision backbones only.")
            if not global_pool:
                raise ValueError(
                    f"global_pool=False is not supported for {backbone!r}: its pooling "
                    "is inside forward(), not a swappable `avgpool` attribute. Use a "
                    "torchvision backbone to explore that axis.")
            net = NATIVE_BACKBONES[backbone](num_class=1)
            net.linear = nn.Identity()
            self.stem_maxpool = False
            self.global_pool = True
            self.backbone = backbone
            self.backbone_pretrained = False
            self.feature_extractor = net
            feature_dim = _feature_width(net)
            self._build_heads(feature_dim, embedding_dim, num_classes, classifier_source)
            return

        constructor, weights_enum = TORCHVISION_BACKBONES[backbone]
        weights = (getattr(models, weights_enum).IMAGENET1K_V1
                   if backbone_pretrained else None)
        net = constructor(weights=weights)
        net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.MaxPool2d(3, stride=2, padding=1) if stem_maxpool else nn.Identity()
        if not global_pool:
            net.avgpool = nn.Identity()
        net.fc = nn.Identity()
        self.stem_maxpool = stem_maxpool
        self.global_pool = global_pool
        feature_dim = _feature_width(net)
        self.backbone = backbone
        self.backbone_pretrained = backbone_pretrained
        self.feature_extractor = net
        self._build_heads(feature_dim, embedding_dim, num_classes, classifier_source)

    def _build_heads(self, feature_dim, embedding_dim, num_classes, classifier_source):
        """The embedding head, optional parallel head, and classifier."""
        self.embedding_head = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, embedding_dim),
        )
        self.classifier_source = classifier_source
        if classifier_source == "parallel":
            self.classifier_head = nn.Sequential(
                nn.Linear(feature_dim, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, embedding_dim),
            )
        self.classifier = nn.Linear(
            feature_dim if classifier_source == "feature" else embedding_dim, num_classes
        )

    def forward_once(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode one image -> (L2-normalized embedding, class logits)."""
        feat = self.feature_extractor(x)
        emb = F.normalize(self.embedding_head(feat), dim=1)
        if self.classifier_source == "embedding":
            logits = self.classifier(emb)
        elif self.classifier_source == "feature":
            logits = self.classifier(feat)
        else:
            logits = self.classifier(F.normalize(self.classifier_head(feat), dim=1))
        return emb, logits

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        emb1, logits1 = self.forward_once(x1)
        emb2, logits2 = self.forward_once(x2)
        return emb1, emb2, logits1, logits2

    def classify(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_once(x)
