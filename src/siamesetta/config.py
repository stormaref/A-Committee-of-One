"""Dataclass configs for the cleaner and downstream trainer."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .seed import GLOBAL_SEED

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)
FMNIST_MEAN = (0.2878, 0.2878, 0.2878)
FMNIST_STD = (0.3459, 0.3459, 0.3459)


@dataclass
class NoiseConfig:
    """Label-noise source."""

    type: str = "none"
    level: float = 0.1
    human_path: Optional[str] = None
    human_label_key: Optional[str] = None
    rho_max: float = 1.0


@dataclass
class CleanerConfig:
    """Configuration for TTACleaner (Siamese training + TTA detection)."""

    num_classes: int
    device: str = "cpu"

    epochs: int = 50
    num_pairs: int = 100_000
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 256
    grad_accum_steps: int = 1
    num_workers: int = 2
    backbone: str = "resnet18"
    backbone_pretrained: bool = True
    embedding_dim: int = 128
    classifier_source: str = "embedding"
    stem_maxpool: bool = False
    global_pool: bool = True
    contrastive_ratio: float = 1.0
    contrastive_margin: float = 2.0
    label_smoothing: float = 0.0
    lr_schedule: str = "cosine"
    patience: int = 10
    checkpoint_path: str = "tta_cleaner_best.pth"

    k_variants: int = 12
    views: Optional[List[str]] = None


    image_size: int = 32

    noise: NoiseConfig = field(default_factory=NoiseConfig)
    results_save_path: Optional[str] = None
    normalize_mean: Tuple[float, ...] = CIFAR100_MEAN
    normalize_std: Tuple[float, ...] = CIFAR100_STD


@dataclass
class DownstreamConfig:
    """Configuration for FinalModelTester (the downstream classifier run)."""

    num_classes: int = 10
    test: str = "cifar10"
    test_root: Optional[str] = None
    device: Optional[str] = None

    arch: str = "preactresnet34"
    arch_pretrained: bool = False

    final_bn: bool = True
    resnet_d: bool = False
    dropout: float = 0.0

    optimizer: str = "adam"
    momentum: float = 0.9
    nesterov: bool = True

    lr_schedule: str = "cosine"
    step_milestones: Tuple[float, ...] = (0.5, 0.75)
    step_gamma: float = 0.1

    val_ratio: float = 0.1
    train_batch_size: int = 256
    grad_accum_steps: int = 1
    val_batch_size: int = 256
    test_batch_size: int = 256

    lr: float = 1e-3
    weight_decay: float = 1e-5
    warmup_epochs: int = 5
    total_epochs: int = 200
    patience: Optional[int] = 5
    label_smoothing: float = 0.0

    num_workers: int = 2
    use_lr_scheduler: bool = True
    eval_test_each_epoch: bool = True
    checkpoint_path: str = "best-final-model.pth"
    seed: int = GLOBAL_SEED
    label: str = "FINAL"


    image_size: int = 32

    normalize_mean: Tuple[float, ...] = CIFAR100_MEAN
    normalize_std: Tuple[float, ...] = CIFAR100_STD
