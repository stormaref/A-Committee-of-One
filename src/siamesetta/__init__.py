"""SiameseTTA: noisy-label detection via a Siamese network and test-time augmentation."""

from .config import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    CIFAR100_MEAN,
    CIFAR100_STD,
    FMNIST_MEAN,
    FMNIST_STD,
    CleanerConfig,
    DownstreamConfig,
    NoiseConfig,
)
from .seed import GLOBAL_SEED, set_global_seed
from .losses import ContrastiveLoss
from .nets import ARCH_GRID, DOWNSTREAM_ARCHS, PreActResNet34, SiameseNetwork, build_classifier
from .data import (
    Animal10NDataset,
    FashionMNISTDataset,
    CleanDatasetLoader,
    DatasetPairs,
    DatasetSingle,
    HumanNoiseAdder,
    InstanceDependentNoiseAdder,
    LabelNoiseAdder,
    NoiseAdder,
    TransformWrapper,
)
from .training import Tester, Trainer
from .pipeline import FinalModelTester, TTACleaner, save_clean_indices
from .thresholds import (
    BimodalityCheck,
    MixtureFit,
    ThresholdSelection,
    bimodality_ratio,
    check_premise,
    fit_mixture,
    select_tau_d,
)
from .tuning import DownstreamTuner, DownstreamTunerConfig, SiameseTuner, TunerConfig

__all__ = [
    "TTACleaner", "FinalModelTester", "save_clean_indices",
    "CleanerConfig", "DownstreamConfig", "NoiseConfig",
    "CIFAR10_MEAN", "CIFAR10_STD", "CIFAR100_MEAN", "CIFAR100_STD",
    "FMNIST_MEAN", "FMNIST_STD",
    "SiameseNetwork", "PreActResNet34", "ContrastiveLoss",
    "build_classifier", "DOWNSTREAM_ARCHS", "ARCH_GRID",
    "NoiseAdder", "LabelNoiseAdder", "InstanceDependentNoiseAdder", "HumanNoiseAdder",
    "DatasetPairs", "DatasetSingle", "TransformWrapper",
    "CleanDatasetLoader", "Animal10NDataset", "FashionMNISTDataset",
    "Trainer", "Tester", "GLOBAL_SEED", "set_global_seed",
    "SiameseTuner", "TunerConfig", "DownstreamTuner", "DownstreamTunerConfig",
    "select_tau_d", "check_premise", "fit_mixture", "bimodality_ratio",
    "ThresholdSelection", "MixtureFit", "BimodalityCheck",
]
