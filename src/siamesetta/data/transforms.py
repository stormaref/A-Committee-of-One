"""Transform builders for Siamese training and downstream training."""

from typing import List, Tuple

from torchvision import transforms

Stats = Tuple[float, ...]


def eval_transform(mean: Stats, std: Stats) -> transforms.Compose:
    """No augmentation; used for validation, TTA baseline and test sets."""
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])


def train_transform(mean: Stats, std: Stats, image_size: int = 32) -> transforms.Compose:
    """Strong augmentation for Siamese contrastive training."""
    return transforms.Compose([
        transforms.RandomCrop(image_size, padding=image_size // 8),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.25),
    ])


def downstream_train_transform(mean: Stats, std: Stats,
                               image_size: int = 32) -> transforms.Compose:
    """Augmentation for the downstream PreActResNet34 classifier."""
    return transforms.Compose([
        transforms.RandomCrop(image_size, padding=image_size // 8),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.25),
    ])
