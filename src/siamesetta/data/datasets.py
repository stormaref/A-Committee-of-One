"""Datasets for the pipeline: contrastive pairs, single-image inference, cleaned-data I/O and the benchmark loaders."""

import math
import os
import pickle
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from ..seed import GLOBAL_SEED

_SMART_COUNT_FACTOR: float = math.e - 2


def dataset_labels(dataset: Dataset) -> List[int]:
    """Flat label list, using fast .targets paths before falling back to iteration."""
    if hasattr(dataset, "targets"):
        return list(dataset.targets)
    if hasattr(dataset, "labels"):
        return list(dataset.labels)
    if hasattr(dataset, "dataset") and hasattr(dataset.dataset, "targets"):
        indices = dataset.indices if hasattr(dataset, "indices") else range(len(dataset))
        return [dataset.dataset.targets[i] for i in indices]
    return [dataset[i][1] for i in range(len(dataset))]


class DatasetPairs(Dataset):
    """Balanced 1:1 same-class / different-class index pairs for contrastive training."""

    def __init__(
        self,
        dataset: Dataset,
        num_pairs_per_epoch: int = 100_000,
        smart_count: bool = True,
        transform: Optional[transforms.Compose] = None,
        seed: int = GLOBAL_SEED,
    ):
        self.dataset = dataset
        self.transform = transform if transform is not None else transforms.ToTensor()
        self._rng = random.Random(seed)
        self.num_pairs = (
            math.floor(_SMART_COUNT_FACTOR * len(dataset)) if smart_count else num_pairs_per_epoch
        )
        self.pairs: List[Tuple[int, int]] = self._generate_pairs()

    def _build_label_index(self) -> Dict[int, List[int]]:
        index: Dict[int, List[int]] = {}
        for i, label in enumerate(dataset_labels(self.dataset)):
            index.setdefault(int(label), []).append(i)
        return index

    def _generate_pairs(self) -> List[Tuple[int, int]]:
        label_to_indices = self._build_label_index()
        labels = list(label_to_indices.keys())
        valid_labels = [l for l in labels if len(label_to_indices[l]) >= 2]
        if not valid_labels:
            raise ValueError("No class has at least two samples — cannot form positive pairs.")
        if len(labels) < 2:
            raise ValueError("Fewer than two classes — cannot form negative pairs.")

        n_each = self.num_pairs // 2
        positive = [
            tuple(self._rng.sample(label_to_indices[self._rng.choice(valid_labels)], 2))
            for _ in range(n_each)
        ]
        negative = []
        for _ in range(n_each):
            label_a, label_b = self._rng.sample(labels, 2)
            negative.append((
                self._rng.choice(label_to_indices[label_a]),
                self._rng.choice(label_to_indices[label_b]),
            ))
        pairs = positive + negative
        self._rng.shuffle(pairs)
        return pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        i, j = self.pairs[idx]
        img1, label1 = self.dataset[i]
        img2, label2 = self.dataset[j]
        return self.transform(img1), self.transform(img2), torch.tensor(label1), torch.tensor(label2), i, j


class DatasetSingle(Dataset):
    """Single-image wrapper returning (image, label, index) for inference."""

    def __init__(self, dataset: Dataset, transform: transforms.Compose):
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        image, label = self.dataset[idx]
        return self.transform(image), label, idx


class TransformWrapper(Dataset):
    """Apply a transform over a dataset/Subset, converting tensors back to PIL first."""

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int):
        img, label = self.subset[idx]
        if isinstance(img, torch.Tensor):
            img = transforms.ToPILImage()(img)
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class CleanDatasetLoader(Dataset):
    """Load a cleaned dataset pickled by TTACleaner as sequential {"data": HWC uint8 array, "label": int} records."""

    def __init__(self, pkl_file: str, transform: Optional[transforms.Compose] = None):
        self.transform = transform
        self.images: List = []
        self.labels: List[int] = []
        self._load(pkl_file)

    def _load(self, pkl_file: str) -> None:
        with open(pkl_file, "rb") as f:
            while True:
                try:
                    entry = pickle.load(f)
                    self.images.append(entry["data"])
                    self.labels.append(entry["label"])
                except EOFError:
                    break
        print(f"Loaded {len(self.images)} samples from {pkl_file}")

    @property
    def targets(self) -> List[int]:
        return self.labels

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image = Image.fromarray(self.images[idx])
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]


class Animal10NDataset(Dataset):
    """Animal-10N: real-world noisy benchmark (~8% annotator noise, no clean labels)."""

    def __init__(self, root_dir: str, transform: Optional[transforms.Compose] = None,
                 image_size: Optional[int] = 32):
        self.root_dir = root_dir
        self.transform = transform
        self.image_size = image_size
        self.images: List[Image.Image] = []
        self.targets: List[int] = []
        self._load()

    def _load(self) -> None:
        for fname in sorted(os.listdir(self.root_dir)):
            if not fname.endswith(".jpg"):
                continue
            image = Image.open(os.path.join(self.root_dir, fname)).convert("RGB")
            if self.image_size is not None and image.size != (self.image_size, self.image_size):
                image = image.resize((self.image_size, self.image_size), Image.BICUBIC)
            self.targets.append(int(fname.split("_")[0]))
            self.images.append(image)
        size = f"{self.image_size}x{self.image_size}" if self.image_size else "native"
        print(f"Loaded {len(self.images)} Animal-10N samples ({size}) from {self.root_dir}")

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        image = self.images[idx]
        if self.transform:
            image = self.transform(image)
        return image, self.targets[idx]


class FashionMNISTDataset(Dataset):
    """Fashion-MNIST adapted to this package's 32x32 RGB contract."""

    def __init__(self, root: str = "data", train: bool = True, download: bool = True,
                 transform: Optional[transforms.Compose] = None, image_size: int = 32):
        from torchvision.datasets import FashionMNIST

        self.transform = transform
        self.image_size = image_size
        base = FashionMNIST(root=root, train=train, download=download, transform=None)
        arr = base.data.numpy() if hasattr(base.data, "numpy") else np.asarray(base.data)
        self.images = np.stack([
            np.array(Image.fromarray(a, mode="L")
                     .resize((image_size, image_size), Image.BICUBIC)
                     .convert("RGB"))
            for a in arr
        ])
        self.targets: List[int] = [int(t) for t in base.targets]
        split = "train" if train else "test"
        print(f"Loaded {len(self.targets)} Fashion-MNIST {split} samples "
              f"({image_size}x{image_size} RGB)")

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        image = Image.fromarray(self.images[idx])
        if self.transform:
            image = self.transform(image)
        return image, self.targets[idx]
