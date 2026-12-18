"""Label-noise sources for benchmarking noise detection."""

import random
from abc import ABC, abstractmethod
from math import inf
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
import PIL
from scipy import stats
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import transforms

from ..seed import GLOBAL_SEED


class NoiseAdder(ABC):
    """Contract for noise injectors: corrupt labels in place, then expose noisy_indices / orginal_labels / noisy_labels and detection-metric helpers."""

    @abstractmethod
    def add_noise(self) -> None:
        ...

    @abstractmethod
    def get_noisy_indices(self) -> List[int]:
        ...

    def _build_binary_labels(self, predicted_noisy_indices):
        """Return (pred, real) binary arrays of length N (1 = noisy)."""
        n = len(self.dataset)
        pred = np.zeros(n, dtype=int)
        pred[list(predicted_noisy_indices)] = 1
        real = np.zeros(n, dtype=int)
        real[list(self.noisy_indices)] = 1
        return pred, real

    def calculate_metrics(self, indices: List[int]) -> Dict[str, float]:
        """Accuracy / precision / recall / F1 of a predicted noisy set."""
        pred, real = self._build_binary_labels(indices)
        tp = int(np.sum((pred == 1) & (real == 1)))
        fp = int(np.sum((pred == 1) & (real == 0)))
        fn = int(np.sum((pred == 0) & (real == 1)))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return {
            "accuracy": float(np.mean(pred == real)),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }

    def ravel(self, indices: List[int]) -> np.ndarray:
        """Confusion matrix flattened as [tn, fp, fn, tp]."""
        pred, real = self._build_binary_labels(indices)
        return confusion_matrix(real, pred).ravel()

    def report(self, indices: List[int], plot: bool = False) -> None:
        """Print a Clean/Noisy classification report; optionally plot the matrix."""
        pred, real = self._build_binary_labels(indices)
        names = ["Clean", "Noisy"]
        print(classification_report(real, pred, target_names=names, digits=4))
        if plot:
            _plot_confusion(confusion_matrix(real, pred), names, "Noise Detection Confusion Matrix")


class LabelNoiseAdder(NoiseAdder):
    """Uniform noise: a random fraction of labels are replaced with a different class."""

    def __init__(self, dataset, noise_level: float = 0.1, num_classes: int = 10):
        self.dataset = dataset
        self.noise_level = noise_level
        self.num_classes = num_classes
        self.orginal_labels = np.array(self.dataset.targets, copy=True)
        self.noisy_indices: List[int] = []
        self.noisy_labels: np.ndarray = None

    def add_noise(self, seed: int = None) -> None:
        rng = random.Random(GLOBAL_SEED if seed is None else seed)
        num_noisy = int(len(self.dataset) * self.noise_level)
        self.noisy_indices = rng.sample(range(len(self.dataset)), num_noisy)
        for idx in self.noisy_indices:
            original = self.dataset.targets[idx]
            replacement = rng.randint(0, self.num_classes - 1)
            while replacement == original:
                replacement = rng.randint(0, self.num_classes - 1)
            self.dataset.targets[idx] = replacement
        self.noisy_labels = np.array(self.dataset.targets, copy=True)

    def get_noisy_indices(self) -> List[int]:
        return self.noisy_indices


class InstanceDependentNoiseAdder(NoiseAdder):
    """Content-dependent noise: flip probability and target class come from a random per-class projection of each image's pixels (arxiv 2006.07836)."""

    def __init__(self, dataset, image_size: int, ratio: float, num_classes: int = 10,
                 rho_max: float = 1.0):
        if not 0.0 < rho_max <= 1.0:
            raise ValueError(f"rho_max must be in (0, 1], got {rho_max}")
        if rho_max <= ratio:
            raise ValueError(
                f"rho_max ({rho_max}) must exceed the noise ratio ({ratio}); otherwise "
                "the per-instance flip rates are truncated at or below their mean and "
                "the realised noise level falls short of the one requested."
            )
        self.dataset = dataset
        self.num_classes = num_classes
        self.feature_size = image_size
        self.noise_ratio = ratio
        self.rho_max = rho_max
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.orginal_labels = np.array(self.dataset.targets, copy=True)
        self.noisy_indices: np.ndarray = np.array([], dtype=int)
        self.noisy_labels: np.ndarray = None

    def add_noise(self, norm_std: float = 0.1, seed: int = None) -> None:
        noisy_labels = self._get_noisy_labels(norm_std, GLOBAL_SEED if seed is None else seed)
        self.noisy_labels = noisy_labels
        self.noisy_indices = np.where(np.array(self.dataset.targets) != noisy_labels)[0]
        self.dataset.targets = noisy_labels.tolist()

    def get_noisy_indices(self) -> np.ndarray:
        return self.noisy_indices

    def _get_noisy_labels(self, norm_std: float, seed: int) -> np.ndarray:
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        labels = self.dataset.targets
        if isinstance(labels, list):
            labels = torch.FloatTensor(labels)
        labels = labels.to(self.device)

        flip_dist = stats.truncnorm(
            (0 - self.noise_ratio) / norm_std,
            (self.rho_max - self.noise_ratio) / norm_std,
            loc=self.noise_ratio,
            scale=norm_std,
        )
        flip_rate = flip_dist.rvs(labels.shape[0])
        W = torch.FloatTensor(
            np.random.randn(self.num_classes, self.feature_size, self.num_classes)
        ).to(self.device)

        P = []
        for i, (x, y) in enumerate(self.dataset):
            if isinstance(x, PIL.Image.Image):
                x = transforms.ToTensor()(x)
            x = x.to(self.device)
            scores = x.contiguous().view(1, -1).mm(W[int(y)]).squeeze(0)
            scores[int(y)] = -inf
            scores = flip_rate[i] * F.softmax(scores, dim=0)
            scores[int(y)] += 1 - flip_rate[i]
            P.append(scores)

        P = torch.stack(P, dim=0).cpu().numpy()
        classes = list(range(self.num_classes))
        return np.array([np.random.choice(classes, p=P[i]) for i in range(labels.shape[0])])


class HumanNoiseAdder(NoiseAdder):
    """Real human-annotator labels (CIFAR-10N / CIFAR-100N) in place of injection."""

    PRESETS = {
        "cifar10n": ("data/cifar10n/data.pt", "aggre_label"),
        "cifar100n": ("data/cifar100n/data.pt", "noisy_label"),
    }

    def __init__(self, dataset, path: str, label_key: str, num_classes: int):
        self.dataset = dataset
        self.path = path
        self.label_key = label_key
        self.num_classes = num_classes
        self.orginal_labels = np.array(dataset.targets, copy=True)
        self.noisy_labels = self._load()
        self.noisy_indices = np.where(self.orginal_labels != self.noisy_labels)[0]

    def _load(self) -> np.ndarray:
        import os

        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"human-label file {self.path!r} not found. Download the CIFAR-N "
                "release from http://noisylabels.com and place it there "
                "(CIFAR-10_human.pt / CIFAR-100_human.pt, renamed to data.pt)."
            )
        blob = torch.load(self.path, weights_only=False)
        if not isinstance(blob, dict):
            raise ValueError(f"{self.path!r} is not a CIFAR-N label dict (got {type(blob).__name__}).")
        if self.label_key not in blob:
            raise KeyError(f"annotator set {self.label_key!r} not in {self.path!r}; "
                           f"available: {sorted(blob)}")

        noisy = np.asarray(blob[self.label_key]).reshape(-1).astype(int)
        if len(noisy) != len(self.orginal_labels):
            raise ValueError(f"{self.label_key!r} has {len(noisy)} labels but the dataset has "
                             f"{len(self.orginal_labels)} samples.")
        if noisy.max() >= self.num_classes:
            raise ValueError(f"{self.label_key!r} has labels up to {noisy.max()} but num_classes="
                             f"{self.num_classes} — wrong label file for this dataset?")
        n_noisy_classes, n_clean_classes = len(np.unique(noisy)), len(np.unique(self.orginal_labels))
        if n_noisy_classes != n_clean_classes:
            raise ValueError(
                f"{self.label_key!r} spans {n_noisy_classes} distinct classes but the dataset has "
                f"{n_clean_classes} — that is a different label space (e.g. a coarse/superclass "
                "set), not annotator noise. Use a fine-grained annotator set.")

        clean = blob.get("clean_label")
        if clean is not None:
            clean = np.asarray(clean).reshape(-1).astype(int)
            mismatch = int((clean != self.orginal_labels).sum())
            if mismatch:
                raise ValueError(
                    f"{mismatch} of {len(clean)} dataset labels disagree with clean_label in "
                    f"{self.path!r} — pass the unshuffled torchvision train set with its "
                    "original labels, and check this is the matching dataset.")
        return noisy

    def add_noise(self, seed: int = None) -> None:
        """Swap the annotator labels into the dataset (seed is unused — nothing is sampled)."""
        self.dataset.targets = self.noisy_labels.tolist()

    def get_noisy_indices(self) -> np.ndarray:
        return self.noisy_indices

    @property
    def noise_rate(self) -> float:
        return len(self.noisy_indices) / len(self.orginal_labels)


def _plot_confusion(cm, names, title) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.show()
