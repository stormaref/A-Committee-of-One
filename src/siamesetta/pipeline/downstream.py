"""FinalModelTester: train the downstream classifier on a cleaned dataset and evaluate it on an official held-out test set."""

import time
from collections import Counter
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, MultiStepLR
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets
from torchvision.datasets import CIFAR10
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from ..config import DownstreamConfig
from ..data import Animal10NDataset, CleanDatasetLoader, TransformWrapper, dataset_labels
from ..data import FashionMNISTDataset
from ..nets import build_classifier
from ..seed import make_generator, seed_worker, set_global_seed
from ..data import downstream_train_transform, eval_transform

_TEST_DATASETS = {"cifar10", "cifar100", "fmnist", "animal"}

_TEST_ROOTS = {
    "animal": "./data/Animal10N/testing/",
}


class FinalModelTester:
    """Downstream classifier trainer."""

    def __init__(
        self,
        config: DownstreamConfig,
        train_dataset: Optional[Dataset] = None,
        train_dataset_path: Optional[str] = None,
        train_transform=None,
        test_transform=None,
        test_dataset: Optional[Dataset] = None,
    ):
        if test_dataset is None and config.test not in _TEST_DATASETS:
            raise ValueError(f"Unknown test dataset '{config.test}'. Choose from {_TEST_DATASETS}.")
        if (train_dataset is None) == (train_dataset_path is None):
            raise ValueError("Provide exactly one of train_dataset or train_dataset_path.")

        self.cfg = config
        set_global_seed(config.seed)
        self.device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))

        train_tf = train_transform or downstream_train_transform(
            config.normalize_mean, config.normalize_std, config.image_size)
        test_tf = test_transform or eval_transform(config.normalize_mean, config.normalize_std)
        self.test_transform = test_tf

        self.train_loader, self.val_loader = self._build_train_val_loaders(
            train_dataset, train_dataset_path, train_tf, test_tf
        )
        self.test_loader = (self._loader_for(test_dataset, test_tf)
                            if test_dataset is not None
                            else self._build_test_loader(test_tf))
        self.model = self._build_model().to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)

        self.optimizer = self._build_optimizer()
        self.warmup_scheduler = LinearLR(self.optimizer, start_factor=0.1, total_iters=max(config.warmup_epochs, 1))
        self.main_scheduler = self._build_main_scheduler()
        self.cosine_scheduler = self.main_scheduler

        self.history: Dict[str, list] = {
            "train_losses": [], "val_losses": [], "train_accs": [],
            "val_accs": [], "test_accs": [], "learning_rates": [], "label": config.label,
        }
        self.best_epoch = 0
        self.plot_progress = True
        self._display_handle = None
        self._fig = None

    def _build_optimizer(self):
        """Adam (this repo's default) or SGD with momentum."""
        kind = self.cfg.optimizer.lower()
        if kind == "adam":
            return optim.Adam(self.model.parameters(), lr=self.cfg.lr,
                              weight_decay=self.cfg.weight_decay)
        if kind == "sgd":
            return optim.SGD(self.model.parameters(), lr=self.cfg.lr,
                             momentum=self.cfg.momentum, nesterov=self.cfg.nesterov,
                             weight_decay=self.cfg.weight_decay)
        raise ValueError(f"unknown optimizer {self.cfg.optimizer!r}; expected 'adam' or 'sgd'")

    def _build_main_scheduler(self):
        """The post-warmup schedule: cosine anneal, or MultiStepLR at fractions of the run."""
        remaining = max(self.cfg.total_epochs - self.cfg.warmup_epochs, 1)
        kind = self.cfg.lr_schedule.lower()
        if kind == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=remaining)
        if kind == "step":
            marks = sorted({max(1, int(round(f * remaining))) for f in self.cfg.step_milestones})
            return MultiStepLR(self.optimizer, milestones=marks, gamma=self.cfg.step_gamma)
        raise ValueError(
            f"unknown lr_schedule {self.cfg.lr_schedule!r}; expected 'cosine' or 'step'")

    def _build_model(self) -> nn.Module:
        """The architecture named by `cfg.arch`, sized for `cfg.num_classes`."""
        return build_classifier(
            arch=self.cfg.arch, num_classes=self.cfg.num_classes,
            final_bn=self.cfg.final_bn, resnet_d=self.cfg.resnet_d,
            pretrained=self.cfg.arch_pretrained, dropout=self.cfg.dropout,
        )

    def _build_train_val_loaders(self, train_dataset, train_dataset_path, train_tf, val_tf) -> Tuple[DataLoader, DataLoader]:
        if train_dataset_path is not None:
            base = CleanDatasetLoader(train_dataset_path, transform=None)
            print(f"Cleaned dataset size (pickle): {len(base)}")
        else:
            base = train_dataset
            print(f"Cleaned dataset size (in-memory): {len(base)}")

        labels = dataset_labels(base)
        counts = Counter(int(l) for l in labels)
        thin = {c: n for c, n in counts.items() if n < 2}
        stratify = labels
        if thin:
            stratify = None
            print(f"  WARNING: {len(thin)} class(es) have <2 samples after cleaning "
                  f"({dict(list(thin.items())[:5])}{' ...' if len(thin) > 5 else ''}) -- "
                  "falling back to an UNSTRATIFIED train/val split. The val split may "
                  "not cover every class; treat val accuracy with extra suspicion here. "
                  "To avoid it, raise `td` (flags fewer samples) or lower `tr` "
                  "(relabels rather than removes) -- NOT the other way round: flagging "
                  "is `mistakes >= td`, so a lower td removes more and makes this worse.")

        train_idx, val_idx = train_test_split(
            range(len(base)), test_size=self.cfg.val_ratio,
            stratify=stratify, random_state=self.cfg.seed,
        )
        train_set = TransformWrapper(Subset(base, train_idx), train_tf)
        val_set = TransformWrapper(Subset(base, val_idx), val_tf)

        train_loader = DataLoader(
            train_set, batch_size=self.cfg.train_batch_size, shuffle=True,
            num_workers=self.cfg.num_workers, pin_memory=True,
            worker_init_fn=seed_worker, generator=make_generator(self.cfg.seed),
        )
        val_loader = DataLoader(
            val_set, batch_size=self.cfg.val_batch_size, shuffle=False,
            num_workers=self.cfg.num_workers,
            worker_init_fn=seed_worker, generator=make_generator(self.cfg.seed),
        )
        return train_loader, val_loader

    def _loader_for(self, dataset, transform) -> DataLoader:
        """Eval loader over an untransformed dataset, applying `transform` on the way."""
        return DataLoader(
            TransformWrapper(dataset, transform), batch_size=self.cfg.test_batch_size,
            shuffle=False, num_workers=self.cfg.num_workers,
        )

    def _build_test_loader(self, transform) -> DataLoader:
        root = self.cfg.test_root or _TEST_ROOTS.get(self.cfg.test)
        dataset_map = {
            "cifar10": lambda: CIFAR10(root="data", train=False, download=True, transform=transform),
            "cifar100": lambda: datasets.CIFAR100(root="data", train=False, download=True, transform=transform),
            "fmnist": lambda: FashionMNISTDataset(root="data", train=False, download=True,
                                                  transform=transform),
            "animal": lambda: Animal10NDataset(root_dir=root, transform=transform,
                                               image_size=self.cfg.image_size),
        }
        return DataLoader(
            dataset_map[self.cfg.test](), batch_size=self.cfg.test_batch_size,
            shuffle=False, num_workers=self.cfg.num_workers,
        )

    def train(self, plot_progress: bool = True, epoch_callback=None) -> Dict:
        """Warmup + cosine training with early stopping; restore best-val checkpoint before the final test evaluation."""
        fn_start = time.time()
        best_val_acc, no_improve = 0.0, 0
        self.plot_progress = plot_progress
        self._display_handle = None

        print(f"\n{'='*60}\n  {self.cfg.label}  -  {len(self.train_loader.dataset)} training samples\n{'='*60}")
        pbar = tqdm(range(self.cfg.total_epochs), desc=self.cfg.label)
        for epoch in pbar:
            train_loss, train_acc = self._train_epoch()
            val_loss, val_acc = self._validate()
            test_acc = self._evaluate_test() if self.cfg.eval_test_each_epoch else None

            self.history["train_losses"].append(train_loss)
            self.history["val_losses"].append(val_loss)
            self.history["train_accs"].append(train_acc)
            self.history["val_accs"].append(val_acc)
            self.history["test_accs"].append(test_acc)
            self.history["learning_rates"].append(self.optimizer.param_groups[0]["lr"])

            postfix = {"train": f"{train_acc:.3f}", "val": f"{val_acc:.3f}", "best": f"{best_val_acc:.3f}"}
            if test_acc is not None:
                postfix["test"] = f"{test_acc:.3f}"
            pbar.set_postfix(postfix)

            if val_acc > best_val_acc:
                best_val_acc, no_improve = val_acc, 0
                self.best_epoch = epoch + 1
                torch.save(self.model.state_dict(), self.cfg.checkpoint_path)
            else:
                no_improve += 1

            if self.plot_progress:
                self._plot_progress()
            if epoch_callback is not None:
                epoch_callback(epoch + 1, val_acc)
            if self.cfg.patience is not None and no_improve >= self.cfg.patience:
                tqdm.write(f"  Early stopping at epoch {epoch + 1} (best val acc: {best_val_acc:.4f})")
                break

            if epoch < self.cfg.warmup_epochs:
                self.warmup_scheduler.step()
            elif self.cfg.use_lr_scheduler:
                self.main_scheduler.step()

        self.model.load_state_dict(torch.load(self.cfg.checkpoint_path, map_location=self.device, weights_only=True))
        test_accuracy = self._evaluate_test()
        self.history["test_accuracy"] = test_accuracy
        self.history["best_val_accuracy"] = best_val_acc
        self.history["training_time_min"] = (time.time() - fn_start) / 60.0

        print(f"\n  [{self.cfg.label}] Test accuracy     : {test_accuracy*100:.2f}%")
        print(f"  [{self.cfg.label}] Best val accuracy : {best_val_acc*100:.2f}%")
        print(f"  [{self.cfg.label}] Total time        : {self.history['training_time_min']:.1f} min")
        return self.history

    def _train_epoch(self) -> Tuple[float, float]:
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0
        accum = max(1, self.cfg.grad_accum_steps)
        n_batches = len(self.train_loader)
        self.optimizer.zero_grad()
        for _step, (inputs, labels) in enumerate(self.train_loader):
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            (loss / accum).backward()
            if (_step + 1) % accum == 0 or (_step + 1) == n_batches:
                self.optimizer.step()
                self.optimizer.zero_grad()
            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        return total_loss / len(self.train_loader), correct / total

    def _validate(self) -> Tuple[float, float]:
        return self._evaluate(self.val_loader, with_loss=True)

    def _evaluate_test(self) -> float:
        return self._evaluate(self.test_loader, with_loss=False)

    def _evaluate(self, loader, with_loss: bool):
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                if with_loss:
                    total_loss += self.criterion(outputs, labels).item()
                correct += (outputs.argmax(1) == labels).sum().item()
                total += labels.size(0)
        accuracy = correct / total
        return (total_loss / len(loader), accuracy) if with_loss else accuracy

    def test(self) -> float:
        accuracy = self._evaluate_test()
        print(f"Test accuracy: {accuracy:.4f}")
        return accuracy

    def evaluate_dataset(self, dataset: Dataset, label: str = "extra") -> float:
        """Accuracy of the current weights on an ADDITIONAL held-out set."""
        accuracy = self._evaluate(self._loader_for(dataset, self.test_transform),
                                  with_loss=False)
        print(f"  [{self.cfg.label}] {label} accuracy : {accuracy*100:.2f}% "
              f"({len(dataset)} samples)")
        return accuracy

    def _history_figure(self, plt):
        """Two-panel train/val loss + accuracy figure over the recorded history, with the epoch whose checkpoint is currently saved marked."""
        fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))
        epochs = range(1, len(self.history["train_losses"]) + 1)
        ax_loss.plot(epochs, self.history["train_losses"], label="Train loss")
        ax_loss.plot(epochs, self.history["val_losses"], label="Val loss")
        ax_acc.plot(epochs, self.history["train_accs"], label="Train acc")
        ax_acc.plot(epochs, self.history["val_accs"], label="Val acc")
        if any(t is not None for t in self.history["test_accs"]):
            ax_acc.plot(epochs, self.history["test_accs"], label="Test acc")
        for ax, ylabel in ((ax_loss, "Loss"), (ax_acc, "Accuracy")):
            if self.best_epoch:
                ax.axvline(self.best_epoch, color="black", linestyle="--", linewidth=1.2,
                           label=f"checkpoint (epoch {self.best_epoch})")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.legend(loc="best")
        fig.suptitle(f"{self.cfg.label} — epoch {len(self.history['train_losses'])}")
        fig.tight_layout()
        return fig

    def _plot_progress(self) -> None:
        """Redraw the live loss/accuracy curves after an epoch."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            self.plot_progress = False
            tqdm.write("matplotlib not installed — live progress plotting disabled.")
            return

        ipython_shell = False
        try:
            from IPython import get_ipython
            ipython_shell = get_ipython() is not None
        except ImportError:
            pass

        if self._fig is not None:
            plt.close(self._fig)
            self._fig = None

        fig = self._history_figure(plt)

        if ipython_shell:
            from IPython.display import display
            if self._display_handle is None:
                self._display_handle = display(fig, display_id=True)
            else:
                self._display_handle.update(fig)
            plt.close(fig)
        else:
            plt.ion()
            fig.show()
            plt.pause(0.001)
            self._fig = fig

    def plot_metrics(self) -> None:
        import matplotlib.pyplot as plt

        if not self.history["train_losses"]:
            print("No training history to plot. Run train() first.")
            return
        self._history_figure(plt)
        plt.show()

    def save_model(self, path: str) -> None:
        torch.save(self.model.state_dict(), path)
        print(f"Model saved -> {path}")

    def load_model(self, path: str) -> None:
        self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        print(f"Model loaded <- {path}")
