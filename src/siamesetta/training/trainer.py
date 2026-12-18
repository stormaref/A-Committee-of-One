"""Training engine for the Siamese network: combined contrastive + CE loss, early stopping on validation accuracy, best-checkpoint restore."""

import os

import torch
from tqdm import tqdm

from ..nets import SiameseNetwork


class Trainer:
    """Optimizes contrastive_ratio * contrastive + CE(logits1) + CE(logits2)."""

    def __init__(
        self,
        model: SiameseNetwork,
        contrastive_criterion,
        classifier_criterion,
        optimizer,
        dataloader,
        device: str,
        contrastive_ratio: float,
        val_dataloader=None,
        patience: int = 5,
        checkpoint_path: str = "best_model.pth",
        plot_progress: bool = True,
        epoch_callback=None,
        scheduler=None,
        grad_accum_steps: int = 1,
    ):
        self.model = model
        self.contrastive_criterion = contrastive_criterion
        self.classifier_criterion = classifier_criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.dataloader = dataloader
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.val_dataloader = val_dataloader
        self.device = device
        self.contrastive_ratio = contrastive_ratio
        self.patience = patience
        self.checkpoint_path = checkpoint_path
        self.plot_progress = plot_progress
        self.epoch_callback = epoch_callback

        self.epoch_losses: list = []
        self.train_accuracies: list = []
        self.val_losses: list = []
        self.val_accuracies: list = []

        self.best_val_accuracy = 0.0
        self.best_epoch = 0
        self.epochs_no_improve = 0
        self._epoch_contrastive_loss = 0.0
        self._fig = None
        self._display_handle = None

    def _calc_loss(self, img1, img2, label1, label2):
        """Forward an image pair and return (total_loss, logits1, logits2)."""
        emb1, emb2, logits1, logits2 = self.model(img1, img2)
        pair_label = (label1 == label2).float()

        contrastive = self.contrastive_ratio * self.contrastive_criterion(emb1, emb2, pair_label)
        self._epoch_contrastive_loss += contrastive.item()

        total = contrastive + self.classifier_criterion(logits1, label1) + self.classifier_criterion(logits2, label2)
        return total, logits1, logits2

    def train(self, num_epochs: int) -> None:
        self.model.to(self.device)
        self._display_handle = None
        progress_bar = tqdm(range(num_epochs))

        for epoch in progress_bar:
            self.model.train()
            self._epoch_contrastive_loss = 0.0
            epoch_loss, correct, total = 0.0, 0, 0

            accum = self.grad_accum_steps
            n_batches = len(self.dataloader)
            self.optimizer.zero_grad()

            for _step, (img1, img2, label1, label2, _, _) in enumerate(self.dataloader):
                img1, img2 = img1.to(self.device), img2.to(self.device)
                label1, label2 = label1.to(self.device), label2.to(self.device)

                loss, logits1, logits2 = self._calc_loss(img1, img2, label1, label2)
                (loss / accum).backward()
                if (_step + 1) % accum == 0 or (_step + 1) == n_batches:
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                epoch_loss += loss.item()
                correct += (logits1.argmax(1) == label1).sum().item() + (logits2.argmax(1) == label2).sum().item()
                total += label1.size(0) + label2.size(0)

            self.epoch_losses.append(epoch_loss / len(self.dataloader))
            self.train_accuracies.append(100.0 * correct / total)

            postfix = {"train_loss": f"{self.epoch_losses[-1]:.4f}"}

            stop = False
            if self.val_dataloader:
                val_loss, val_acc = self._validate()
                self.val_losses.append(val_loss)
                self.val_accuracies.append(val_acc)
                postfix.update({
                    "val_loss": f"{val_loss:.4f}",
                    "val_acc": f"{val_acc:.2f}%",
                    "best_acc": f"{self.best_val_accuracy:.2f}%",
                })
                stop = self._checkpoint(val_acc, epoch)
                if self.epoch_callback is not None:
                    self.epoch_callback(epoch + 1, val_acc)

            progress_bar.set_postfix(postfix)
            if self.scheduler is not None:
                self.scheduler.step()
            if self.plot_progress:
                self._plot_progress()
            if stop:
                break

        if self.val_dataloader and os.path.exists(self.checkpoint_path):
            self.model.load_state_dict(torch.load(self.checkpoint_path, weights_only=True))

    def _plot_progress(self) -> None:
        """Redraw the live loss/accuracy curves after an epoch, marking the epoch whose checkpoint is currently saved."""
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

        fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))
        epochs = range(1, len(self.epoch_losses) + 1)
        ax_loss.plot(epochs, self.epoch_losses, label="Train loss")
        ax_acc.plot(epochs, self.train_accuracies, label="Train acc")
        if self.val_losses:
            ax_loss.plot(epochs, self.val_losses, label="Val loss")
            ax_acc.plot(epochs, self.val_accuracies, label="Val acc")
        for ax, ylabel in ((ax_loss, "Loss"), (ax_acc, "Accuracy (%)")):
            if self.best_epoch:
                ax.axvline(self.best_epoch, color="black", linestyle="--", linewidth=1.2,
                           label=f"checkpoint (epoch {self.best_epoch})")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.legend(loc="best")
        fig.suptitle(f"Siamese training — epoch {len(self.epoch_losses)}")
        fig.tight_layout()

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

    def _validate(self):
        self.model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for img1, img2, label1, label2, _, _ in self.val_dataloader:
                img1, img2 = img1.to(self.device), img2.to(self.device)
                label1, label2 = label1.to(self.device), label2.to(self.device)
                loss, logits1, logits2 = self._calc_loss(img1, img2, label1, label2)
                val_loss += loss.item()
                correct += (logits1.argmax(1) == label1).sum().item() + (logits2.argmax(1) == label2).sum().item()
                total += label1.size(0) + label2.size(0)
        return val_loss / len(self.val_dataloader), 100.0 * correct / total

    def _checkpoint(self, val_accuracy: float, epoch: int) -> bool:
        """Save on improved val accuracy; return True if early stopping triggered."""
        if val_accuracy > self.best_val_accuracy:
            self.best_val_accuracy = val_accuracy
            self.best_epoch = epoch + 1
            self.epochs_no_improve = 0
            torch.save(self.model.state_dict(), self.checkpoint_path)
            return False
        self.epochs_no_improve += 1
        return self.epochs_no_improve >= self.patience

    def plot_losses(self) -> None:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 5))
        plt.plot(self.epoch_losses[10:], label="Train loss")
        if self.val_dataloader:
            plt.plot(self.val_losses[10:], label="Val loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training and Validation Loss")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_accuracies(self) -> None:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 5))
        plt.plot(self.train_accuracies, label="Train accuracy")
        if self.val_dataloader:
            plt.plot(self.val_accuracies, label="Val accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.title("Training and Validation Accuracy")
        plt.legend()
        plt.tight_layout()
        plt.show()
