"""Classification-accuracy evaluation for a trained SiameseNetwork."""

import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from ..nets import SiameseNetwork


class Tester:
    """Compute weighted accuracy/precision/recall/F1 for the Siamese classifier."""

    def __init__(self, model: SiameseNetwork, dataloader, device: str, memorization_loader=None):
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.memorization_loader = memorization_loader
        self.memorization_ratio = None
        self.wrong_indices: list = []
        self.wrong_predictions: list = []

    def test_single(self) -> tuple:
        self.model.to(self.device)
        self.model.eval()
        labels, predictions = [], []
        with torch.no_grad():
            for img, label, _ in tqdm(self.dataloader, desc="Evaluating"):
                _, logits = self.model.classify(img.to(self.device))
                labels.extend(label.numpy())
                predictions.extend(logits.argmax(1).cpu().numpy())
        metrics = self._metrics(np.array(labels), np.array(predictions))
        if self.memorization_loader is not None:
            self.memorization_ratio = self._calc_memorization_ratio()
            print(f"Mem ratio : {self.memorization_ratio:.4f} "
                  f"(truly-noisy train samples predicted as their observed label)")
        return metrics

    @torch.no_grad()
    def _calc_memorization_ratio(self) -> float:
        """MARVEL Eq."""
        self.model.eval()
        memorized, total = 0, 0
        for img, label, _ in self.memorization_loader:
            _, logits = self.model.classify(img.to(self.device))
            memorized += (logits.argmax(1).cpu() == label).sum().item()
            total += label.size(0)
        return memorized / total if total else 0.0

    def test(self) -> tuple:
        self.model.to(self.device)
        self.model.eval()
        labels, predictions = [], []
        self.wrong_indices.clear()
        self.wrong_predictions.clear()
        with torch.no_grad():
            for img1, img2, label1, label2, idx1, idx2 in tqdm(self.dataloader, desc="Evaluating"):
                _, _, logits1, logits2 = self.model(img1.to(self.device), img2.to(self.device))
                for logits, label, idx in ((logits1, label1, idx1), (logits2, label2, idx2)):
                    pred = logits.argmax(1).cpu()
                    labels.extend(label.numpy())
                    predictions.extend(pred.numpy())
                    for k in (pred != label).nonzero(as_tuple=True)[0]:
                        self.wrong_indices.append(idx[k].item())
                        self.wrong_predictions.append((pred[k].item(), label[k].item()))
        return self._metrics(np.array(labels), np.array(predictions))

    def get_wrong_predictions(self) -> tuple:
        return self.wrong_indices, self.wrong_predictions

    @staticmethod
    def _metrics(labels: np.ndarray, predictions: np.ndarray) -> tuple:
        accuracy = accuracy_score(labels, predictions)
        precision = precision_score(labels, predictions, average="weighted", zero_division=0)
        recall = recall_score(labels, predictions, average="weighted", zero_division=0)
        f1 = f1_score(labels, predictions, average="weighted", zero_division=0)
        print(f"Accuracy  : {accuracy * 100:.2f}%")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1 Score  : {f1:.4f}")
        return accuracy, precision, recall, f1
