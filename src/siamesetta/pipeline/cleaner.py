"""TTACleaner: noisy-label detection via a Siamese network + test-time augmentation."""

import copy
import csv
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import PIL
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm

from ..config import CleanerConfig
from ..data import DatasetPairs, DatasetSingle, dataset_labels
from ..losses import ContrastiveLoss
from ..data import HumanNoiseAdder, InstanceDependentNoiseAdder, LabelNoiseAdder
from ..seed import GLOBAL_SEED, make_generator, seed_worker
from ..nets import SiameseNetwork
from ..training import Tester
from ..training import Trainer
from ..data import BEST_12, eval_transform, select, train_transform


_CLEAN_COLOR = "#66BB6A"
_NOISY_COLOR = "#C62828"


def _to_pil(image) -> Image.Image:
    """Convert a CHW tensor (or passthrough a PIL image) to a PIL image."""
    if isinstance(image, PIL.Image.Image):
        return image
    if isinstance(image, torch.Tensor):
        if image.dim() == 4:
            image = image.squeeze(0)
        if image.shape[0] == 3:
            image = image.permute(1, 2, 0)
        return Image.fromarray((image * 255).clamp(0, 255).byte().numpy())
    raise ValueError(f"Unsupported image type: {type(image)}")


class TTACleaner:
    """Siamese + TTA noisy-label detector."""

    def __init__(self, config: CleanerConfig):
        self.cfg = config
        self.view_names = list(config.views) if config.views else list(BEST_12)
        self.tta_transforms = select(self.view_names, config.normalize_mean,
                                     config.normalize_std, config.image_size)
        if config.k_variants != len(self.view_names):
            print(f"note: k_variants={config.k_variants} but {len(self.view_names)} views are "
                  f"configured; _tta_predict cycles them, so views will repeat or be skipped")

        self.model: Optional[SiameseNetwork] = None
        self.trainer: Optional[Trainer] = None
        self.tester: Optional[Tester] = None
        self.train_noise_adder = None
        self.mem_loader = None
        self.trained = False

    def _new_model(self) -> SiameseNetwork:
        return SiameseNetwork(
            self.cfg.embedding_dim, self.cfg.num_classes, backbone=self.cfg.backbone,
            classifier_source=self.cfg.classifier_source,
            stem_maxpool=self.cfg.stem_maxpool, global_pool=self.cfg.global_pool,
            backbone_pretrained=self.cfg.backbone_pretrained,
        )

    def _setup_noise_adder(self, dataset) -> None:
        """Inject synthetic noise in place (if configured) and store the adder."""
        noise = self.cfg.noise
        if noise.type == "idn":
            sample, _ = dataset[0]
            if isinstance(sample, PIL.Image.Image):
                sample = transforms.ToTensor()(sample)
            image_size = sample.shape[0] * sample.shape[1] * sample.shape[2]
            self.train_noise_adder = InstanceDependentNoiseAdder(
                dataset, image_size=image_size, ratio=noise.level,
                num_classes=self.cfg.num_classes, rho_max=noise.rho_max,
            )
        elif noise.type == "iin":
            self.train_noise_adder = LabelNoiseAdder(
                dataset, noise_level=noise.level, num_classes=self.cfg.num_classes
            )
        elif noise.type in HumanNoiseAdder.PRESETS:
            path, key = HumanNoiseAdder.PRESETS[noise.type]
            self.train_noise_adder = HumanNoiseAdder(
                dataset,
                path=noise.human_path or path,
                label_key=noise.human_label_key or key,
                num_classes=self.cfg.num_classes,
            )
        else:
            self.train_noise_adder = None
            return

        self.train_noise_adder.add_noise()
        n_noisy = len(self.train_noise_adder.get_noisy_indices())
        verb = "present" if noise.type in HumanNoiseAdder.PRESETS else "injected"
        print(f"Noise {verb}: {n_noisy} / {len(dataset)} samples mislabeled ({noise.type}"
              f"{'/' + self.train_noise_adder.label_key if noise.type in HumanNoiseAdder.PRESETS else ''}).")

    def train_model(self, dataset, use_validation: bool = True, plot_progress: bool = True,
                    epoch_callback=None) -> None:
        """Inject noise (if any), stratified 90/10 split, train the Siamese net."""
        print(f"Training TTACleaner ({self.cfg.backbone} backbone)...")
        self._setup_noise_adder(dataset)
        self.model = self._new_model()

        tf_train = train_transform(self.cfg.normalize_mean, self.cfg.normalize_std,
                                   self.cfg.image_size)
        tf_val = eval_transform(self.cfg.normalize_mean, self.cfg.normalize_std)

        if use_validation:
            labels = dataset_labels(dataset)
            train_idx, val_idx = next(
                StratifiedKFold(n_splits=10, shuffle=True, random_state=GLOBAL_SEED).split(
                    np.arange(len(dataset)), labels
                )
            )
            train_dataset, val_dataset = Subset(dataset, train_idx), Subset(dataset, val_idx)
        else:
            train_dataset, val_dataset = dataset, None

        self.mem_loader = None
        if self.train_noise_adder is not None:
            noisy_idx = np.asarray(self.train_noise_adder.get_noisy_indices())
            if use_validation:
                noisy_idx = np.intersect1d(noisy_idx, train_idx)
            if len(noisy_idx):
                self.mem_loader = DataLoader(
                    DatasetSingle(Subset(dataset, noisy_idx.tolist()), transform=tf_val),
                    batch_size=self.cfg.batch_size, shuffle=False,
                    num_workers=self.cfg.num_workers,
                )

        train_loader = DataLoader(
            DatasetPairs(train_dataset, self.cfg.num_pairs, False, tf_train, seed=GLOBAL_SEED),
            batch_size=self.cfg.batch_size, shuffle=True, num_workers=self.cfg.num_workers,
            worker_init_fn=seed_worker, generator=make_generator(GLOBAL_SEED),
        )
        val_loader = None
        if val_dataset is not None:
            val_loader = DataLoader(
                DatasetPairs(
                    val_dataset, min(self.cfg.num_pairs // 4, len(val_dataset) * 2),
                    False, tf_val, seed=GLOBAL_SEED + 1,
                ),
                batch_size=self.cfg.batch_size, shuffle=False, num_workers=self.cfg.num_workers,
                worker_init_fn=seed_worker, generator=make_generator(GLOBAL_SEED + 1),
            )

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr,
                                      weight_decay=self.cfg.weight_decay)
        if self.cfg.lr_schedule == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.cfg.epochs, eta_min=self.cfg.lr * 0.02
            )
        elif self.cfg.lr_schedule == "constant":
            scheduler = None
        else:
            raise ValueError(
                f"unknown lr_schedule {self.cfg.lr_schedule!r}; expected 'constant' or 'cosine'"
            )

        self.trainer = Trainer(
            model=self.model,
            contrastive_criterion=ContrastiveLoss(margin=self.cfg.contrastive_margin),
            classifier_criterion=nn.CrossEntropyLoss(label_smoothing=self.cfg.label_smoothing),
            optimizer=optimizer,
            dataloader=train_loader,
            device=self.cfg.device,
            contrastive_ratio=self.cfg.contrastive_ratio,
            val_dataloader=val_loader,
            patience=self.cfg.patience,
            checkpoint_path=self.cfg.checkpoint_path,
            plot_progress=plot_progress,
            epoch_callback=epoch_callback,
            scheduler=scheduler,
            grad_accum_steps=self.cfg.grad_accum_steps,
        )
        self.trainer.train(self.cfg.epochs)
        self.trained = True
        print("Training complete.")

    def test_model(self, test_dataset) -> Tuple[float, float, float, float]:
        """Classification accuracy on a held-out test set (accuracy, prec, rec, f1)."""
        self._require_trained()
        tf = eval_transform(self.cfg.normalize_mean, self.cfg.normalize_std)
        loader = DataLoader(
            DatasetSingle(test_dataset, transform=tf),
            batch_size=self.cfg.batch_size, shuffle=False, num_workers=self.cfg.num_workers,
        )
        self.tester = Tester(self.model, loader, self.cfg.device, memorization_loader=self.mem_loader)
        return self.tester.test_single()

    @torch.no_grad()
    def _tta_predict(self, image) -> np.ndarray:
        """Classify k augmented views of one image in a single forward pass."""
        pil = _to_pil(image)
        views = torch.stack([
            self.tta_transforms[i % len(self.tta_transforms)](pil)
            for i in range(self.cfg.k_variants)
        ]).to(self.cfg.device)
        _, logits = self.model.classify(views)
        return logits.argmax(1).cpu().numpy()

    def evaluate_with_tta(self, dataset) -> Dict[str, Any]:
        """Score every sample for label noise via TTA; write one CSV row per sample."""
        self._require_trained()

        torch.manual_seed(GLOBAL_SEED)
        np.random.seed(GLOBAL_SEED)
        self.model.eval()

        has_noise = self.train_noise_adder is not None and self.cfg.noise.type != "none"
        noisy_set = set(np.asarray(self.train_noise_adder.get_noisy_indices()).tolist()) if has_noise else set()

        results: Dict[str, Any] = {"predictions": [], "labels": [], "accuracy": 0.0, "detailed_results": []}

        print("Evaluating with TTA...")
        for idx in tqdm(range(len(dataset))):
            image, label = dataset[idx]
            preds = self._tta_predict(image)
            mode, mode_count = self._mode(preds)

            if has_noise:
                noisy_label = int(dataset.targets[idx]) if hasattr(dataset, "targets") else label
                real_label = int(self.train_noise_adder.orginal_labels[idx])
                is_noisy = idx in noisy_set
            else:
                noisy_label = real_label = label
                is_noisy = False

            results["predictions"].append(mode)
            results["labels"].append(label)
            results["detailed_results"].append({
                "index": idx,
                "noisy_label": noisy_label,
                "is_noisy": is_noisy,
                "real_label": real_label,
                "mistakes": int(np.sum(preds != noisy_label)),
                "label_pred": mode,
                "mode_count": mode_count,
                "preds": "|".join(preds.astype(str)),
            })

        preds_np = np.array(results["predictions"])
        labels_np = np.array(results["labels"])
        results["accuracy"] = float(np.mean(preds_np == labels_np))
        print(f"Overall accuracy : {results['accuracy']:.4f}")

        if self.cfg.results_save_path:
            self._save_results_csv(results["detailed_results"])
        return results

    @staticmethod
    def _mode(preds: np.ndarray) -> Tuple[int, int]:
        """Most frequent predicted class and how many of the k views chose it."""
        classes, counts = np.unique(preds, return_counts=True)
        top = int(counts.argmax())
        return int(classes[top]), int(counts[top])

    def calc_cleaning_report(self, threshold: int, plot: bool = False) -> Dict[str, float]:
        """Detection metrics at `threshold` (mistakes >= threshold => noisy)."""
        df = self._load_results()
        pred_noisy = (df["mistakes"] >= threshold).astype(int).values
        real_noisy = self._coerce_bool(df["is_noisy"]).astype(int).values
        precision, recall, f1, _ = precision_recall_fscore_support(
            real_noisy, pred_noisy, average="binary", zero_division=0
        )
        metrics = {
            "threshold": threshold,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "accuracy": float(np.mean(pred_noisy == real_noisy)),
            "flagged": int(pred_noisy.sum()),
            "true_noisy": int(real_noisy.sum()),
        }
        print(f"[threshold={threshold}] P={precision:.4f} R={recall:.4f} "
              f"F1={f1:.4f} flagged={metrics['flagged']} true_noisy={metrics['true_noisy']}")
        if plot:
            from sklearn.metrics import confusion_matrix
            from ..data.noise import _plot_confusion
            _plot_confusion(confusion_matrix(real_noisy, pred_noisy), ["Clean", "Noisy"],
                            f"Noise Detection (threshold={threshold})")
        return metrics

    def sweep_thresholds(self, thresholds: List[int]) -> List[Dict[str, float]]:
        """Run calc_cleaning_report across thresholds; return one metrics dict each."""
        return [self.calc_cleaning_report(t) for t in thresholds]

    def calc_relabeling_report(self, threshold: int, relabel_threshold: int,
                               apply_to_dataset=None, plot: bool = False):
        """Relabel or remove the samples flagged noisy at the detection `threshold`."""
        df = self._load_results()
        df["is_noisy"] = self._coerce_bool(df["is_noisy"])

        flagged = df["mistakes"] >= threshold
        relabeled = df[flagged & (df["mode_count"] >= relabel_threshold)].copy()
        removed = df[flagged & (df["mode_count"] < relabel_threshold)].copy()
        total_acted = len(relabeled) + len(removed)

        relabel_noisy_correct = int(((relabeled["is_noisy"]) & (relabeled["label_pred"] == relabeled["real_label"])).sum())
        relabel_noisy_wrong = int(((relabeled["is_noisy"]) & (relabeled["label_pred"] != relabeled["real_label"])).sum())
        relabel_clean_damaged = int(((~relabeled["is_noisy"]) & (relabeled["label_pred"] != relabeled["real_label"])).sum())
        relabel_clean_noop = int(((~relabeled["is_noisy"]) & (relabeled["label_pred"] == relabeled["real_label"])).sum())
        remove_noisy = int(removed["is_noisy"].sum())
        remove_clean = int((~removed["is_noisy"]).sum())

        score_sum = 2 * relabel_noisy_correct - 2 * relabel_clean_damaged + remove_noisy - remove_clean
        truly_noisy = relabeled[relabeled["is_noisy"]]

        score_dict = {
            "relabeling_score": score_sum / total_acted if total_acted else 0.0,
            "relabeling_accuracy": int((relabeled["label_pred"] == relabeled["real_label"]).sum()) / len(relabeled) if len(relabeled) else 0.0,
            "relabeling_count": len(relabeled),
            "removed_count": len(removed),
            "fix_rate": int((truly_noisy["label_pred"] == truly_noisy["real_label"]).sum()) / len(truly_noisy) if len(truly_noisy) else 0.0,
            "collateral_damage": relabel_clean_damaged / len(relabeled) if len(relabeled) else 0.0,
            "relabel_noisy_correct": relabel_noisy_correct,
            "relabel_noisy_wrong": relabel_noisy_wrong,
            "relabel_clean_damaged": relabel_clean_damaged,
            "relabel_clean_noop": relabel_clean_noop,
            "remove_noisy": remove_noisy,
            "remove_clean": remove_clean,
        }

        print(f"\n===== Relabeling Report (detect>={threshold}, relabel>={relabel_threshold}) =====")
        print(f"Acted on (relabel+remove) : {total_acted}")
        print(f"Relabeled                 : {len(relabeled)}  (noisy fixed {relabel_noisy_correct}, "
              f"noisy mislabeled {relabel_noisy_wrong}, clean damaged {relabel_clean_damaged}, "
              f"clean no-op {relabel_clean_noop})")
        print(f"Removed (low agreement)   : {len(removed)}  (noisy {remove_noisy}, clean {remove_clean})")
        print(f"Relabeling score (-2..+2) : {score_dict['relabeling_score']:.4f}")
        print(f"Fix rate                  : {score_dict['fix_rate']:.4f}")
        print(f"Collateral damage         : {score_dict['collateral_damage']:.4f}")

        if apply_to_dataset is None:
            return relabeled, score_dict

        new_dataset = copy.deepcopy(apply_to_dataset)
        for _, row in relabeled.iterrows():
            new_dataset.targets[int(row["index"])] = int(row["label_pred"])
        remove_set = set(removed["index"].astype(int).tolist())
        keep_indices = [i for i in range(len(new_dataset)) if i not in remove_set]
        print(f"Final size                : {len(keep_indices)} / {len(new_dataset)}")
        return Subset(new_dataset, keep_indices), keep_indices, score_dict

    def cleaning_composition(self, threshold: int, relabel_threshold: int) -> Dict[str, float]:
        """Clean/noisy counts and noise ratios before and after cleaning at the given thresholds — the numbers behind plot_cleaning_composition, chart-free."""
        df = self._load_results()
        df["is_noisy"] = self._coerce_bool(df["is_noisy"])

        flagged = df["mistakes"] >= threshold
        relabeled = flagged & (df["mode_count"] >= relabel_threshold)
        removed = flagged & (df["mode_count"] < relabel_threshold)

        noisy_before = int(df["is_noisy"].sum())
        clean_before = len(df) - noisy_before

        kept = df[~removed]
        final_label = kept["noisy_label"].where(~relabeled[~removed], kept["label_pred"])
        noisy_after = int((final_label != kept["real_label"]).sum())
        clean_after = len(kept) - noisy_after

        return {
            "clean_before": clean_before, "noisy_before": noisy_before,
            "clean_after": clean_after, "noisy_after": noisy_after,
            "noise_ratio_before": noisy_before / len(df) if len(df) else 0.0,
            "noise_ratio_after": noisy_after / len(kept) if len(kept) else 0.0,
            "removed": len(df) - len(kept),
        }

    def plot_cleaning_composition(self, threshold: int, relabel_threshold: int) -> Dict[str, float]:
        """Grouped bars: clean vs noisy sample counts before and after cleaning (relabel/remove at the given thresholds), noise ratios in the caption."""
        import matplotlib.pyplot as plt

        comp = self.cleaning_composition(threshold, relabel_threshold)
        clean_before, noisy_before = comp["clean_before"], comp["noisy_before"]
        clean_after, noisy_after = comp["clean_after"], comp["noisy_after"]
        ratio_before, ratio_after = comp["noise_ratio_before"], comp["noise_ratio_after"]

        fig, ax = plt.subplots(figsize=(7, 5))
        x = np.arange(2)
        width = 0.34
        bars_clean = ax.bar(x - width / 2, [clean_before, clean_after], width,
                            label="Clean", color=_CLEAN_COLOR)
        bars_noisy = ax.bar(x + width / 2, [noisy_before, noisy_after], width,
                            label="Noisy", color=_NOISY_COLOR)
        ax.bar_label(bars_clean, fmt="%d", padding=2)
        ax.bar_label(bars_noisy, fmt="%d", padding=2)
        ax.set_xticks(x)
        ax.set_xticklabels(["Before cleaning", "After cleaning"])
        ax.set_ylabel("Sample count")
        ax.set_title("Dataset Composition: Clean vs Noisy")
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        fig.text(0.5, 0.02,
                 f"Noise ratio: {ratio_before:.2%} → {ratio_after:.2%}   "
                 f"(detect ≥ {threshold}, relabel ≥ {relabel_threshold}, "
                 f"{comp['removed']} removed)",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        plt.show()

        return comp

    def plot_mistakes_histogram(self, threshold: Optional[int] = None) -> None:
        df = self._load_results()
        self._hist(df, "mistakes", threshold, bins=range(0, self.cfg.k_variants + 2),
                   multiple="dodge", title="TTA Mistakes Distribution (Clean vs Noisy)",
                   xlabel=f"Mistakes out of {self.cfg.k_variants} TTA views")

    def _hist(self, df, column, marker, bins, multiple, title, xlabel) -> None:
        import matplotlib.pyplot as plt
        import seaborn as sns

        df = df.copy()
        df["is_noisy"] = self._coerce_bool(df["is_noisy"])
        plt.figure(figsize=(8, 5))
        sns.histplot(data=df, x=column, hue="is_noisy", bins=bins, multiple=multiple,
                     palette={False: _CLEAN_COLOR, True: _NOISY_COLOR})
        if marker is not None:
            plt.axvline(marker, color="black", linestyle="--", linewidth=1.5, label=f"threshold={marker}")
            plt.legend()
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel("Sample count")
        plt.tight_layout()
        plt.show()

    def save_model(self, path: str) -> None:
        if self.model is None:
            raise RuntimeError("No trained model to save.")
        torch.save(self.model.state_dict(), path)
        print(f"Model saved -> {path}")

    def load_model(self, path: str) -> None:
        if self.model is None:
            self.model = self._new_model()
        self.model.load_state_dict(torch.load(path, map_location=self.cfg.device, weights_only=True))
        self.model.to(self.cfg.device)
        self.trained = True
        print(f"Model loaded <- {path}")

    def _require_trained(self) -> None:
        if not self.trained:
            raise RuntimeError("Model must be trained (or loaded) first.")

    def _load_results(self):
        import pandas as pd

        if not self.cfg.results_save_path:
            raise RuntimeError("results_save_path not set — run evaluate_with_tta first.")
        return pd.read_csv(self.cfg.results_save_path)

    @staticmethod
    def _coerce_bool(series):
        """Robustly coerce a possibly-stringified boolean Series to real bools."""
        if series.dtype == bool:
            return series
        return series.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])

    def _save_results_csv(self, detailed_results: List[Dict]) -> None:
        path = self.cfg.results_save_path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fieldnames = ["index", "noisy_label", "is_noisy", "real_label",
                      "mistakes", "label_pred", "mode_count", "preds"]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(detailed_results)
        print(f"Results saved -> {path}")


def save_clean_indices(clean_indices: List[int], save_path: str) -> None:
    """Write clean sample indices to a single-column CSV."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index"])
        writer.writerows([[idx] for idx in clean_indices])
    print(f"Clean indices saved -> {save_path}")
