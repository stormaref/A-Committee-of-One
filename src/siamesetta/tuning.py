"""Optuna hyperparameter search for the Siamese training phase of TTACleaner."""

import copy
import os
from dataclasses import dataclass, replace
from typing import Optional, Sequence, Tuple

import optuna
from sklearn.model_selection import train_test_split

from .config import CleanerConfig, DownstreamConfig
from .pipeline import FinalModelTester, TTACleaner
from .seed import GLOBAL_SEED, set_global_seed


class _ListDataset:
    """Materialized (PIL image, label) samples with the mutable .targets list TTACleaner requires for in-place noise injection."""

    def __init__(self, images, targets):
        self.images = images
        self.targets = list(targets)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        return self.images[idx], self.targets[idx]


@dataclass
class TunerConfig:
    """Search space and budget for SiameseTuner."""

    n_trials: int = 30
    subset_size: int = 15_000
    trial_epochs: int = 5

    lr_range: Tuple[float, float] = (1e-5, 1e-3)
    weight_decay_range: Tuple[float, float] = (1e-6, 1e-2)
    embedding_dims: Sequence[int] = (64, 128)
    backbones: Sequence[str] = ("resnet18", "resnet34")

    pruning: bool = True
    n_startup_trials: int = 5
    n_warmup_epochs: int = 2

    study_name: str = "siamese-tta"
    storage_path: Optional[str] = None
    work_dir: str = "optuna_work"
    seed: int = GLOBAL_SEED


class SiameseTuner:
    """Optuna TPE search over the Siamese training hyperparameters."""

    def __init__(self, base_config: CleanerConfig, tuner_config: TunerConfig, dataset):
        self.base_cfg = base_config
        self.cfg = tuner_config
        self.subset = self._stratified_subset(dataset, tuner_config.subset_size, tuner_config.seed)
        self.study = None

    @staticmethod
    def _stratified_subset(dataset, size: int, seed: int) -> _ListDataset:
        targets = [int(t) for t in dataset.targets]
        if size >= len(targets):
            indices = range(len(targets))
        else:
            indices, _ = train_test_split(
                range(len(targets)), train_size=size, stratify=targets, random_state=seed
            )
        return _ListDataset([dataset[i][0] for i in indices], [targets[i] for i in indices])

    def _suggest_config(self, trial) -> CleanerConfig:
        params = {
            "lr": trial.suggest_float("lr", *self.cfg.lr_range, log=True),
            "weight_decay": trial.suggest_float("weight_decay", *self.cfg.weight_decay_range, log=True),
            "embedding_dim": int(trial.suggest_categorical("embedding_dim", list(self.cfg.embedding_dims))),
            "backbone": trial.suggest_categorical("backbone", list(self.cfg.backbones)),
        }
        return replace(
            self.base_cfg, **params,
            epochs=self.cfg.trial_epochs,
            checkpoint_path=os.path.join(self.cfg.work_dir, f"trial_{trial.number}.pth"),
            results_save_path=None,
        )

    def _objective(self, trial) -> float:
        set_global_seed(self.cfg.seed)
        cfg = self._suggest_config(trial)

        def prune_callback(epoch: int, val_acc: float) -> None:
            trial.report(val_acc, epoch)
            if self.cfg.pruning and trial.should_prune():
                raise optuna.TrialPruned()

        cleaner = TTACleaner(cfg)
        trial_ds = copy.deepcopy(self.subset)
        cleaner.train_model(trial_ds, use_validation=True, plot_progress=False,
                            epoch_callback=prune_callback)

        trial.set_user_attr("best_epoch", int(cleaner.trainer.best_epoch))
        return float(cleaner.trainer.best_val_accuracy)

    def tune(self) -> dict:
        """Run the study; returns the best hyperparameters (also on .study)."""
        os.makedirs(self.cfg.work_dir, exist_ok=True)
        sampler = optuna.samplers.TPESampler(seed=self.cfg.seed)
        pruner = (
            optuna.pruners.MedianPruner(
                n_startup_trials=self.cfg.n_startup_trials,
                n_warmup_steps=self.cfg.n_warmup_epochs)
            if self.cfg.pruning else optuna.pruners.NopPruner()
        )
        storage = f"sqlite:///{self.cfg.storage_path}" if self.cfg.storage_path else None
        self.study = optuna.create_study(
            direction="maximize", sampler=sampler, pruner=pruner,
            study_name=self.cfg.study_name, storage=storage,
            load_if_exists=storage is not None,
        )
        self.study.optimize(self._objective, n_trials=self.cfg.n_trials, gc_after_trial=True)

        best = self.study.best_trial
        print(f"\nBest val accuracy : {self.study.best_value:.2f}%")
        print(f"Best params       : {self.study.best_params}")
        print(f"Checkpointed epoch: {best.user_attrs.get('best_epoch')}")
        return self.study.best_params

    @property
    def best_params(self) -> Optional[dict]:
        return self.study.best_params if self.study is not None else None

    def trials_dataframe(self):
        """The study's trials as a pandas DataFrame (params, value, state)."""
        if self.study is None:
            raise RuntimeError("Run tune() first.")
        return self.study.trials_dataframe()


@dataclass
class DownstreamTunerConfig:
    """Search space and budget for DownstreamTuner."""

    n_trials: int = 25
    trial_epochs: int = 30

    lr_range: Tuple[float, float] = (1e-4, 5e-3)
    weight_decay_range: Tuple[float, float] = (1e-6, 1e-2)
    label_smoothings: Sequence[float] = (0.0, 0.05, 0.1, 0.2)
    warmup_epochs: Sequence[int] = (0, 3, 5)

    archs: Optional[Sequence[str]] = None
    search_hyperparams: bool = True
    grid_search: bool = False

    optimizers: Optional[Sequence[str]] = None
    sgd_lr_range: Tuple[float, float] = (0.01, 0.3)
    sgd_weight_decay_range: Tuple[float, float] = (1e-5, 5e-3)
    momentums: Sequence[float] = (0.9, 0.95)
    lr_schedules: Optional[Sequence[str]] = None
    dropouts: Optional[Sequence[float]] = None

    trial_patience: Optional[int] = None

    pruning: bool = True
    n_startup_trials: int = 5
    n_warmup_epochs: int = 5

    timeout_s: Optional[int] = None

    study_name: str = "downstream"
    storage_path: Optional[str] = None
    work_dir: str = "optuna_work"
    seed: int = GLOBAL_SEED


class DownstreamTuner:
    """Optuna search over the downstream classifier's recipe and (optionally) its architecture."""

    def __init__(self, base_config: DownstreamConfig, tuner_config: DownstreamTunerConfig,
                 train_dataset):
        self.base = base_config
        self.cfg = tuner_config
        self.train_dataset = train_dataset
        self.study: Optional[optuna.Study] = None

    def _suggest_config(self, trial) -> DownstreamConfig:
        params = {}
        opt_kind = self.base.optimizer
        if self.cfg.optimizers:
            opt_kind = trial.suggest_categorical("optimizer", list(self.cfg.optimizers))
            params["optimizer"] = opt_kind
        if self.cfg.search_hyperparams:
            if opt_kind == "sgd":
                params["lr"] = trial.suggest_float("sgd_lr", *self.cfg.sgd_lr_range, log=True)
                params["weight_decay"] = trial.suggest_float(
                    "sgd_weight_decay", *self.cfg.sgd_weight_decay_range, log=True)
                params["momentum"] = trial.suggest_categorical(
                    "momentum", list(self.cfg.momentums))
            else:
                params["lr"] = trial.suggest_float("lr", *self.cfg.lr_range, log=True)
                params["weight_decay"] = trial.suggest_float(
                    "weight_decay", *self.cfg.weight_decay_range, log=True)
            params["label_smoothing"] = trial.suggest_categorical(
                "label_smoothing", list(self.cfg.label_smoothings))
            params["warmup_epochs"] = trial.suggest_categorical(
                "warmup_epochs", list(self.cfg.warmup_epochs))
        if self.cfg.lr_schedules:
            params["lr_schedule"] = trial.suggest_categorical(
                "lr_schedule", list(self.cfg.lr_schedules))
        if self.cfg.archs:
            params["arch"] = trial.suggest_categorical("arch", list(self.cfg.archs))
        if self.cfg.dropouts:
            arch_now = params.get("arch", self.base.arch)
            if str(arch_now).startswith("wrn-"):
                params["dropout"] = trial.suggest_categorical("dropout", list(self.cfg.dropouts))
        return replace(
            self.base,
            total_epochs=self.cfg.trial_epochs,
            patience=self.cfg.trial_patience or self.cfg.trial_epochs + 1,
            eval_test_each_epoch=False,
            label=f"TRIAL-{trial.number}",
            checkpoint_path=os.path.join(self.cfg.work_dir, f"trial_{trial.number}.pth"),
            **params,
        )

    def _objective(self, trial) -> float:
        set_global_seed(self.cfg.seed)
        cfg = self._suggest_config(trial)

        def prune_callback(epoch: int, val_acc: float) -> None:
            trial.report(val_acc, epoch)
            if self.cfg.pruning and trial.should_prune():
                raise optuna.TrialPruned()

        tester = FinalModelTester(cfg, train_dataset=self.train_dataset)
        history = tester.train(plot_progress=False, epoch_callback=prune_callback)
        trial.set_user_attr("best_epoch", int(tester.best_epoch))
        if "test_accuracy" in history:
            trial.set_user_attr("test_accuracy", float(history["test_accuracy"]))
        return float(history["best_val_accuracy"])

    def tune(self) -> dict:
        """Run the study; returns the best hyperparameters (also on .study)."""
        os.makedirs(self.cfg.work_dir, exist_ok=True)
        grid = self._grid_space() if self.cfg.grid_search else None
        sampler = (optuna.samplers.GridSampler(grid, seed=self.cfg.seed) if grid
                   else optuna.samplers.TPESampler(seed=self.cfg.seed))
        pruner = (
            optuna.pruners.MedianPruner(
                n_startup_trials=self.cfg.n_startup_trials,
                n_warmup_steps=self.cfg.n_warmup_epochs)
            if self.cfg.pruning else optuna.pruners.NopPruner()
        )
        storage = f"sqlite:///{self.cfg.storage_path}" if self.cfg.storage_path else None
        self.study = optuna.create_study(
            direction="maximize", sampler=sampler, pruner=pruner,
            study_name=self.cfg.study_name, storage=storage,
            load_if_exists=storage is not None,
        )
        n_trials = self.cfg.n_trials
        if grid:
            size = 1
            for values in grid.values():
                size *= len(values)
            n_trials = size
        already = len([t for t in self.study.trials
                       if t.state in (optuna.trial.TrialState.COMPLETE,
                                      optuna.trial.TrialState.PRUNED)])
        remaining = max(n_trials - already, 0)
        if already:
            print(f"resuming study '{self.cfg.study_name}': {already} trials already done, "
                  f"{remaining} of {n_trials} left")
        if remaining:
            self.study.optimize(self._objective, n_trials=remaining,
                                timeout=self.cfg.timeout_s, gc_after_trial=True)

        print(f"\nBest val accuracy : {self.study.best_value*100:.2f}%")
        print(f"Best params       : {self.study.best_params}")
        print(f"Checkpointed epoch: {self.study.best_trial.user_attrs.get('best_epoch')}")
        return self.study.best_params

    def _grid_space(self) -> dict:
        """The exhaustive space for GridSampler; raises if it cannot be enumerated."""
        if self.cfg.search_hyperparams:
            raise ValueError(
                "grid_search=True needs search_hyperparams=False: lr and weight_decay "
                "are continuous ranges and GridSampler cannot enumerate them. Pin the "
                "recipe on the base DownstreamConfig and grid the categoricals.")
        space = {}
        if self.cfg.optimizers:
            space["optimizer"] = list(self.cfg.optimizers)
        if self.cfg.lr_schedules:
            space["lr_schedule"] = list(self.cfg.lr_schedules)
        if self.cfg.archs:
            space["arch"] = list(self.cfg.archs)
        if not space:
            raise ValueError("grid_search=True with nothing to grid over; set archs=[...], "
                             "optimizers=[...] or lr_schedules=[...]")
        return space

    def final_config(self, **overrides) -> DownstreamConfig:
        """The base config with the tuned params applied, back at full schedule."""
        if self.study is None:
            raise RuntimeError("Run tune() first.")
        return replace(self.base, **{**self._as_config_kwargs(self.study.best_params),
                                     **overrides})

    @staticmethod
    def _as_config_kwargs(params: dict) -> dict:
        """Trial parameter names -> DownstreamConfig field names."""
        rename = {"sgd_lr": "lr", "sgd_weight_decay": "weight_decay"}
        return {rename.get(k, k): v for k, v in params.items()}

    @property
    def best_params(self) -> Optional[dict]:
        return self.study.best_params if self.study is not None else None

    def trials_dataframe(self):
        if self.study is None:
            raise RuntimeError("Run tune() first.")
        return self.study.trials_dataframe()
