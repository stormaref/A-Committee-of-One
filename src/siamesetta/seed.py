"""Centralized seeding so a whole run is reproducible from one GLOBAL_SEED."""

import os
import random

import numpy as np
import torch

GLOBAL_SEED: int = 42


def set_global_seed(seed: int = GLOBAL_SEED, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn that re-seeds NumPy/Python inside each worker."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int = GLOBAL_SEED) -> torch.Generator:
    """Seeded generator for deterministic DataLoader shuffling."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g
