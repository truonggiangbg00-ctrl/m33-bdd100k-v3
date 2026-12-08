"""Deterministic seeding helpers for reproducible splits, data loaders, and training."""

import random

import numpy as np


def seed_everything(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def seed_worker(worker_id):
    try:
        import torch

        base = torch.initial_seed()
    except ImportError:
        base = 33
    s = (int(base) + int(worker_id)) % (2**32)
    np.random.seed(s)
    random.seed(s)
