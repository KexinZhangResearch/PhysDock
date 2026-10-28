"""Datasets of systems, their batches and samplers."""
import glob
import logging
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from Pomelo.data.ccd import CCDLibrary
from Pomelo.data.featurizer import FeatureConfig, Featurizer, Sample, SystemEntry
from Pomelo.utils.io import load_json

logger = logging.getLogger(__name__)


class PomeloDataset(Dataset):
    """Dataset of systems.

    Args:
        entries: SystemEntry objects or pickle paths
        ccd: CCDLibrary or its path
        config: FeatureConfig
        training: training mode (random settings, padding)
        sample_weights: per-entry weights for weighted sampling
        on_error: "raise", "skip" (return None) or "resample" (featurise a random other entry)
    """

    def __init__(self, entries, ccd, config: FeatureConfig = None, training: bool = False, sample_weights=None, on_error: str = "raise",
                 max_retries: int = 10) -> None:
        if on_error not in ("raise", "skip", "resample"):
            raise ValueError(f"on_error must be 'raise', 'skip' or 'resample', got {on_error!r}")
        self.entries = [e if isinstance(e, SystemEntry) else SystemEntry(str(e)) for e in entries]
        if sample_weights is not None and len(sample_weights) != len(self.entries):
            raise ValueError(f"{len(sample_weights)} sample weights for {len(self.entries)} entries")
        self.ccd = ccd if isinstance(ccd, CCDLibrary) else CCDLibrary(ccd)
        self.featurizer = Featurizer(self.ccd, config, training)
        self.config = self.featurizer.config
        self.training = training
        self.sample_weights = None if sample_weights is None else torch.as_tensor(sample_weights, dtype=torch.double)
        self.on_error = on_error
        self.max_retries = max_retries

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> Optional[Sample]:
        entry = self.entries[index]
        for _ in range(1 + (self.max_retries if self.on_error == "resample" else 0)):
            try:
                return self.featurizer(entry)
            except Exception as error:  # noqa: BLE001
                if self.on_error == "raise":
                    raise
                logger.warning("failed to featurise %s: %s: %s", entry.path, type(error).__name__, error)
                if self.on_error == "skip":
                    return None
                entry = self.entries[random.randrange(len(self.entries))]
        raise RuntimeError(f"no system could be featurised in {self.max_retries} attempts after {self.entries[index].path}")

    @classmethod
    def from_train_val(cls, root, **kwargs) -> "PomeloDataset":
        """the training set: root/train_val/*.pkl.gz, weighted by root/train_val_samples_weights.json (training, resample)"""
        root = Path(root)
        paths = sorted(glob.glob(str(root / "train_val" / "*.pkl.gz")))
        if not paths:
            raise FileNotFoundError(f"no system in {root / 'train_val'}")
        weights = None
        if (root / "train_val_samples_weights.json").is_file():
            table = load_json(root / "train_val_samples_weights.json")
            weights = [table[SystemEntry(p).name] for p in paths]
        kwargs.setdefault("training", True)
        kwargs.setdefault("on_error", "resample")
        return cls(paths, sample_weights=weights, **kwargs)


def batched(features: dict) -> dict:
    """the features with a leading batch dimension (one structure without it: [None] added)"""
    return features if features["x_gt"].dim() == 3 else {k: v[None] if torch.is_tensor(v) else v for k, v in features.items()}


def collate(samples):
    """the features of a batch: one structure as it is (no batch dimension), several stacked [B, ...] (the training features are padded to the same sizes);
    None for a system that could not be featurised"""
    samples = [s for s in samples if s is not None]
    if not samples:
        return None
    if len(samples) == 1:
        return samples[0]
    return Sample({k: torch.stack([s.features[k] for s in samples]) for k in samples[0].features}, [s.meta for s in samples])


def seed_worker(worker_id: int) -> None:
    """worker_init_fn: seed NumPy per worker (torch only seeds random / torch) and use one torch thread; DDP ranks > 0 get an offset"""
    seed = torch.initial_seed() % 2 ** 32
    rank = torch.distributed.get_rank() if torch.distributed.is_available() and torch.distributed.is_initialized() else 0
    if rank > 0:
        seed = (seed + 1000003 * rank) % 2 ** 32
        random.seed(seed)
        torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)


class WeightedDistributedSampler(torch.utils.data.Sampler):
    """Weighted sampling with replacement, split over DDP ranks: every rank draws num_samples / world_size indices from its own random stream (seed + epoch +
    rank)."""

    def __init__(self, weights, num_samples: int, seed: int = 0) -> None:
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        dist = torch.distributed.is_available() and torch.distributed.is_initialized()
        self.rank = torch.distributed.get_rank() if dist else 0
        self.world_size = torch.distributed.get_world_size() if dist else 1
        self.num_samples = -(-num_samples // self.world_size)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + 1000003 * self.epoch + self.rank)
        return iter(torch.multinomial(self.weights, self.num_samples, replacement=True, generator=g).tolist())


def PomeloDataloader(dataset: PomeloDataset, batch_size: int = 1, num_workers: int = 0, weighted_sampling: bool = False, num_samples: int = None,
                     seed: int = None, distributed: bool = False, **kwargs) -> DataLoader:
    """DataLoader with collate, per-worker seeding and optional weighted sampling (dataset.sample_weights; distributed: split over the DDP ranks)"""
    sampler = kwargs.pop("sampler", None)
    if weighted_sampling:
        if distributed:
            sampler = WeightedDistributedSampler(dataset.sample_weights, num_samples or len(dataset), seed or 0)
        else:
            g = torch.Generator()
            g.manual_seed(seed or 0)
            sampler = WeightedRandomSampler(dataset.sample_weights, num_samples or len(dataset), replacement=True, generator=g)
    kwargs.setdefault("collate_fn", collate)
    kwargs.setdefault("worker_init_fn", seed_worker)
    kwargs.setdefault("persistent_workers", num_workers > 0)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, **kwargs)
