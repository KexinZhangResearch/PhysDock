"""LightningDataModule: weighted random training systems (split over the DDP ranks), a fixed subset of them for validation (featurised like inference)."""
import random
from pathlib import Path

import lightning.pytorch as L
import torch

from Pomelo.data import CCDLibrary, FeatureConfig, PomeloDataloader, PomeloDataset


def _features_only(samples):
    """the training batch without metadata: one structure as it is, several stacked [B, ...] (padded to the same sizes)"""
    if len(samples) == 1:
        return samples[0].features
    return {k: torch.stack([s.features[k] for s in samples]) for k in samples[0].features}


class PomeloDataModule(L.LightningDataModule):
    """
    Args:
        features, val_features: FeatureConfig fields of training / validation
        root: the training set (train_val/, train_val_samples_weights.json)
        samples_per_epoch: weighted random training systems per epoch
        batch_size: structures per training step (stacked [B, ...]; 1: no batch dimension)
        num_workers, val_num_workers: dataloader workers
        num_val_systems: validation systems, a fixed random (seed) subset of the training systems
        ccd: the CCD library path
        seed: the seed of the validation subset and of the training sampler
        systems: a text file with system names (in root/train_val): train on these only, drawn uniformly, and validate on the first num_val_systems of them
    """

    def __init__(self, features: dict, val_features: dict, root: str, samples_per_epoch: int, batch_size: int = 1, num_workers: int = 8,
                 num_val_systems: int = 32, val_num_workers: int = 2, ccd: str = None, seed: int = 0, systems: str = None) -> None:
        super().__init__()
        self.features = FeatureConfig(**features)
        self.val_features = FeatureConfig(**val_features)
        self.root = Path(root)
        self.samples_per_epoch = samples_per_epoch
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.num_val_systems = num_val_systems
        self.val_num_workers = val_num_workers
        self.ccd_path = ccd
        self.seed = seed
        self.systems = systems
        self.train_set = self.val_set = None

    def setup(self, stage: str = None) -> None:
        if self.train_set is not None:
            return
        ccd = CCDLibrary(self.ccd_path)
        if self.systems is None:
            self.train_set = PomeloDataset.from_train_val(self.root, ccd=ccd, config=self.features)
            entries = sorted(random.Random(self.seed).sample(self.train_set.entries, min(self.num_val_systems, len(self.train_set))), key=lambda e: e.path)
        else:
            paths = [str(self.root / "train_val" / f"{name}.pkl.gz") for name in Path(self.systems).read_text().split()]
            self.train_set = PomeloDataset(paths, ccd, self.features, training=True, sample_weights=torch.ones(len(paths)), on_error="resample")
            entries = self.train_set.entries[:self.num_val_systems]
        self.val_set = PomeloDataset(entries, ccd, self.val_features, on_error="skip")

    def train_dataloader(self):
        start = self.trainer.global_step if self.trainer is not None else 0       # a resumed run: new draws
        return PomeloDataloader(self.train_set, batch_size=self.batch_size, weighted_sampling=True, num_samples=self.samples_per_epoch,
                                num_workers=self.num_workers, collate_fn=_features_only, distributed=True, seed=self.seed + 7919 * start,
                                pin_memory=torch.cuda.is_available())

    def val_dataloader(self):
        dist = torch.distributed.is_available() and torch.distributed.is_initialized()
        rank, world = (torch.distributed.get_rank(), torch.distributed.get_world_size()) if dist else (0, 1)
        return PomeloDataloader(self.val_set, num_workers=self.val_num_workers, sampler=list(range(rank, len(self.val_set), world)))
