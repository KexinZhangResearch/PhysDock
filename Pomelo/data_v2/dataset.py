"""The dataset of SystemEntry -> Sample of the v2 CCD: Pomelo.data.dataset.PomeloDataset with the v2 library and featuriser. The collate, the samplers and the
dataloader are the ones of Pomelo.data.dataset, so a batch of this dataset has the same keys and shapes."""
import torch

from Pomelo.data.dataset import PomeloDataloader, batched, collate, seed_worker  # noqa: F401  (re-exported)
from Pomelo.data.dataset import PomeloDataset as _PomeloDataset
from Pomelo.data.featurizer import FeatureConfig, SystemEntry
from Pomelo.data_v2.ccd import CCDLibrary
from Pomelo.data_v2.featurizer import Featurizer

__all__ = ["PomeloDataset", "PomeloDataloader", "batched", "collate"]


class PomeloDataset(_PomeloDataset):
    """Dataset of systems, the args of Pomelo.data.dataset.PomeloDataset: the entries, the v2 CCD library (or its path), the FeatureConfig, the training switch,
    the sample weights and the policy for a system that fails to featurise ("raise", "skip" or "resample"). from_train_val is the classmethod of the base class."""

    def __init__(self, entries, ccd, config: FeatureConfig = None, training: bool = False, sample_weights=None, on_error: str = "raise",
                 max_retries: int = 10) -> None:
        if on_error not in ("raise", "skip", "resample"):
            raise ValueError(
                f"on_error must be 'raise', 'skip' or 'resample', got {on_error!r}")
        self.entries = [e if isinstance(
            e, SystemEntry) else SystemEntry(str(e)) for e in entries]
        if sample_weights is not None and len(sample_weights) != len(self.entries):
            raise ValueError(
                f"{len(sample_weights)} sample weights for {len(self.entries)} entries")
        self.ccd = ccd if isinstance(ccd, CCDLibrary) else CCDLibrary(ccd)
        self.featurizer = Featurizer(self.ccd, config, training)
        self.config = self.featurizer.config
        self.training = training
        self.sample_weights = None if sample_weights is None else torch.as_tensor(
            sample_weights, dtype=torch.double)
        self.on_error = on_error
        self.max_retries = max_retries
