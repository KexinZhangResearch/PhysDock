"""Pomelo's data pipeline.

* ccd.py           CCD library (reference conformers of chemical components)
* rigid_groups.py  the rigid groups of a component from its molecular graph
* featurizer.py    a system pickle -> the three-scale features (FeatureConfig, SystemEntry, Featurizer)
* meta.py          SystemMeta (atom names etc., PDB writing)
* dataset.py       PomeloDataset, collate, PomeloDataloader
"""
from Pomelo.data.ccd import CCDLibrary
from Pomelo.data.dataset import PomeloDataloader, PomeloDataset, batched, collate
from Pomelo.data.featurizer import FeatureConfig, Featurizer, Sample, SystemEntry
from Pomelo.data.meta import SystemMeta
