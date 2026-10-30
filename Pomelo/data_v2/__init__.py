"""Pomelo's data pipeline, v2: the CCD of scripts/data/build_ccd.py (data/ccd_v2.pkl.gz) on the three scales of the features, and the featuriser that reads it.

* ccd.py             the CCD library: the conformer scale (an entry), the atom scale (every atom, H included, with what the mmCIF parser needs), the fragment
                     scale (the rigid groups of the reference, their rigid sets as stored coordinates) and the bonds as stored
* rigid_groups.py    the rigid groups of a component from its bond graph alone (the rule Pomelo.data.rigid_groups misses the metal test of)
* component_graph.py the per-component part of the features from a stored entry (Pomelo.data.featurizer.ComponentGraph without an RDKit walk)
* featurizer.py      Pomelo.data.featurizer.Featurizer with the v2 ComponentGraph
* dataset.py         PomeloDataset, collate, PomeloDataloader
"""
from Pomelo.data_v2.ccd import CCDConformer, CCDLibrary, Component
from Pomelo.data_v2.dataset import PomeloDataloader, PomeloDataset, batched, collate
from Pomelo.data_v2.featurizer import FeatureConfig, Featurizer, Sample, SystemEntry

__all__ = ["CCDConformer", "CCDLibrary", "Component", "PomeloDataset", "PomeloDataloader", "batched", "collate", "FeatureConfig", "Featurizer", "Sample",
           "SystemEntry"]
