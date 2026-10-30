"""The featuriser of the v2 CCD (Pomelo.data_v2.ccd): Pomelo.data.featurizer.Featurizer with the per-component graph built from the stored entry instead of from
the RDKit molecule RDKit re-perceives from it.

Everything above the component (the pocket, the key residues, the assembly, the crop, the three-scale arrays, the padding) is the code of Pomelo.data.featurizer, so a
system featurised through this module and one featurised through Pomelo.data.featurizer differ only where the stored entry and the rebuilt molecule differ (a
disagreement the build records per component: comp.check.flags).
"""
import numpy as np

from Pomelo.data.featurizer import Featurizer as _Featurizer
from Pomelo.data.featurizer import FeatureConfig, Sample, SystemEntry  # noqa: F401  (re-exported)
from Pomelo.data_v2.component_graph import ComponentGraph


class Featurizer(_Featurizer):
    """Featurise one SystemEntry -> Sample (the settings and the output of Pomelo.data.featurizer.Featurizer)."""

    def graph(self, ccd: str, mask: np.ndarray) -> ComponentGraph:
        """The per-component features of a set of present heavy atoms (cached per CCD and mask: the training input repeats them)"""
        key = (ccd, mask.tobytes())
        if key in self._graphs:
            self._graphs.move_to_end(key)
            return self._graphs[key]
        g = ComponentGraph(ccd, self.ccd.conformer(ccd), mask)
        self._graphs[key] = g
        if len(self._graphs) > self.cache_size:
            self._graphs.popitem(last=False)
        return g
