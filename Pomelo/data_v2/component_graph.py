"""The per-component part of the features, built from the stored CCD (Pomelo.data_v2.ccd) instead of an RDKit molecule: the same values as
Pomelo.data.featurizer.ComponentGraph, which walks the molecule RDKit re-perceives from the same entry.

The bonds come from `bond.order` (1 single, 2 double, 3 triple, 4 AROM in the CCD table) and `bond.flags` (aromatic, ring, conjugated, metal, rotatable, E/Z), so that
the bond type one-hot, the ring and conjugation bits and the rotatable bonds of the two implementations agree: an aromatic bond is one the perception sees as aromatic
(whatever Kekulé order the CCD table writes), and the rotatable bonds are the cut bonds of the stored rigid groups under the present atoms.

The three scales of the file: the atoms (ref_feat, the atom features, the bonds of the component), the fragments (the rigid groups of the present atoms, their rigid
sets) and the conformer (the reference coordinates they are all expressed in).
"""
import numpy as np

from Pomelo.data.constants.periodic_table import PeriodicTable
from Pomelo.data.featurizer import ATOM_COLUMNS, N_BOND_FEAT, RWSE_STEPS, signed_volume_np
from Pomelo.data_v2.ccd import B_AROMATIC, B_CONJUGATED, B_RING

# the CCD bond order -> the one-hot slot of BOND_TYPES (Chem.BondType.SINGLE .. AROMATIC)
BOND_TYPE = {1: 0, 2: 1, 3: 2, 4: 3}
# (the slot after the four types)
OTHER = 4


class ComponentGraph:
    """the per-component part of the features (cached per CCD and set of present atoms): local atom indices 0 .. n - 1 (the present atoms in CCD order)"""

    def __init__(self, ccd: str, conf, mask: np.ndarray) -> None:
        present = np.flatnonzero(mask)
        n_full, n = len(mask), len(present)
        local = -np.ones(n_full, dtype=np.int64)
        local[present] = np.arange(n)
        self.atoms = present
        self.n = n
        # (the stored reference already carries the REF_SWAPS of Pomelo.data.featurizer: ARG NH1 / NH2)
        ref = np.array(conf.ref_feat[:, :3], dtype=np.float64)
        self.has_ref = bool(n_full < 2 or np.abs(
            ref - ref.mean(0)).max() > 1e-6)
        self.ref = ref[present]

        rg = conf.rigid_groups(mask) if n else None
        if rg is not None:
            order, flags = conf.bond_order, conf.bond_flags
            cut = {frozenset((int(i), int(j))) for i, j in rg.cut}
            bonds, feat = [], []
            for k, (i, j) in enumerate(conf.bond_index.tolist()):
                if not (mask[i] and mask[j]):
                    continue
                t = BOND_TYPE.get(int(order[k]), OTHER)
                # (the CCD table may write a Kekulé order for an aromatic bond)
                if int(flags[k]) & B_AROMATIC:
                    t = 3
                f = np.zeros(N_BOND_FEAT, dtype=np.float32)
                f[t] = 1
                f[5:8] = (bool(int(flags[k]) & B_RING), bool(
                    int(flags[k]) & B_CONJUGATED), frozenset((i, j)) in cut)
                bonds.append((local[i], local[j]))
                feat.append(f)
            g = rg.group[present]
            sets = [local[s] for s in rg.rigid_sets]
            n_cut = np.zeros(n, dtype=np.float32)
            # (both atoms present: the cut bonds of the mask)
            for i, j in rg.cut:
                n_cut[local[i]] += 1
                n_cut[local[j]] += 1
        # (no present atom: the empty graph)
        else:
            bonds, feat = [], []
            g = np.zeros(n, dtype=np.int64)
            sets = [np.zeros(0, dtype=np.int64)]
            n_cut = np.zeros(n, dtype=np.float32)
        uniq = {}
        self.group = np.array([uniq.setdefault(x, len(uniq)) for x in g.tolist(
        )], dtype=np.int64)       # fragments in the order of their first atom
        old = {v: k for k, v in uniq.items()}
        self.rigid_sets = [np.sort(sets[old[k]]) for k in range(len(uniq))]
        self.n_fragments = len(uniq)
        self.bonds = np.array(bonds, dtype=np.int64).reshape(-1, 2)
        self.bond_feat = np.array(
            feat, dtype=np.float32).reshape(-1, N_BOND_FEAT)
        self.n_cut = n_cut
        nbrs = [[] for _ in range(n)]
        for i, j in self.bonds.tolist():
            nbrs[i].append(j)
            nbrs[j].append(i)
        self.nbrs = [sorted(x) for x in nbrs]
        self.nbr3 = np.array([(x + [0, 0, 0])[:3] if len(x) >= 3 else [0, 0, 0]
                             for x in self.nbrs], dtype=np.int64).reshape(-1, 3)
        self.has3 = np.array(
            [len(x) >= 3 for x in self.nbrs], dtype=np.float32)
        self.v_ref = signed_volume_np(
            self.ref, self.nbr3, self.has3) * float(self.has_ref) if n else np.zeros(0)
        adj = np.zeros((n, n))
        for i, j in self.bonds.tolist():
            adj[i, j] = adj[j, i] = 1
        p = adj / np.maximum(adj.sum(1, keepdims=True), 1)
        walk, rw = p, np.zeros((n, RWSE_STEPS), dtype=np.float32)
        for k in range(RWSE_STEPS):
            rw[:, k] = np.diagonal(walk)
            walk = walk @ p
        self.rwse = rw
        self.atom_feat = np.asarray(conf.ref_feat, dtype=np.float32)[
            present][:, ATOM_COLUMNS]
        self.ref_feat = np.asarray(conf.ref_feat, dtype=np.float32)[present]
        self.atom_names = [conf.atom_names[i] for i in present]
        self.elements = [PeriodicTable[conf.elements[i]] for i in present]
        self.entries = int(sum(len(s) for s in self.rigid_sets))
