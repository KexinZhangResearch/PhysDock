"""Rigid groups of a chemical component from its heavy-atom bond graph alone (the bonds of its CCD entry; no conformer), for the reference-conformer features:
the reference is exact up to a rigid motion inside a rigid set only, so its vectors are aligned per group.

1. rotatable bonds (cut): a single bond, not in a ring, not amide-like (C(=X)-N, C(=X)-O, C(=X)-S with X = O, S, N: amides, esters, carbamates, ureas, amidines,
   guanidinium), both atoms of heavy degree >= 2 in the component (a rotation about a bond to a terminal atom moves nothing), neither sp (an atom of a triple bond
   or a cumulene: the atoms beyond it lie on the axis). Ring, double, aromatic and metal / dative bonds are never cut: a coordination bond is written as a single
   bond by the CCD, but a metal complex does not hinge there (Pomelo.data.rigid_groups misses this test, hence this module).
2. groups: the connected components of the graph without the cut bonds, a partition of the atoms (every atom in one group: the pool / unpool of the group scale).
3. rigid sets: a group and the far atom of every cut bond of the group (a rotation about a cut bond leaves both of its atoms in place): the maximal rigid set of
   the group, what its reference is aligned on (a group of one atom between two rotatable bonds: itself and its two neighbours). Two rigid sets share the two
   atoms of a cut bond (adjacent groups) or the one atom both are cut-bonded to, never more.

The rule is split in two halves so that the CCD can store the first one per bond (`bond.flags` bit "rotatable", computed on the whole component) and the loader
only re-applies the degree test of a partial set of present atoms (`rotatable`): `eligible` is the mask-independent half, `rotatable` the whole rule.
"""
import numpy as np

# rdkit Chem.HybridizationType: UNSPECIFIED 0, S 1, SP 2, SP2 3, SP3 4, SP2D 5, SP3D 6, SP3D2 7, OTHER 8
HYB_SP = 2
SINGLE = 1
DOUBLE = 2
TERMINAL = (7, 8, 16)                       # N, O, S
CARBON = 6
# alkali, alkaline earth, post-transition (Al, Ga, In, Sn, Tl, Pb, Bi, Po) and transition metals, lanthanides, actinides
METAL_Z = frozenset(range(3, 5)) | frozenset(range(11, 14)) | frozenset(range(19, 32)) | frozenset(range(37, 51)) | \
    frozenset(range(55, 85)) | frozenset(range(87, 119))


class RigidGroups:
    """group [n] the group of every atom (0 .. n_groups - 1; an absent atom a group of its own), rigid_sets: the atoms of the rigid set of every group, cut: the
    rotatable bonds (i, j)"""

    __slots__ = ("group", "rigid_sets", "cut")

    def __init__(self, group: np.ndarray, rigid_sets, cut) -> None:
        self.group = group
        self.rigid_sets = rigid_sets
        self.cut = cut

    @property
    def n_groups(self) -> int:
        return len(self.rigid_sets)

    def __repr__(self) -> str:
        return f"RigidGroups(n_atoms={len(self.group)}, n_groups={self.n_groups}, n_cut={len(self.cut)})"


def metals(elements: np.ndarray) -> np.ndarray:
    """[n] bool: the atoms of a metal (a CCD element symbol to its atomic number)"""
    return np.isin(elements, list(METAL_Z))


def _carbonyl_carbon(n_atoms: int, elements: np.ndarray, i: np.ndarray, j: np.ndarray, order: np.ndarray) -> np.ndarray:
    """[n] bool: the atom is a C with a double bond to an N, O or S"""
    out = np.zeros(n_atoms, dtype=bool)
    double = np.flatnonzero(order == DOUBLE)
    for a, b in ((i[double], j[double]), (j[double], i[double])):
        sel = a[(elements[a] == CARBON) & np.isin(elements[b], TERMINAL)]
        out[sel] = True
    return out


def eligible(elements: np.ndarray, i: np.ndarray, j: np.ndarray, order: np.ndarray, in_ring: np.ndarray, hyb: np.ndarray) -> np.ndarray:
    """[n_bonds] bool: the mask-independent half of the rotatable-bond rule (single, not in a ring, not amide-like, neither end sp, neither end a metal)"""
    zi, zj = elements[i], elements[j]
    terminal_i, terminal_j = np.isin(zi, TERMINAL), np.isin(zj, TERMINAL)
    carbonyl = _carbonyl_carbon(len(elements), elements, i, j, order)
    amide = (zi == CARBON) & terminal_j & carbonyl[i] | (
        zj == CARBON) & terminal_i & carbonyl[j]
    return (order == SINGLE) & ~np.asarray(in_ring, dtype=bool) & ~amide & ~metals(elements)[i] & ~metals(elements)[j] & \
        (hyb[i] != HYB_SP) & (hyb[j] != HYB_SP)


def degrees(n_atoms: int, i: np.ndarray, j: np.ndarray, present: np.ndarray) -> np.ndarray:
    """[n] int: the number of bonds of the atom whose other end is present"""
    degree = np.zeros(n_atoms, dtype=np.int64)
    both = present[i] & present[j]
    np.add.at(degree, i[both], 1)
    np.add.at(degree, j[both], 1)
    return degree


def rotatable(eligible_mask: np.ndarray, i: np.ndarray, j: np.ndarray, degree: np.ndarray) -> np.ndarray:
    """[n_bonds] bool: eligible and both atoms of heavy degree >= 2 in the component"""
    return np.asarray(eligible_mask, dtype=bool) & (degree[i] >= 2) & (degree[j] >= 2)


def rigid_sets(group: np.ndarray, cut_i: np.ndarray, cut_j: np.ndarray, n_groups: int) -> list:
    """The atoms of the rigid set of every group from the group of every atom and the cut bonds: the atoms of the group and the far atom of every cut bond of the
    group, sorted (the same rigid sets as rigid_groups, without the graph walk; for the stored groups of the CCD)"""
    extra_group = np.concatenate([group[cut_i], group[cut_j]]) if len(
        cut_i) else np.zeros(0, dtype=np.int64)
    extra_atom = np.concatenate([cut_j, cut_i]) if len(
        cut_i) else np.zeros(0, dtype=np.int64)
    g = np.concatenate([group, extra_group])
    a = np.concatenate([np.arange(len(group), dtype=np.int64), extra_atom])
    order = np.lexsort((a, g))
    g, a = g[order], a[order]
    keep = np.ones(len(g), dtype=bool)
    keep[1:] = (g[1:] != g[:-1]) | (a[1:] != a[:-1])
    g, a = g[keep], a[keep]
    counts = np.bincount(g, minlength=n_groups)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    return [a[offsets[k]:offsets[k + 1]] for k in range(n_groups)]


def rigid_groups(n_atoms: int, cut_i: np.ndarray, cut_j: np.ndarray, bonds_i: np.ndarray, bonds_j: np.ndarray,
                 present: np.ndarray = None) -> RigidGroups:
    """The groups and rigid sets of a component from its bonds (the bonds with both atoms present) and its cut bonds.
    group: [n_atoms] (an absent atom a group of its own, numbered in the order of its first atom)"""
    parent = np.arange(n_atoms)

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    # (small: an n x n lookup beats a set of frozensets)
    cut = np.zeros((n_atoms, n_atoms), dtype=bool) if n_atoms <= 64 else None
    if cut is not None:
        cut[cut_i, cut_j] = cut[cut_j, cut_i] = True
    else:
        cut = set(zip(cut_i.tolist(), cut_j.tolist()))
    for a, b in zip(bonds_i.tolist(), bonds_j.tolist()):
        if not (cut[a, b] if isinstance(cut, np.ndarray) else (a, b) in cut):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    roots, group = {}, np.empty(n_atoms, dtype=np.int64)
    present = np.ones(n_atoms, dtype=bool) if present is None else np.asarray(
        present, dtype=bool)
    for u in range(n_atoms):
        group[u] = roots.setdefault(
            find(u) if present[u] else ("absent", u), len(roots))
    return RigidGroups(group=group, rigid_sets=rigid_sets(group, cut_i, cut_j, len(roots)),
                       cut=[(int(a), int(b)) for a, b in zip(cut_i.tolist(), cut_j.tolist())])


def from_bonds(n_atoms: int, i: np.ndarray, j: np.ndarray, order: np.ndarray, in_ring: np.ndarray, hyb: np.ndarray, elements: np.ndarray,
               present: np.ndarray = None, eligible_mask: np.ndarray = None) -> RigidGroups:
    """The whole rule on one graph: the bonds [n_bonds] (i, j), their order (1 single, 2 double, 3 triple, 4 aromatic), in_ring, the hybridization of the atoms
    (rdkit Chem.HybridizationType), the atomic numbers, the present atoms [n_atoms] and, if the caller has them, the precomputed `eligible` flags"""
    present = np.ones(n_atoms, dtype=bool) if present is None else np.asarray(
        present, dtype=bool)
    eligible_mask = eligible(elements, i, j, order, in_ring,
                             hyb) if eligible_mask is None else np.asarray(eligible_mask, dtype=bool)
    degree = degrees(n_atoms, i, j, present)
    cut = rotatable(eligible_mask, i, j, degree) & present[i] & present[j]
    return rigid_groups(n_atoms, i[cut], j[cut], i[present[i] & present[j]], j[present[i] & present[j]], present)


def from_mol(mol, mask: np.ndarray = None) -> RigidGroups:
    """The rigid groups of an rdkit molecule (the heavy atoms of the component in CCD order) -> RigidGroups (`Pomelo.data.rigid_groups` without the metal bug)"""
    from rdkit import Chem

    n = mol.GetNumAtoms()
    elements = np.array([a.GetAtomicNum()
                        for a in mol.GetAtoms()], dtype=np.int64)
    hyb = np.array([int(a.GetHybridization())
                   for a in mol.GetAtoms()], dtype=np.int64)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    i = np.array([b[0] for b in bonds], dtype=np.int64)
    j = np.array([b[1] for b in bonds], dtype=np.int64)
    order = np.array([{Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}.get(b.GetBondType(), 0)
                      for b in mol.GetBonds()], dtype=np.int64)
    in_ring = np.array([b.IsInRing() for b in mol.GetBonds()], dtype=bool)
    return from_bonds(n, i, j, order, in_ring, hyb, elements, mask)
