"""Rigid groups of a chemical component from its molecular graph alone (the heavy atoms and bonds of its CCD entry; no conformer), for the reference-conformer
features: the reference is exact up to a rigid motion inside a rigid set only, so its vectors are aligned per group.

1. rotatable bonds (cut): a single bond, not in a ring, not amide-like (C(=X)-N, C(=X)-O, C(=X)-S with X = O, S, N: amides, esters, carbamates, ureas, amidines,
   guanidinium), both atoms of heavy degree >= 2 in the component (a rotation about a bond to a terminal atom moves nothing), neither sp (an atom of a triple bond
   or a cumulene: the atoms beyond it lie on the axis). Ring, double, aromatic and metal / dative bonds are never cut.
2. groups: the connected components of the graph without the cut bonds, a partition of the atoms (every atom in one group: the pool / unpool of the group scale).
3. rigid sets: a group and the far atom of every cut bond of the group (a rotation about a cut bond leaves both of its atoms in place): the maximal rigid set of
   the group, what its reference is aligned on (a group of one atom between two rotatable bonds: itself and its two neighbours). Two rigid sets share the two
   atoms of a cut bond (adjacent groups) or the one atom both are cut-bonded to, never more.

Every stereo element lies in one rigid set (no completion needed): every neighbour of an atom of a group is in the group or across a cut bond from it, so the
rigid set holds a tetrahedral centre with all its neighbours, and a double bond (never cut) with the substituents of both ends. `stereo` lists the elements (RDKit
FindPotentialStereo; the pseudo-centres of resonance left out: a P, S, As or Se with two or more terminal O / S) and `stereo_set` the rigid set of each.

The graph is the component alone: inside a polymer a residue's N has heavy degree 1 here, so N - CA (phi) is not cut; CA - C (psi) and CA - CB (chi1) are: the
backbone groups are {N, CA} and {C, O}, their rigid sets {N, CA, C, CB} (AF2's backbone frame) and {CA, C, O}.
"""
from dataclasses import dataclass, field
from typing import List

import numpy as np
from rdkit import Chem

NO_ATOM = 4294967295             # RDKit StereoInfo: no controlling atom (an implicit H)


@dataclass
class RigidGroups:
    """group [n] the group of every atom (0 .. n_groups - 1; an absent atom a group of its own), rigid_sets: the atoms of the rigid set of every group, cut: the
    rotatable bonds (i, j), stereo: the stereo elements (kind, atoms that fix it), stereo_set: the group whose rigid set holds each (-1: none)"""
    group: np.ndarray
    rigid_sets: List[np.ndarray]
    cut: List[tuple]
    stereo: List[tuple] = field(default_factory=list)
    stereo_set: List[int] = field(default_factory=list)

    @property
    def n_groups(self) -> int:
        return len(self.rigid_sets)


def _amide_like(mol, a: int, b: int) -> bool:
    """the single bond a - b is C(=X)-[N, O, S] (either way round), X in O, S, N"""
    for c, o in ((a, b), (b, a)):
        ac, ao = mol.GetAtomWithIdx(c), mol.GetAtomWithIdx(o)
        if ac.GetSymbol() != "C" or ao.GetSymbol() not in ("N", "O", "S"):
            continue
        for bond in ac.GetBonds():
            other = bond.GetOtherAtomIdx(c)
            if other != o and bond.GetBondType() == Chem.BondType.DOUBLE and mol.GetAtomWithIdx(other).GetSymbol() in ("O", "S", "N"):
                return True
    return False


def _linear(atom) -> bool:
    return atom.GetHybridization() == Chem.HybridizationType.SP


def rotatable(mol: Chem.Mol, i: int, j: int, degree) -> bool:
    bond = mol.GetBondBetweenAtoms(i, j)
    return (bond.GetBondType() == Chem.BondType.SINGLE and not bond.IsInRing() and not _amide_like(mol, i, j) and degree[i] >= 2 and degree[j] >= 2
            and not _linear(mol.GetAtomWithIdx(i)) and not _linear(mol.GetAtomWithIdx(j)))


def _pseudo_centre(atom) -> bool:
    """a P, S, As, Se with two or more terminal O / S: its terminal O are equivalent by resonance (no real stereo centre)"""
    if atom.GetSymbol() not in ("P", "S", "As", "Se"):
        return False
    return sum(1 for nb in atom.GetNeighbors() if nb.GetSymbol() in ("O", "S") and nb.GetDegree() == 1) >= 2


def stereo_elements(mol: Chem.Mol, mask: np.ndarray):
    """[(kind, atoms)]: tetrahedral (the centre and its heavy neighbours) and double bonds (the two atoms and one heavy substituent per end: any one fixes the
    E / Z of its end, the first present is taken); only the atoms present"""
    out = []
    try:
        infos = Chem.FindPotentialStereo(mol)
    except Exception:                                    # (a molecule RDKit cannot perceive: no stereo elements)
        return out
    for s in infos:
        ctrl = [int(a) for a in s.controllingAtoms]
        if s.type == Chem.StereoType.Atom_Tetrahedral:
            c = int(s.centeredOn)
            need = [a for a in ctrl if a != NO_ATOM and mask[a]]
            if mask[c] and len(need) >= 2 and not _pseudo_centre(mol.GetAtomWithIdx(c)):
                out.append(("tetrahedral", (c, *need)))
        elif s.type == Chem.StereoType.Bond_Double:
            b = mol.GetBondWithIdx(int(s.centeredOn))
            ends = (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
            sides = [[a for a in ctrl[k:k + 2] if a != NO_ATOM and mask[a]] for k in (0, 2)]
            if all(mask[e] for e in ends) and all(sides):
                out.append(("double", (*ends, sides[0][0], sides[1][0])))
    return out


def rigid_groups(mol: Chem.Mol, mask: np.ndarray = None) -> RigidGroups:
    """mol: the heavy atoms of the component (the atom order of its CCD entry), mask [n]: the atoms present (absent atoms are left out of the graph: a missing
    side-chain end, OXT) -> RigidGroups"""
    n = mol.GetNumAtoms()
    mask = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds() if mask[b.GetBeginAtomIdx()] and mask[b.GetEndAtomIdx()]]
    degree = np.zeros(n, dtype=np.int64)
    for i, j in bonds:
        degree[i] += 1
        degree[j] += 1
    cut = [(i, j) for i, j in bonds if rotatable(mol, i, j, degree)]
    cut_set = {frozenset(c) for c in cut}
    parent = list(range(n))

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u
    for i, j in bonds:
        if frozenset((i, j)) not in cut_set:
            parent[find(i)] = find(j)
    roots = {}
    group = np.empty(n, dtype=np.int64)
    for u in range(n):                                    # (groups numbered in the order of their first atom; an absent atom: a group of its own)
        r = find(u) if mask[u] else ("absent", u)
        group[u] = roots.setdefault(r, len(roots))
    sets = [set(np.flatnonzero(group == g).tolist()) for g in range(len(roots))]
    for i, j in cut:
        sets[group[i]].add(j)
        sets[group[j]].add(i)
    rigid_sets = [np.array(sorted(s), dtype=np.int64) for s in sets]
    elements = stereo_elements(mol, mask)
    stereo_set = []
    for _, atoms in elements:
        holders = [g for g in sorted({group[a] for a in atoms}) if set(atoms) <= sets[g]]
        stereo_set.append(holders[0] if holders else -1)
    return RigidGroups(group=group, rigid_sets=rigid_sets, cut=cut, stereo=elements, stereo_set=stereo_set)
