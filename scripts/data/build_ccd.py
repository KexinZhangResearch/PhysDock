#!/usr/bin/env python
"""Build data/ccd_v2.pkl.gz: the CCD (data/raw/*/monomers/components.cif.gz) in the three scales of Pomelo.data_v2.ccd, and its validation report.

The file holds one entry per component of the CCD, in the flat tables the loader slices:

  comp    the conformer scale  id, type, release status, formal charge, weight, formula, the parent of a modified residue, the SMSES / InChIKey descriptor, the
                               offsets of its atoms and bonds, the number of its heavy atoms, bonds and rigid groups
  atom    the atom scale       every atom of the entry (H included): the name and alt name, the element, the charge, the CCD stereo configuration, the leaving /
                               backbone / terminal flags (what the mmCIF parser needs to place and link a component)
  ref     the reference        the heavy atoms in CCD order: the ideal coordinates (the model ones where the CCD has none), aromaticity, heavy degree,
                               hybridization, the number of hydrogens, the ring sizes, the CIP label from the 3D coordinates, the rigid group
  bond    the bonds             the heavy-atom bonds: order, aromatic, ring, conjugated, metal, rotatable (the rule of Pomelo.data_v2.rigid_groups, which never cuts a
                               coordination bond), the CCD E/Z configuration
  frag    the fragment scale    the rigid group of a group: the centre of its atoms minus the centre of its rigid set (a vector the loader only rotates), the
                               number of its atoms, of the rows of its rigid set, of its bonds to other groups
  rs      the rigid sets        the rows of the rigid set of every group (`frag.entry_off` slices it): the atom (a heavy-atom index of the component) and its
                               reference coordinates in the frame of the rigid set; `member` is set on the rows that are atoms of the group, clear on the far atom of
                               a cut bond

What is already computed: everything a sample of the CCD alone fixes. The reference features of the atoms (`ref`), the bond features and the rigid-group
partition (`bond`, `ref.group`), the rotatable bonds of the whole component (`bond.flags`), and the geometry of the rigid sets (`frag`, `rs`, which are the
coordinates a sample rotates and shifts). So a training run does not touch RDKit for its features. What is left to the loader is what the set of present atoms of
an entry changes (a missing atom removes bonds and may split a rigid group): the random-walk features, the rotatable bonds under a mask, the partition itself.

The chemistry the CCD gets wrong or states twice is checked here, per component, and the result is stored (comp.flags / comp.check) so that a training run can
filter on it: the CCD hydrogens and formal charges against the valences RDKit derives, the CCD atom stereo configuration and bond E/Z against the one perceived
from the 3D ideal coordinates, the aromatic flags against RDKit's, and all of it against the SMILES / InChIKey of the component (connectivity, then the full
InChIKey, which also fixes the stereo). Nothing is silently repaired: the stored reference is the CCD one, with the perceived CIP next to it.

usage: build_ccd.py [-i components.cif.gz] [-o data/ccd_v2.pkl.gz] [--limit N] [--no-inchi] [--compare data/ccd_id_meta_data.pkl.gz]
"""
import argparse
import collections
import gzip
import json
import multiprocessing
import os
import pickle
import sys
import time
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Pomelo.data_v2 import ccd as V2  # noqa: E402
from Pomelo.data_v2 import rigid_groups as RG  # noqa: E402

RDLogger.DisableLog("rdApp.*")
# (the parsed CCD, inherited by the workers of a fork)
_DOC = None
_INCHI = True
BOND_ORDER = {"SING": 1, "DOUB": 2, "TRIP": 3, "QUAD": 4, "AROM": 4, "DELO": 4}
BOND_TYPE = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
             3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}
# the descriptor to compare the CCD geometry with: the canonical stereo SMILES of the producers that write one (OpenEye first: it writes coordination bonds and
# the porphyrins in a form RDKit reads, CACTVS uses its own extensions, ACDLabs writes no stereo)
DESCRIPTORS = (("SMILES_CANONICAL", "OpenEye OEToolkits"), ("SMILES_CANONICAL", "CACTVS"), ("SMILES_CANONICAL", "ACDLabs"),
               ("SMILES", "OpenEye OEToolkits"), ("SMILES", "CACTVS"), ("SMILES", "ACDLabs"))


def num(value):
    """a CCD number, None for an empty / unknown / not-applicable value"""
    if value is None:
        return None
    value = value.strip()
    if value in ("", "?", "."):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def flag(table, key, index, default="N"):
    """a Y / N column that the CCD omits in the blocks where it is all N"""
    column = table.get(key)
    return default if column is None else column[index]


def atomic_number(symbol):
    """The Z of a CCD type_symbol, 0 for a placeholder: the CCD writes `X` (DUM), `UNK` (UNX) and the ambiguous-residue dummies `XD1/XE1` (ASX / GLX)

    Four entries of the whole CCD carry such an atom; 0 is kept (never 1, never a guess) and the element one-hot of the feature writes it as an all-zero row."""
    symbol = (symbol or "").strip()
    if symbol.upper() in ("D", "T"):
        return 1
    try:
        return gemmi.Element(symbol).atomic_number
    except Exception:  # noqa: BLE001
        return 0


def xyz(table, keys, n):
    """[n, 3] float64: a coordinate set, NaN where the CCD has no value"""
    out = np.full((n, 3), np.nan, dtype=np.float64)
    for k, key in enumerate(keys):
        column = table.get(key)
        if column is None:
            return out
        out[:, k] = [np.nan if num(x) is None else num(x) for x in column]
    return out


def descriptor(table):
    """(smiles, inchi_key) of _pdbx_chem_comp_descriptor: the SMILES in the order of DESCRIPTORS that RDKit reads to the InChIKey the entry itself states, the CCD
    InChIKey.

    The trap: the SMILES and the InChIKey of one entry can be two stereoisomers (01S: the CACTVS SMILES is the enantiomer of the coordinates and of the InChIKey), and
    a SMILES can be written without the stereo the coordinates fix (the ACDLabs one). The InChIKey is the one the geometry agrees with, so it picks the SMILES."""
    if not table:
        return None, ""
    rows = list(zip(table.get("type", []), table.get(
        "program", []), table.get("descriptor", [])))
    inchi_key = next((d for t, p, d in rows if t == "InChIKey" and d), "")
    candidates = [d for kind, program in DESCRIPTORS for t,
                  p, d in rows if t == kind and p == program and d]
    candidates += [d for t, p, d in rows if t and t.startswith("SMILES") and d]
    fallback = None
    for smiles in dict.fromkeys(candidates):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        if fallback is None:
            fallback = smiles
        if not inchi_key:
            return smiles, ""
        try:
            if Chem.MolToInchiKey(mol) == inchi_key:
                return smiles, inchi_key
        except Exception:  # noqa: BLE001
            continue
    return fallback, inchi_key


def multiset(values):
    return collections.Counter(v for v in values if v)


def perceived_stereo(mol):
    """(the CIP label of every atom, the E/Z of every bond) after AssignStereochemistryFrom3D + AssignStereochemistry, keyed as the CCD writes them"""
    cip = {}
    for atom in mol.GetAtoms():
        code = atom.GetPropsAsDict().get("_CIPCode") if atom.HasProp("_CIPCode") else None
        if code:
            cip[atom.GetIdx()] = code.upper()
    ez = {}
    for bond in mol.GetBonds():
        stereo = bond.GetStereo()
        if stereo in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS):
            ez[bond.GetIdx()] = "E"
        elif stereo in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS):
            ez[bond.GetIdx()] = "Z"
    return cip, ez


def build_mol(elements, charges, bonds, pos=None):
    """The RDKit molecule of a CCD entry: every atom explicit (no implicit H), the formal charges, the bond orders; a conformer if `pos` has no NaN."""
    rw = Chem.RWMol()
    for z, q in zip(elements.tolist(), charges.tolist()):
        atom = Chem.Atom(int(z) if 0 < int(z) <= 118 else 0)
        atom.SetFormalCharge(int(q))
        atom.SetNoImplicit(True)
        rw.AddAtom(atom)
    for i, j, order in bonds:
        rw.AddBond(int(i), int(j), BOND_TYPE.get(
            int(order), Chem.BondType.SINGLE))
    mol = rw.GetMol()
    if pos is not None and len(pos) and np.isfinite(pos).all():
        conformer = Chem.Conformer(len(elements))
        for i, xyz_ in enumerate(pos.tolist()):
            conformer.SetAtomPosition(i, xyz_)
        mol.AddConformer(conformer, assignId=True)
    return mol


def sanitize(mol):
    """(the sanitize result, whether a fallback was needed)"""
    err = Chem.SanitizeMol(mol, catchErrors=True)
    if err == Chem.SanitizeFlags.SANITIZE_NONE:
        return err, False
    try:
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^
                         Chem.SanitizeFlags.SANITIZE_KEKULIZE ^ Chem.SanitizeFlags.SANITIZE_SETAROMATICITY)
    except Exception:  # noqa: BLE001
        Chem.FastFindRings(mol)
    return err, True


def build(block, limit_inchi=True):
    """One CCD block -> (the arrays of the component, the metadata, the checks) or None

    Pure: the vocabulary of atom names and of component types is encoded by the caller next to the packed tables (the workers of the build do not share one)."""
    meta = block.get_mmcif_category("_chem_comp.")
    atoms = block.get_mmcif_category("_chem_comp_atom.")
    bonds = block.get_mmcif_category("_chem_comp_bond.")
    cid = meta["id"][0]
    names = atoms.get("atom_id")
    if not names:
        return None, f"{cid}: no atoms"
    n = len(names)
    symbols = [s.strip().upper() for s in atoms["type_symbol"]]
    elements = np.array([atomic_number(s) for s in symbols], dtype=np.int64)
    charges = np.array([int(num(x) or 0)
                       for x in atoms.get("charge", [0] * n)], dtype=np.int64)
    stereo = np.array([V2.CHIRALITY.get((x or "N").strip(), 2) for x in atoms.get(
        "pdbx_stereo_config", ["N"] * n)], dtype=np.int64)
    flags = np.zeros(n, dtype=np.int64)
    for shift, key in enumerate(("pdbx_leaving_atom_flag", "pdbx_backbone_atom_flag", "pdbx_n_terminal_atom_flag", "pdbx_c_terminal_atom_flag")):
        flags |= np.array(
            [flag(atoms, key, i) == "Y" for i in range(n)], dtype=np.int64) << shift
    aromatic = np.array([flag(atoms, "pdbx_aromatic_flag", i)
                        == "Y" for i in range(n)], dtype=np.int64)

    ideal = xyz(atoms, ("pdbx_model_Cartn_x_ideal",
                "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal"), n)
    model = xyz(atoms, ("model_Cartn_x", "model_Cartn_y", "model_Cartn_z"), n)
    pos = np.full((n, 3), np.nan)
    pos_flag = np.zeros(n, dtype=np.int64)
    ok = np.isfinite(ideal).all(axis=1)
    pos[ok], pos_flag[ok] = ideal[ok], V2.POS_OK
    fallback = ~ok & np.isfinite(model).all(axis=1)
    pos[fallback], pos_flag[fallback] = model[fallback], V2.POS_OK | V2.POS_MODEL
    has_ideal = bool(ok.all()) and n > 0
    # the reference conformer is the heavy atoms: a component of hydrogens only (D8U is one deuterium) has no reference, whatever its coordinates are
    heavy_ok = bool(np.isfinite(pos[elements != 1]).all()) and bool(
        (elements != 1).any())
    # (every atom, hydrogens included: the molecule conformer needs the whole entry)
    has_coor = bool(np.isfinite(pos).all()) and n > 0
    has_ref = heavy_ok

    # ---------------------------------------------------------------- bonds
    index = {name: i for i, name in enumerate(names)}
    bi, bj, border, barom, bster, bmissing = [], [], [], [], [], 0
    for a, b, order, arom, st in zip(bonds.get("atom_id_1", []), bonds.get("atom_id_2", []), bonds.get("value_order", []),
                                     bonds.get("pdbx_aromatic_flag", []), bonds.get("pdbx_stereo_config", [])):
        i, j = index.get(a), index.get(b)
        if i is None or j is None:
            bmissing += 1
            continue
        bi.append(i)
        bj.append(j)
        border.append(BOND_ORDER.get((order or "").strip().upper(), 0))
        barom.append(1 if (arom or "N").strip() == "Y" else 0)
        bster.append(V2.BOND_STEREO.get((st or "N").strip(), 0))
    bi, bj = np.array(bi, dtype=np.int64), np.array(bj, dtype=np.int64)
    border, barom, bster = np.array(border, dtype=np.int64), np.array(
        barom, dtype=np.int64), np.array(bster, dtype=np.int64)

    # ---------------------------------------------------------------- the molecule
    mol = build_mol(elements, charges, list(
        zip(bi.tolist(), bj.tolist(), border.tolist())), pos if has_coor else None)
    err, needed_fallback = sanitize(mol)
    ok_sanitize = err == Chem.SanitizeFlags.SANITIZE_NONE
    has_stereo = has_ref and ok_sanitize
    if has_stereo:
        try:
            Chem.AssignStereochemistryFrom3D(mol)
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        except Exception:  # noqa: BLE001
            has_stereo = False
    ring_sizes = collections.defaultdict(set)
    for ring in mol.GetRingInfo().AtomRings():
        for atom in ring:
            ring_sizes[atom].add(len(ring))
    cip, ez = perceived_stereo(mol) if has_stereo else ({}, {})

    # ---------------------------------------------------------------- the atom scale
    # every atom but the hydrogens: the placeholder of DUM / UNX / ASX / GLX (Z = 0) is an atom with a position and bonds, not a hydrogen to fold away
    heavy = elements != 1
    h_index = np.flatnonzero(heavy)
    local = -np.ones(n, dtype=np.int64)
    local[h_index] = np.arange(len(h_index))
    heavy_bond = heavy[bi] & heavy[bj]
    hbi, hbj = local[bi[heavy_bond]], local[bj[heavy_bond]]
    h_order = np.where(border[heavy_bond] == 0, 1,
                       border[heavy_bond]).astype(np.int64)
    h_elements = elements[h_index]
    h_hyb = np.array([int(mol.GetAtomWithIdx(int(i)).GetHybridization())
                     for i in h_index], dtype=np.int64)
    present = np.ones(len(h_index), dtype=bool)
    degree = RG.degrees(len(h_index), hbi, hbj, present)
    hydrogens = np.array([sum(1 for x in mol.GetAtomWithIdx(int(i)).GetNeighbors(
    ) if x.GetAtomicNum() == 1) for i in h_index], dtype=np.int64)
    ring_bits = np.zeros(len(h_index), dtype=np.int64)
    for k, atom in enumerate(h_index.tolist()):
        for size in ring_sizes.get(atom, ()):
            if 3 <= size <= 8:
                ring_bits[k] |= 1 << (size - 3)
    cip_code = np.zeros(len(h_index), dtype=np.int64)
    for k, atom in enumerate(h_index.tolist()):
        cip_code[k] = {"R": 1, "S": 2, "r": 3, "s": 4}.get(
            cip.get(atom), 0) if cip.get(atom) else 0

    # the aromatic flags are the perceived ones: the CCD tables store a flag per atom and per bond, but a flag of N means only that the annotation pipeline did not set it
    # (05A: an entire nucleotide base with every flag N while its SMILES descriptor and its ideal coordinates are aromatic). Among the entries of the smoke test the
    # disagreement is always in this direction (the CCD never calls aromatic a ring the perception leaves Kekulé), 10% of the components. The CCD flags are kept as a
    # bit next to the resolved ones, so a run can filter on the conflict and the original value is never lost.
    arom_atom = np.array([int(a.GetIsAromatic())
                         for a in mol.GetAtoms()], dtype=np.int64)
    arom_bond = np.array([int(mol.GetBondWithIdx(b).GetIsAromatic())
                         for b in range(len(barom))], dtype=np.int64)
    n_arom_atom = int((arom_atom != aromatic).sum())
    n_arom_bond = int((arom_bond != barom).sum())

    # ---------------------------------------------------------------- the fragment scale
    in_ring = np.array([mol.GetBondWithIdx(int(b)).IsInRing()
                       for b in np.flatnonzero(heavy_bond)], dtype=bool)
    conjugated = np.array([mol.GetBondWithIdx(int(b)).GetIsConjugated()
                          for b in np.flatnonzero(heavy_bond)], dtype=bool)
    eligible = RG.eligible(h_elements, hbi, hbj, h_order, in_ring, h_hyb)
    cut = RG.rotatable(eligible, hbi, hbj, degree)
    groups = RG.rigid_groups(
        len(h_index), hbi[cut], hbj[cut], hbi, hbj, present)
    bond_metal = RG.metals(h_elements)[hbi] | RG.metals(h_elements)[hbj]
    bond_flags = arom_bond[heavy_bond] | (barom[heavy_bond] << V2.B_AROMATIC_CCD_SHIFT) | (in_ring.astype(np.int64) << 1) | (conjugated.astype(np.int64) << 2) | \
        (bond_metal.astype(np.int64) << 3) | (cut.astype(np.int64) << 4) | (
            bster[heavy_bond] << V2.B_STEREO_SHIFT)

    # ---------------------------------------------------------------- the rigid sets as coordinates
    # the fragment scale is the part of the features a sample only rotates and shifts: the rigid set of every group (its atoms and the far atom of every cut bond of
    # it) and its coordinates in the frame of the rigid set, the offset of the centre of the group members from it, and the size (members, rigid set entries, bonds
    # to other groups). Stored, the loader of a whole component does not rebuild the partition nor the geometry.
    # the ARG trap: the CCD ideal coordinates put NH1 trans to CD, the PDB entries (and the training targets) cis; the reference conformer swaps the two, so the swap
    # happens here and the rest of the file (the rigid set coordinates included) is consistent with it
    swapped = False
    for a, b in V2.REF_SWAPS.get(cid, ()):
        i, j = index.get(a), index.get(b)
        if i is not None and j is not None and np.isfinite(pos[[i, j]]).all():
            pos[[i, j]] = pos[[j, i]]
            swapped = True
    ref_xyz = pos[h_index]
    rs_off = np.zeros(groups.n_groups + 1, dtype=np.int64)
    rs_off[1:] = np.cumsum([len(s) for s in groups.rigid_sets])
    rs_atom = np.concatenate([np.asarray(s, dtype=np.int64) for s in groups.rigid_sets]
                             ) if groups.n_groups else np.zeros(0, dtype=np.int64)
    frag_of_entry = np.repeat(
        np.arange(groups.n_groups, dtype=np.int64), np.diff(rs_off))
    rs_centre = np.zeros((groups.n_groups, 3), dtype=np.float64)
    for j, s in enumerate(groups.rigid_sets):
        rs_centre[j] = ref_xyz[s].mean(0)
    rs_coor = ref_xyz[rs_atom] - \
        rs_centre[frag_of_entry] if groups.n_groups else np.zeros(
            (0, 3), dtype=np.float64)
    frag_size = np.bincount(
        groups.group, minlength=groups.n_groups) if groups.n_groups else np.zeros(0, dtype=np.int64)
    member_sum = np.zeros((groups.n_groups, 3), dtype=np.float64)
    np.add.at(member_sum, groups.group, ref_xyz)
    frag_offset = member_sum / np.maximum(frag_size, 1)[:, None] - rs_centre
    frag_n_cut = np.zeros(groups.n_groups, dtype=np.int64)
    gi, gj = groups.group[hbi], groups.group[hbj]
    np.add.at(frag_n_cut, gi[gi != gj], 1)
    np.add.at(frag_n_cut, gj[gi != gj], 1)
    frag = {"offset": frag_offset, "size": frag_size, "n_entry": np.diff(
        rs_off), "n_cut": frag_n_cut, "entry_off": rs_off}
    rs = {"atom": rs_atom, "coor": rs_coor, "member": (
        groups.group[rs_atom] == frag_of_entry).astype(np.int64)}

    # ---------------------------------------------------------------- the checks
    smiles, inchi_key = descriptor(
        block.get_mmcif_category("_pdbx_chem_comp_descriptor."))
    check_flags = 0
    if not has_ref:
        check_flags |= V2.CH_REF_MISSING
    if needed_fallback:
        check_flags |= V2.CH_SANITIZE_FALLBACK
    if not smiles:
        check_flags |= V2.CH_NO_DESCRIPTOR
    ccd_cip = multiset([V2.CHIRALITY_NAMES[s]
                       for s in stereo[h_index].tolist() if s < 2])
    rd_cip = multiset(cip.values())
    ccd_ez = multiset(["EZ"[s - 1] for s in bster[heavy_bond].tolist() if s])
    rd_ez = multiset(ez.values())
    if n_arom_atom or n_arom_bond:
        check_flags |= V2.CH_AROMATIC_MISMATCH
    flags_c = 0
    if swapped:
        flags_c |= V2.REF_SWAPPED
    if has_ref:
        flags_c |= V2.HAS_REF
    if has_ideal:
        flags_c |= V2.HAS_IDEAL
    if smiles:
        flags_c |= V2.HAS_SMILES
    if ok_sanitize:
        flags_c |= V2.SANITIZE_OK
    graph_ok = key_ok = smiles_stereo = False
    key_ref = key_smi = ""
    smol = Chem.MolFromSmiles(smiles) if smiles else None
    if smol is not None:
        flags_c |= V2.SMILES_OK
        check_flags |= V2.CH_SMILES_PARSED
        Chem.AssignStereochemistry(smol, cleanIt=True, force=True)
        s_cip, s_ez = perceived_stereo(smol)
        # every stereo the coordinates fix must be in the SMILES (the other way round is a label the SMILES leaves out: the ACDLabs ones write none)
        smiles_stereo = not (rd_cip - multiset(s_cip.values())
                             ) and not (rd_ez - multiset(s_ez.values()))
        if smiles_stereo:
            check_flags |= V2.CH_SMILES_STEREO
        if limit_inchi:
            try:
                key_smi = Chem.MolToInchiKey(smol)
                key_ref = Chem.MolToInchiKey(mol)
            except Exception:  # noqa: BLE001
                key_smi, key_ref = "", ""
            graph_ok = bool(key_ref) and key_ref.split(
                "-")[0] == key_smi.split("-")[0]
            key_ok = bool(key_ref) and key_ref == key_smi
    # every stereo the CCD states must be the one the 3D coordinates show (the other way round is not an error: the CCD leaves out the chirality of a P or S centre and
    # the E/Z of the C=N of an amidine, RDKit perceives them anyway)
    stereo_ok = has_stereo and not (ccd_cip - rd_cip) and not (ccd_ez - rd_ez)
    if graph_ok:
        flags_c |= V2.GRAPH_OK
    if stereo_ok:
        flags_c |= V2.STEREO_OK
    if key_ok:
        flags_c |= V2.KEY_OK
    if inchi_key and not key_ref:
        key_ref = inchi_key

    # ---------------------------------------------------------------- the diagnosis
    # every disagreement is written down with atom / bond names: a mismatch is a lead to follow, not a count to report
    issues = {}
    stereo_conflict = []
    stereo_unconfirmed = []
    for atom in h_index.tolist():
        ccd_label = V2.CHIRALITY_NAMES[int(
            stereo[atom])] if stereo[atom] < 2 else None
        rd_label = cip.get(atom)
        if ccd_label and rd_label and ccd_label != rd_label:
            stereo_conflict.append(
                {"atom": names[atom], "element": symbols[atom], "ccd": ccd_label, "rd": rd_label})
        elif ccd_label and not rd_label:
            stereo_unconfirmed.append(
                {"atom": names[atom], "element": symbols[atom], "ccd": ccd_label})
    if stereo_conflict:
        issues["stereo_conflict"] = stereo_conflict
    if stereo_unconfirmed:
        issues["stereo_unconfirmed"] = stereo_unconfirmed
    ez_conflict = []
    for b in np.flatnonzero(heavy_bond).tolist():
        ccd_label = V2.BOND_STEREO_NAMES[int(bster[b])] if bster[b] else None
        rd_label = ez.get(b)
        if ccd_label and rd_label and ccd_label != rd_label:
            ez_conflict.append(
                {"bond": [names[bi[b]], names[bj[b]]], "ccd": ccd_label, "rd": rd_label})
    if ez_conflict:
        issues["ez_conflict"] = ez_conflict
    atom_diff = [{"atom": names[a], "element": symbols[a], "ccd": int(aromatic[a]), "rd": int(arom_atom[a])}
                 for a in h_index.tolist() if aromatic[a] != arom_atom[a]]
    bond_diff = [{"bond": [names[bi[b]], names[bj[b]]], "ccd": int(barom[b]), "rd": int(arom_bond[b])}
                 for b in np.flatnonzero(heavy_bond).tolist() if barom[b] != arom_bond[b]]
    if atom_diff:
        issues["aromatic_atoms"] = atom_diff[:20]
        issues["n_aromatic_atoms"] = len(atom_diff)
    if bond_diff:
        issues["aromatic_bonds"] = bond_diff[:20]
        issues["n_aromatic_bonds"] = len(bond_diff)
    if not has_ref:
        issues["no_reference"] = True
    if needed_fallback:
        issues["sanitize_fallback"] = int(err)
    if bmissing:
        issues["bonds_to_missing_atoms"] = bmissing
    if limit_inchi and inchi_key and smol is not None and (key_ref != inchi_key or not key_ok):
        issues["descriptor"] = {"ccd_inchi_key": inchi_key,
                                "coordinates": key_ref, "smiles": key_smi, "smiles_text": smiles}
    if not smiles:
        issues["no_descriptor"] = True

    component = {
        "type": meta["type"][0].upper(),
        "status": {"REL": 0, "OBS": 1, "DEL": 2}.get(meta["pdbx_release_status"][0], 1),
        "flags": flags_c,
        "charge": int(num(meta.get("pdbx_formal_charge", [None])[0]) or charges.sum()),
        "mw": num(meta.get("formula_weight", [None])[0]) or 0.0,
        "n_atom_all": n,
        "n_atom": len(h_index),
        "n_group": groups.n_groups,
        "n_bond": len(hbi),
        "parent_id": (meta.get("mon_nstd_parent_comp_id") or [None])[0],
        "replaced_by_id": (meta.get("pdbx_replaced_by") or [None])[0],
        "one_letter": ord(meta["one_letter_code"][0]) if (meta.get("one_letter_code") or [None])[0] not in (None, "?", ".") and
        len(meta["one_letter_code"][0]) == 1 else 0,
        "name": meta.get("name", [""])[0] or "",
        "formula": meta.get("formula", [""])[0] or "",
        "smiles": smiles or "",
        "inchi_key": inchi_key or key_ref,
        "check_flags": check_flags,
        "n_stereo": sum(ccd_cip.values()),
        "n_stereo_rd": sum(rd_cip.values()),
        "n_ez": sum(ccd_ez.values()),
        "n_ez_rd": sum(rd_ez.values()),
        "missing_bonds": bmissing,
        "n_arom_atom": n_arom_atom,
        "n_arom_bond": n_arom_bond,
        "issues": issues,
    }
    atom = {
        "name": list(names),
        "alt": list(atoms.get("alt_atom_id", names)),
        "element": elements,
        "charge": charges,
        "ster": stereo,
        "flags": flags,
    }
    ref = {"pos": pos[h_index], "flag": pos_flag[h_index] | (aromatic[h_index] << V2.AROMATIC_CCD_SHIFT), "element": elements[h_index],
           "arom": arom_atom[h_index], "degree": degree, "hyb": h_hyb, "nh": hydrogens, "ring": ring_bits, "cip": cip_code, "group": groups.group}
    bond = {"i": hbi, "j": hbj, "order": h_order, "flags": bond_flags}
    return (component, atom, ref, bond, frag, rs), None


def _build_one(k: int):
    """The worker of the build: one block of the parsed document (a fork inherits it, so the block itself is never pickled) -> (index, id, result, why)"""
    block = _DOC[k]
    meta = block.get_mmcif_category("_chem_comp.")
    cid = meta["id"][0] if meta.get("id") else "?"
    try:
        result, why = build(block, limit_inchi=_INCHI)
    except Exception as exc:  # noqa: BLE001
        return k, cid, None, f"{cid}: {type(exc).__name__}: {exc}"
    return k, cid, result, why


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", default=str(ROOT /
                        "data/raw/ccd_20261025/monomers/components.cif.gz"))
    parser.add_argument(
        "-o", "--output", default=str(ROOT / "data/ccd_v2.pkl.gz"))
    parser.add_argument(
        "-r", "--report", default=str(ROOT / "data/ccd_v2_report.json"))
    parser.add_argument("--issues", default=str(ROOT / "data/ccd_v2_issues.json"),
                        help="the per-component diagnosis (atom / bond names of every disagreement)")
    parser.add_argument("--limit", type=int, default=0,
                        help="only the first N components (a smoke test)")
    parser.add_argument("--no-inchi", action="store_true",
                        help="skip the InChIKey comparison (it is the slow part)")
    parser.add_argument("--compare", default=None,
                        help="an old ccd_id_meta_data.pkl.gz to diff the features against")
    parser.add_argument("-j", "--workers", type=int, default=min(48, os.cpu_count()
                        or 1), help="the processes of the build (1: in this one)")
    parser.add_argument("--chunk", type=int, default=8,
                        help="the components a worker takes at a time")
    parser.add_argument("--maxtasks", type=int, default=4000,
                        help="the components before a worker is replaced (RDKit leaks a little)")
    args = parser.parse_args(argv)

    start = time.time()
    doc = gemmi.cif.read(args.input)
    work = []
    for k, block in enumerate(doc):
        meta = block.get_mmcif_category("_chem_comp.")
        if not meta or not meta.get("id"):
            continue
        work.append(k)
        if args.limit and len(work) >= args.limit:
            break
    print(
        f"[build] {len(work)} components of {len(doc)} blocks, {args.workers} worker(s)", flush=True)

    global _DOC, _INCHI
    _DOC, _INCHI = doc, not args.no_inchi
    parts = collections.defaultdict(list)
    ids, entries, skipped, issues = [], [], [], {}

    def keep(k, cid, result, why) -> None:
        if result is None:
            skipped.append(why or cid)
            return
        component, atom, ref, bond, frag, rs = result
        ids.append(cid)
        entries.append(component)
        issues[cid] = component.pop("issues", {})
        parts["atom"].append(atom)
        parts["ref"].append(ref)
        parts["bond"].append(bond)
        parts["frag"].append(frag)
        parts["rs"].append(rs)

    if args.workers > 1:
        context = multiprocessing.get_context("fork")
        with context.Pool(args.workers, maxtasksperchild=args.maxtasks) as pool:
            for n, (k, cid, result, why) in enumerate(pool.imap(_build_one, work, chunksize=args.chunk), 1):
                keep(k, cid, result, why)
                if n % 2000 == 0:
                    print(
                        f"[build] {n}/{len(work)} components, {time.time() - start:.0f}s", flush=True)
    else:
        for n, k in enumerate(work, 1):
            keep(*_build_one(k))
            if n % 2000 == 0:
                print(
                    f"[build] {n}/{len(work)} components, {time.time() - start:.0f}s", flush=True)

    # ---------------------------------------------------------------- the vocabulary
    # (encoded here, not in a worker: every process would number the names differently)
    vocab, vtype = {}, {}
    for p in parts["atom"]:
        p["name"] = [vocab.setdefault(x, len(vocab)) for x in p["name"]]
        p["alt"] = [vocab.setdefault(x, len(vocab)) for x in p["alt"]]
    for e in entries:
        e["type"] = vtype.setdefault(e["type"], len(vtype))

    # ---------------------------------------------------------------- pack
    offsets = {k: np.zeros(len(ids) + 1, dtype=np.int32)
               for k in ("atom", "ref", "bond", "frag")}
    for k, key in (("atom", "n_atom_all"), ("ref", "n_atom"), ("bond", "n_bond"), ("frag", "n_group")):
        offsets[k][1:] = np.cumsum([e[key] for e in entries])
    index = {cid: k for k, cid in enumerate(ids)}

    def cat(table, key, dtype, width=1):
        arrays = [np.asarray(p[key], dtype=dtype).reshape(-1, width) if width >
                  1 else np.asarray(p[key], dtype=dtype) for p in parts[table]]
        if not arrays:
            return np.zeros((0, width) if width > 1 else 0, dtype=dtype)
        return np.concatenate(arrays, axis=0)

    atom = {"name": cat("atom", "name", np.uint16), "alt": cat("atom", "alt", np.uint16), "element": cat("atom", "element", np.uint8),
            "charge": cat("atom", "charge", np.int8), "ster": cat("atom", "ster", np.uint8), "flags": cat("atom", "flags", np.uint8)}
    ref = {"pos": cat("ref", "pos", np.float32, 3), "flag": cat("ref", "flag", np.uint8), "element": cat("ref", "element", np.uint8),
           "arom": cat("ref", "arom", np.uint8), "degree": cat("ref", "degree", np.uint8), "hyb": cat("ref", "hyb", np.uint8),
           "nh": cat("ref", "nh", np.uint8), "ring": cat("ref", "ring", np.uint8), "cip": cat("ref", "cip", np.uint8), "group": cat("ref", "group", np.uint16)}
    bond = {"i": cat("bond", "i", np.uint16), "j": cat("bond", "j", np.uint16), "order": cat("bond", "order", np.uint8),
            "flags": cat("bond", "flags", np.uint8)}
    frag = {"offset": cat("frag", "offset", np.float32, 3), "size": cat("frag", "size", np.uint8), "n_entry": cat("frag", "n_entry", np.uint8),
            "n_cut": cat("frag", "n_cut", np.uint8)}
    rs = {"atom": cat("rs", "atom", np.uint16), "coor": cat(
        "rs", "coor", np.float32, 3), "member": cat("rs", "member", np.uint8)}
    rs_off = np.zeros(len(ids) + 1, dtype=np.int64)
    rs_off[1:] = np.cumsum([len(p["atom"]) for p in parts["rs"]]) if ids else 0
    frag["entry_off"] = np.concatenate([np.asarray(p["entry_off"], dtype=np.int64)[:len(p["size"])] + rs_off[k] for k, p in enumerate(parts["frag"])]).astype(np.int32) \
        if ids else np.zeros(0, dtype=np.int32)
    comp = {
        "type": np.array([e["type"] for e in entries], dtype=np.uint8),
        "status": np.array([e["status"] for e in entries], dtype=np.uint8),
        "flags": np.array([e["flags"] for e in entries], dtype=np.uint16),
        "charge": np.array([e["charge"] for e in entries], dtype=np.int16),
        "mw": np.array([e["mw"] for e in entries], dtype=np.float32),
        "n_atom_all": np.array([e["n_atom_all"] for e in entries], dtype=np.uint16),
        "n_atom": np.array([e["n_atom"] for e in entries], dtype=np.uint16),
        "n_group": np.array([e["n_group"] for e in entries], dtype=np.uint16),
        "n_bond": np.array([e["n_bond"] for e in entries], dtype=np.uint16),
        "atom_off": offsets["atom"], "ref_off": offsets["ref"], "bond_off": offsets["bond"], "frag_off": offsets["frag"],
        "parent": np.array([index.get(e["parent_id"], -1) if e["parent_id"] not in (None, "?", ".") else -1 for e in entries], dtype=np.int32),
        "replaced_by": np.array([index.get(e["replaced_by_id"], -1) if e["replaced_by_id"] not in (None, "?", ".") else -1 for e in entries], dtype=np.int32),
        "one_letter": np.array([e["one_letter"] for e in entries], dtype=np.uint8),
        "name": [e["name"] for e in entries], "formula": [e["formula"] for e in entries],
        "smiles": [e["smiles"] for e in entries], "inchi_key": [e["inchi_key"] for e in entries],
        "check": {
            "flags": np.array([e["check_flags"] for e in entries], dtype=np.uint8),
            "n_stereo": np.array([min(e["n_stereo"], 255) for e in entries], dtype=np.uint8),
            "n_stereo_rd": np.array([min(e["n_stereo_rd"], 255) for e in entries], dtype=np.uint8),
            "n_ez": np.array([min(e["n_ez"], 255) for e in entries], dtype=np.uint8),
            "n_ez_rd": np.array([min(e["n_ez_rd"], 255) for e in entries], dtype=np.uint8),
            "n_arom_atom": np.array([min(e["n_arom_atom"], 255) for e in entries], dtype=np.uint8),
            "n_arom_bond": np.array([min(e["n_arom_bond"], 255) for e in entries], dtype=np.uint8),
        },
    }
    data = {"format": "ccd_v2", "version": 3, "built": time.strftime("%Y-%m-%d %H:%M:%S"), "source": str(args.input),
            "counts": {"components": len(ids), "atoms": len(atom["name"]), "heavy": len(ref["pos"]), "bonds": len(bond["i"]),
                       "fragments": int(comp["n_group"].sum()), "entries": len(rs["atom"]), "atom_names": len(vocab), "types": len(vtype)},
            "vocab": {"atom_name": list(vocab), "type": list(vtype)}, "ids": ids, "index": index,
            "comp": comp, "atom": atom, "ref": ref, "bond": bond, "frag": frag, "rs": rs}

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".gz":
        with gzip.open(out, "wb", compresslevel=6) as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        with open(out, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    # ---------------------------------------------------------------- report
    def ids_where(mask):
        return [ids[i] for i in np.flatnonzero(mask).tolist()]

    flags_c, check = comp["flags"], comp["check"]
    def has(bits, bit): return (np.asarray(bits) & bit) > 0
    stereo_mismatch = has(flags_c, V2.HAS_REF) & ~has(flags_c, V2.STEREO_OK)
    # the diagnosis by kind, and for the chirality the element that carries the conflict: a P or S centre the CCD leaves out is the usual one, a C or N is a lead
    detail = {cid: v for cid, v in issues.items() if v}
    by_kind, by_element = collections.Counter(), collections.Counter()
    for issue in detail.values():
        by_kind.update(k for k in issue if k not in (
            "n_aromatic_atoms", "n_aromatic_bonds"))
        by_element.update(row["element"]
                          for row in issue.get("stereo_conflict", []))
    with open(args.issues, "w") as f:
        json.dump(detail, f, indent=1, sort_keys=True)
    report = {
        "source": str(args.input), "built": data["built"], "counts": data["counts"], "skipped": skipped,
        "seconds": round(time.time() - start, 1),
        "checks": {
            "has_ref": int(has(flags_c, V2.HAS_REF).sum()), "has_ideal": int(has(flags_c, V2.HAS_IDEAL).sum()),
            "sanitize_ok": int(has(flags_c, V2.SANITIZE_OK).sum()), "smiles_ok": int(has(flags_c, V2.SMILES_OK).sum()),
            "graph_ok": int(has(flags_c, V2.GRAPH_OK).sum()), "stereo_ok": int(has(flags_c, V2.STEREO_OK).sum()),
            "key_ok": int(has(flags_c, V2.KEY_OK).sum()), "smiles_stereo_ok": int(has(check["flags"], V2.CH_SMILES_STEREO).sum()),
            "reference_missing": int(has(check["flags"], V2.CH_REF_MISSING).sum()),
            "sanitize_fallback": int(has(check["flags"], V2.CH_SANITIZE_FALLBACK).sum()),
            "aromatic_mismatch": int(has(check["flags"], V2.CH_AROMATIC_MISMATCH).sum()),
            "aromatic_atom_mismatch": int((check["n_arom_atom"] > 0).sum()), "aromatic_bond_mismatch": int((check["n_arom_bond"] > 0).sum()),
            "no_descriptor": int(has(check["flags"], V2.CH_NO_DESCRIPTOR).sum()),
        },
        "ids": {
            "no_reference": ids_where(has(check["flags"], V2.CH_REF_MISSING)),
            "sanitize_fallback": ids_where(has(check["flags"], V2.CH_SANITIZE_FALLBACK)),
            "aromatic_atom_mismatch": ids_where(check["n_arom_atom"] > 0),
            "aromatic_bond_mismatch": ids_where(check["n_arom_bond"] > 0),
            "stereo_mismatch": ids_where(stereo_mismatch),
            "graph_mismatch": ids_where(has(flags_c, V2.SMILES_OK) & ~has(flags_c, V2.GRAPH_OK)),
            "protonation_mismatch": ids_where(has(flags_c, V2.GRAPH_OK) & ~has(flags_c, V2.KEY_OK)),
        },
        "issues": {"components": len(detail), "file": str(args.issues), "by_kind": dict(by_kind.most_common()),
                   "stereo_conflict_elements": dict(by_element.most_common())},
    }
    with open(args.report, "w") as f:
        json.dump(report, f, indent=1)

    print(f"[build] {len(ids)} components, {data['counts']}, {report['seconds']}s -> {out} ({out.stat().st_size / 2 ** 20:.1f} MiB)")
    for k, v in report["checks"].items():
        print(f"[check] {k:20s} {v}")
    for k, v in report["ids"].items():
        print(f"[check] {k:20s} {len(v)}")
    for k, v in report["issues"]["by_kind"].items():
        print(f"[issue] {k:24s} {v}")
    print(
        f"[issue] stereo_conflict by element {report['issues']['stereo_conflict_elements']}")

    if args.compare:
        compare_legacy(data, args.compare)
    return data


def compare_legacy(data, path, limit: int = 4000):
    """Per-field agreement of the rebuilt features with an old ccd_id_meta_data.pkl.gz, on the components whose heavy atoms are the same set.

    The hydrogens need care: the old file stored `ref_implicit_valence`, the implicit H count of an atom, the explicit ones its molecule carries dropped; this file
    stores the H count of every atom (the explicit ones the CCD lists the bonds of included), so the old value is read back as implicit + explicit."""
    from Pomelo.utils.io import load_pkl

    old = load_pkl(path)
    r = data["ref"]
    fields = (("ref_element", r["element"].astype(np.int64) - 1), ("ref_degree", r["degree"].astype(np.int64)),
              ("ref_hybridization", r["hyb"].astype(np.int64) - 1), ("ref_is_aromatic", r["arom"].astype(np.int64)))
    agree, total, compared, size_mismatch = collections.Counter(), collections.Counter(), 0, 0
    for k, cid in enumerate(data["ids"]):
        if cid not in old:
            continue
        reference = old[cid]
        s = slice(int(data["comp"]["ref_off"][k]),
                  int(data["comp"]["ref_off"][k + 1]))
        if len(reference["ref_pos"]) != s.stop - s.start:
            size_mismatch += 1
            continue
        compared += 1
        a0, a1 = int(data["comp"]["atom_off"][k]), int(
            data["comp"]["atom_off"][k + 1])
        ours = {key: np.asarray(value[s]).reshape(-1) for key, value in fields}
        # the old file stored the CCD stereo flag, which this file keeps on the atom scale (the hydrogens have none: ref is the heavy atoms)
        ours["ref_chirality"] = np.asarray(data["atom"]["ster"][a0:a1])[
            np.asarray(data["atom"]["element"][a0:a1]) > 1]
        for key, a in ours.items():
            b = np.asarray(reference[key]).reshape(-1)
            agree[key] += int((a == b).sum())
            total[key] += a.size
        mol = reference.get("ref_mol")
        if mol is not None and mol.GetNumAtoms() == s.stop - s.start:
            exp_h = np.array([a.GetNumExplicitHs()
                             for a in mol.GetAtoms()], dtype=np.int64)
            ours = np.asarray(r["nh"][s], dtype=np.int64)
            agree["ref_hydrogens"] += int((ours == np.asarray(
                reference["ref_implicit_valence"]).reshape(-1) + exp_h).sum())
            total["ref_hydrogens"] += ours.size
        for size in range(3, 7):
            key = f"ref_in_ring_of_{size}"
            a, b = (r["ring"][s] >> (size - 3)
                    ) & 1, np.asarray(reference[key]).reshape(-1)
            agree[key] += int((a == b).sum())
            total[key] += a.size
        if compared >= limit:
            break
    print(
        f"[compare] {compared} components with the same heavy atoms ({size_mismatch} with a different atom count)")
    for key in [key for key, _ in fields] + ["ref_chirality", "ref_hydrogens"] + [f"ref_in_ring_of_{size}" for size in range(3, 7)]:
        print(
            f"[compare] {key:22s} {agree[key] / max(1, total[key]):.4f} ({agree[key]}/{total[key]})")
    return {key: agree[key] / max(1, total[key]) for key in agree}


if __name__ == "__main__":
    main()
