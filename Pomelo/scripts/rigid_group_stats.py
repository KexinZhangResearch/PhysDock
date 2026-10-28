#!/usr/bin/env python
"""Statistics of the graph rigid groups (Pomelo.data.rigid_groups) of the components of a system list:

  1. the 20 standard amino acids: their groups by atom name (OXT left out: in a chain only the last residue has it) and the rigid sets (+ the far atoms of the
     cut bonds), their stereo elements and the rigid set that holds each
  2. the compression atoms -> groups (residues weighted by their occurrence; ligand components by occurrence and per unique CCD), the sizes of the groups and of
     the rigid sets (a rigid set below 3 atoms has no orientation)
  3. the stereo completeness: the share of the tetrahedral centres and stereo double bonds held by a rigid set (by construction: all)
  4. the rigidity on the structures: the reference conformer aligned (proper Kabsch) onto the coordinates of the component, once as a whole and once per group (on
     its rigid set; the error of the group's own atoms), the RMSD of the atoms (components without a reference conformer left out)

    python Pomelo/scripts/rigid_group_stats.py --systems logs/lists/scale_5000.txt --data data/v1/train_val
"""
import argparse
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import Pomelo.data.constants as rc  # noqa: E402
from Pomelo.data.ccd import CCDLibrary  # noqa: E402
from Pomelo.data.rigid_groups import rigid_groups  # noqa: E402
from Pomelo.utils.io import load_pkl  # noqa: E402

AA = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
LIB = None


def lib():
    global LIB
    if LIB is None:
        LIB = CCDLibrary()
    return LIB


def has_reference(pos: np.ndarray) -> bool:
    return len(pos) < 2 or float(np.abs(pos - pos.mean(0)).max()) > 1e-6


def kabsch_residual(p: np.ndarray, q: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """q aligned onto p (proper rotation) on the rows idx -> the residual |R q + t - p| of those rows"""
    pc, qc = p[idx].mean(0), q[idx].mean(0)
    if len(idx) < 3:
        return np.zeros(len(idx))                        # (one or two points: aligned exactly)
    u, _, vt = np.linalg.svd((q[idx] - qc).T @ (p[idx] - pc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return np.linalg.norm((q[idx] - qc) @ r.T + pc - p[idx], axis=-1)


def analyse(ccd: str, mask: np.ndarray, x: np.ndarray = None):
    mol = lib().ref_mol(ccd)
    ref = np.asarray(lib().entry(ccd)["ref_pos"], dtype=np.float64)
    if mol is None or mol.GetNumAtoms() != len(ref):
        return None
    rg = rigid_groups(mol, mask)
    present = np.flatnonzero(mask)
    groups = sorted(set(rg.group[present].tolist()))
    sizes = [int(((rg.group == g) & mask).sum()) for g in groups]
    set_sizes = [len(rg.rigid_sets[g]) for g in groups]
    kinds = [e[0] for e in rg.stereo]
    held = [h >= 0 for h in rg.stereo_set]
    tet, dbl = kinds.count("tetrahedral"), kinds.count("double")
    inc_t = sum(k == "tetrahedral" and not h for k, h in zip(kinds, held))
    inc_d = sum(k == "double" and not h for k, h in zip(kinds, held))
    err = None
    if x is not None and has_reference(ref) and len(present) >= 3:
        whole = kabsch_residual(x, ref, present)
        grp = []
        for g in groups:
            rs = rg.rigid_sets[g]
            res = kabsch_residual(x, ref, rs)
            own = np.isin(rs, np.flatnonzero((rg.group == g) & mask))
            grp.append(res[own])
        grp = np.concatenate(grp)
        err = (float(np.sqrt(np.mean(whole ** 2))), float(np.sqrt(np.mean(grp ** 2))))
    return dict(atoms=len(present), groups=len(groups), sizes=sizes, set_sizes=set_sizes, tet=tet, dbl=dbl, inc_t=inc_t, inc_d=inc_d, err=err, rg=rg)


def system(args):
    name, d = args
    try:
        data = load_pkl(os.path.join(d, f"{name}.pkl.gz"))
    except Exception:
        return []
    rows = []
    for chain_id, lab in data.items():
        for i, ccd in enumerate(lab["ccds"]):
            if rc.is_unk(ccd) or ccd not in lib():
                continue
            names = lib().entry(ccd)["ref_atom_name_chars"]
            mask = np.asarray(lab["all_atom_mask"][i]).astype(bool)
            if len(mask) != len(names) or mask.sum() < 1:
                continue
            if ccd in AA:
                mask = mask & np.array([n != "OXT" for n in names])
            kind = "residue" if ccd in AA else ("ligand" if chain_id.isdigit() else "nonstd_residue")
            try:
                r = analyse(ccd, mask, np.asarray(lab["all_atom_positions"][i], dtype=np.float64))
            except Exception as err:
                rows.append(("error", ccd, repr(err)[:80]))
                continue
            if r is not None:
                r.pop("rg")
                rows.append((kind, ccd, r))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", required=True)
    ap.add_argument("--data", default="data/v1/train_val")
    ap.add_argument("--max_systems", type=int, default=None)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()

    print("== 1. the standard amino acids (OXT left out): groups | stereo elements (complete: in one group)")
    aa = {}
    for ccd in AA:
        names = lib().entry(ccd)["ref_atom_name_chars"]
        mask = np.array([n != "OXT" for n in names])
        r = analyse(ccd, mask)
        rg = r["rg"]
        desc = []
        for g in sorted(set(rg.group[mask].tolist())):
            mem = [names[i] for i in np.flatnonzero((rg.group == g) & mask)]
            far = [names[i] for i in rg.rigid_sets[g] if names[i] not in mem]
            desc.append("{" + ",".join(mem) + (" +" + ",".join(far) if far else "") + "}")
        desc = " ".join(desc)
        st = [f"{names[atoms[0]]}{'' if h >= 0 else ' (split)'}" for (kind, atoms), h in zip(rg.stereo, rg.stereo_set)]
        aa[ccd] = r
        print(f"  {ccd} {r['atoms']:2d} atoms -> {r['groups']} groups  {desc}   stereo: {', '.join(st) or '-'}")
    print("  ({members +far atoms}: the rigid set of a group)")

    names = Path(a.systems).read_text().split()[:a.max_systems]
    with Pool(a.workers) as p:
        rows = [r for rs in p.imap_unordered(system, [(n, a.data) for n in names], chunksize=8) for r in rs]
    errors = [r for r in rows if r[0] == "error"]
    rows = [r for r in rows if r[0] != "error"]
    print(f"\n== 2. compression over {len(names)} systems ({len(rows)} components; {len(errors)} left out: RDKit errors)")
    by_kind = defaultdict(list)
    for kind, ccd, r in rows:
        by_kind[kind].append((ccd, r))
    for kind, label in (("residue", "standard residues"), ("ligand", "ligand components"), ("nonstd_residue", "non-standard residues (protein chains)")):
        rs = [r for _, r in by_kind[kind]]
        if not rs:
            continue
        atoms, groups = sum(r["atoms"] for r in rs), sum(r["groups"] for r in rs)
        sizes = np.array([s for r in rs for s in r["sizes"]])
        small = sizes[sizes <= 2].sum() / sizes.sum()
        shares = " / ".join(f"{np.mean(sizes == k) if k < 4 else np.mean(sizes >= 4):.0%}" for k in (1, 2, 3, 4))
        ss = np.array([s for r in rs for s in r["set_sizes"]])
        print(f"  {label}: {len(rs)}, {atoms} atoms -> {groups} groups, {atoms / groups:.2f} atoms per group (per component {atoms / len(rs):.1f} -> "
              f"{groups / len(rs):.2f}); groups of 1 / 2 / 3 / 4+ atoms: {shares}; atoms in groups of <= 2: {small:.1%}")
        print(f"      rigid sets: mean {ss.mean():.2f} atoms; below 3 atoms (no orientation): {np.mean(ss < 3):.1%} of the groups "
              f"(of which single atoms with no cut bond, i.e. components of 1 or 2 atoms: {np.mean((ss < 3) & (sizes == ss)):.1%})")
    freq = Counter(ccd for ccd, _ in by_kind["residue"])
    tot = sum(freq.values())
    print(f"  residues weighted by their frequencies: {sum(freq[c] / tot * aa[c]['atoms'] for c in AA):.2f} atoms -> "
          f"{sum(freq[c] / tot * aa[c]['groups'] for c in AA):.2f} groups")
    lig = [r for _, r in by_kind["ligand"]]
    uniq = {}
    for ccd, r in by_kind["ligand"]:
        uniq.setdefault(ccd, r)
    ua, ug = np.array([r["atoms"] for r in uniq.values()]), np.array([r["groups"] for r in uniq.values()])
    print(f"  ligand CCDs, unique {len(uniq)}: atoms median {np.median(ua):.0f}, groups median {np.median(ug):.0f}, atoms per group {ua.sum() / ug.sum():.2f}")
    la, lg = np.array([r["atoms"] for r in lig]), np.array([r["groups"] for r in lig])
    multi = la > 1
    for lo, hi in ((1, 1), (2, 3), (4, 6), (7, 10), (11, 10 ** 6)):
        sel = multi & (lg >= lo) & (lg <= hi)
        print(f"    multi-atom ligands with {lo}-{hi if hi < 10 ** 6 else 'inf'} groups: {sel.sum() / multi.sum():5.1%}, mean atoms {la[sel].mean() if sel.any() else 0:5.1f}")

    print("\n== 3. stereo completeness (an element in one group / all)")
    for kind, label in (("residue", "standard residues"), ("ligand", "ligand components"), ("nonstd_residue", "non-standard residues")):
        rs = [r for _, r in by_kind[kind]]
        t, it, d, idd = (sum(r[k] for r in rs) for k in ("tet", "inc_t", "dbl", "inc_d"))
        if rs:
            print(f"  {label}: tetrahedral centres {t - it}/{t} ({(t - it) / max(t, 1):.1%}), double bonds {d - idd}/{d} ({(d - idd) / max(d, 1):.1%})")
    split = Counter(ccd for ccd, r in by_kind["ligand"] if r["inc_t"] + r["inc_d"])
    print(f"  ligand occurrences with a split element: {sum(split.values())} of {len(lig)}; most frequent: {split.most_common(8)}")

    print("\n== 4. rigidity on the structures: RMSD (A) of the reference aligned as a whole | per group")
    for kind, label in (("residue", "standard residues"), ("ligand", "ligand components"), ("nonstd_residue", "non-standard residues")):
        e = np.array([r["err"] for _, r in by_kind[kind] if r["err"] is not None])
        if len(e):
            print(f"  {label:22s} RMS {np.sqrt((e ** 2).mean(0)).round(3)}, median {np.median(e, 0).round(3)}, 95th percentile {np.percentile(e, 95, 0).round(3)}")
    res = defaultdict(list)
    for ccd, r in by_kind["residue"]:
        if r["err"] is not None:
            res[ccd].append(r["err"])
    print("  per residue (whole | group): " + "  ".join(f"{c} {np.sqrt(np.mean(np.square(res[c]), 0)).round(2).tolist()}" for c in AA if res[c]))


if __name__ == "__main__":
    main()
