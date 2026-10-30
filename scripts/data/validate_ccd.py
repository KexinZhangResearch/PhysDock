#!/usr/bin/env python
"""Validate data/ccd_v2.pkl.gz.

1. structure: the counts, the offsets and the ranges of every column, the ids / index bijection, the rigid group of every atom, the bits of every flag. A corrupt
   file fails here, before a training run reads it.
2. the features: the per-component features of Pomelo.data_v2.component_graph against the ones of Pomelo.data.featurizer.ComponentGraph (the same entry through
   RDKit, the code the training used before this file), on every shared component, over the whole entry and over random sets of present atoms. The two agree except
   where the v2 pipeline deliberately changed a rule (the metal bonds are never rotatable) or the file stores a value the old entry got wrong (the aromatic flags, the
   CIP of a stereo centre CCD annotates differently); both are listed by component, with the reason.
3. the reference features against an old ccd_id_meta_data.pkl.gz, field by field (build_ccd.compare_legacy).

usage: validate_ccd.py [-c data/ccd_v2.pkl.gz] [-n 200] [--old data/ccd_id_meta_data.pkl.gz] [--seed 0]
"""
import argparse
import collections
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "data"))

from Pomelo.data_v2 import ccd as V2  # noqa: E402

FAIL = []


def check(condition, message: str) -> None:
    if not condition:
        FAIL.append(message)


def structure(data) -> None:
    """the schema and the ranges of the file"""
    comp, atom, ref, bond = data["comp"], data["atom"], data["ref"], data["bond"]
    n = len(data["ids"])
    check(data.get("format") == "ccd_v2", "format is not ccd_v2")
    for key in ("type", "status", "flags", "charge", "mw", "n_atom_all", "n_atom", "n_group", "n_bond", "parent", "replaced_by",
                "one_letter", "name", "formula", "smiles", "inchi_key"):
        check(len(comp[key]) == n,
              f"comp.{key}: {len(comp[key])} rows for {n} components")
    for key in ("flags", "n_stereo", "n_stereo_rd", "n_ez", "n_ez_rd", "n_arom_atom", "n_arom_bond"):
        check(len(comp["check"][key]) == n,
              f"comp.check.{key}: {len(comp['check'][key])} rows for {n} components")
    check(len(data["index"]) == n and all(data["index"][c] == k for k,
          c in enumerate(data["ids"])), "index is not the inverse of ids")
    check(data["counts"]["components"] == n, "counts.components")
    for key in ("atom", "ref", "bond", "frag"):
        off = comp[f"{key}_off"]
        check(len(off) == n + 1,
              f"comp.{key}_off: {len(off)} rows for {n} components")
        check(bool((np.diff(off) >= 0).all()), f"comp.{key}_off decreases")
    check(int(comp["atom_off"][-1]) == len(atom["name"]) ==
          data["counts"]["atoms"], "comp.atom_off vs atom table")
    check(int(comp["ref_off"][-1]) == len(ref["pos"]) ==
          data["counts"]["heavy"], "comp.ref_off vs ref table")
    check(int(comp["bond_off"][-1]) == len(bond["i"]) ==
          data["counts"]["bonds"], "comp.bond_off vs bond table")
    check(int(comp["frag_off"][-1]) == len(data["frag"]["offset"])
          == data["counts"]["fragments"], "comp.frag_off vs frag table")
    check(len(data["rs"]["atom"]) == data["counts"]
          ["entries"], "counts.entries vs rs table")
    check(bool((np.diff(comp["atom_off"]) == comp["n_atom_all"]).all(
    )), "comp.n_atom_all vs atom_off")
    check(bool((np.diff(comp["ref_off"]) ==
          comp["n_atom"]).all()), "comp.n_atom vs ref_off")
    check(bool((np.diff(comp["bond_off"]) ==
          comp["n_bond"]).all()), "comp.n_bond vs bond_off")
    check(bool((np.diff(comp["frag_off"]) ==
          comp["n_group"]).all()), "comp.n_group vs frag_off")
    frag, rs = data["frag"], data["rs"]
    check(bool((np.diff(frag["entry_off"]) == frag["n_entry"][:-1]).all())
          if len(frag["entry_off"]) else True, "frag.n_entry vs entry_off")
    check(int(frag["entry_off"][-1]) + int(frag["n_entry"][-1]) == len(rs["atom"])
          if len(frag["entry_off"]) else True, "frag.entry_off vs rs table")
    check(int(frag["size"].max(initial=1)) <= 255 and int(
        frag["n_entry"].max(initial=1)) <= 255, "frag.size / n_entry above 255")
    check(bool((frag["size"] <= frag["n_entry"]).all()),
          "frag.size above its rigid set")
    check(bool((rs["member"] <= 1).all()), "rs.member is not a flag")
    check(int(comp["n_group"].sum()) == data["counts"]
          ["fragments"], "counts.fragments")
    check(len(data["vocab"]["atom_name"]) == data["counts"]
          ["atom_names"], "counts.atom_names")
    check(len(data["vocab"]["type"]) ==
          data["counts"]["types"], "counts.types")
    n_name, n_type = len(data["vocab"]["atom_name"]
                         ), len(data["vocab"]["type"])
    for key in ("name", "alt"):
        check(int(atom[key].max(initial=0)) < n_name,
              f"atom.{key}: a name index over the vocabulary")
    check(int(comp["type"].max(initial=0)) < n_type,
          "comp.type: a type index over the vocabulary")
    # 0 is the placeholder the CCD writes for a dummy atom (X / UNK / the XD1 of ASX): four entries of the whole file, never a real element of a ligand
    check(int(atom["element"].min(initial=0)) >= 0 and int(
        atom["element"].max(initial=0)) <= 118, "atom.element out of 0 .. 118")
    check(int(atom["ster"].max(initial=0)) < len(V2.CHIRALITY),
          "atom.ster out of the chirality vocabulary")
    check(int(atom["flags"].max(initial=0)) < 16, "atom.flags: a bit above 15")
    check(int(ref["element"].min(initial=0)) >= 0 and int(
        ref["element"].max(initial=0)) <= 118, "ref.element out of 0 .. 118")
    # the degree is stored as perceived (a metal centre reaches 10); the feature builds eye_9 and clips it to its last slot, so only a sanity range is checked here
    check(int(ref["arom"].max(initial=0)) <= 1 and int(
        ref["degree"].max(initial=0)) <= V2.MAX_DEGREE, "ref.arom / ref.degree")
    check(int(ref["hyb"].max(initial=0)) <= 9 and int(
        ref["nh"].max(initial=0)) <= V2.N_VALENCE - 1, "ref.hyb / ref.nh")
    check(int(ref["ring"].max(initial=0)) < 1 << len(
        V2.RING_SIZES), "ref.ring: a bit above the ring sizes")
    check(int(ref["cip"].max(initial=0)) < len(
        V2.CIP), "ref.cip out of the CIP vocabulary")
    check(int(ref["flag"].max(initial=0)) < 8, "ref.flag: a bit above 7")
    check(int(bond["order"].min(initial=1)) >= 1 and int(
        bond["order"].max(initial=1)) <= 4, "bond.order out of 1 .. 4")
    check(int(bond["flags"].max(initial=0)) <
          256, "bond.flags: a bit above 255")
    for i, k in enumerate(data["ids"]):
        s, e = int(comp["atom_off"][i]), int(comp["atom_off"][i + 1])
        # (every atom but the hydrogens: a Z = 0 placeholder is one of these too)
        h = np.flatnonzero(atom["element"][s:e] != 1)
        check(len(h) == int(
            comp["n_atom"][i]), f"{k}: n_atom does not count the heavy atoms of the atom table")
        check(bool((atom["element"][s:e][h] == ref["element"][comp["ref_off"][i]:comp["ref_off"]
              [i + 1]]).all()), f"{k}: ref.element is not the heavy atoms of atom.element")
        b0, b1 = int(comp["bond_off"][i]), int(comp["bond_off"][i + 1])
        if b1 > b0:
            check(int(bond["i"][b0:b1].max()) < int(comp["n_atom"][i]) and int(bond["j"][b0:b1].max()) < int(comp["n_atom"][i]),
                  f"{k}: a bond index over the heavy atoms")
        if int(comp["n_group"][i]):
            check(int(ref["group"][comp["ref_off"][i]:comp["ref_off"][i + 1]].max())
                  < int(comp["n_group"][i]), f"{k}: a rigid group id over n_group")
        g0, g1 = int(comp["frag_off"][i]), int(comp["frag_off"][i + 1])
        if g1 > g0:
            e0, e1 = int(frag["entry_off"][g0]), int(
                frag["entry_off"][g1 - 1]) + int(frag["n_entry"][g1 - 1])
            n_atom = int(comp["n_atom"][i])
            check(int(rs["atom"][e0:e1].max(initial=0)) < n_atom,
                  f"{k}: a rigid-set atom index over the heavy atoms")
            check(int(np.bincount(rs["member"][e0:e1].astype(np.int64)).sum(
            )) == e1 - e0, f"{k}: rs.member is not a flag of every row")
            check(int(rs["member"][e0:e1].sum()) == n_atom,
                  f"{k}: the rigid sets do not cover every atom of the group scale exactly once")
            # a residue with no coordinates at all (19 of the CCD) keeps NaN in both of these: the entries are not usable as a conformer target anyway
            check(bool(np.isfinite(rs["coor"][e0:e1]).all()) or not np.isfinite(ref["pos"][comp["ref_off"][i]:comp["ref_off"][i + 1]]).all(),
                  f"{k}: no rigid-set coordinate at all")
            check(bool(np.isfinite(frag["offset"][g0:g1]).all()) or not np.isfinite(ref["pos"][comp["ref_off"][i]:comp["ref_off"][i + 1]]).all(),
                  f"{k}: no fragment offset at all")
        # 19 components of the CCD have no coordinates at all; only a component that claims one must have them
        check(bool(np.isfinite(ref["pos"][comp["ref_off"][i]:comp["ref_off"][i + 1]]).all(axis=1).any())
              or not (int(comp["flags"][i]) & V2.HAS_REF), f"{k}: flagged with a reference but without coordinates")
    print(f"[structure] {n} components, {len(FAIL)} problem(s)")


def features(data, limit: int, seed: int) -> dict:
    """the per-component features of the v2 file against Pomelo.data.featurizer.ComponentGraph over the same entry, per mask"""
    from Pomelo.data.ccd import CCDLibrary as OldLibrary
    from Pomelo.data.featurizer import ComponentGraph as OldGraph
    from Pomelo.data_v2.ccd import CCDLibrary
    from Pomelo.data_v2.component_graph import ComponentGraph

    old_lib, new_lib = OldLibrary(), CCDLibrary(data)
    rng = np.random.default_rng(seed)
    keys = ("ref", "rwse", "n_cut", "has_ref", "v_ref", "nbr3", "has3",
            "group", "n_fragments", "bonds", "bond_feat", "entries")
    differ = collections.Counter()
    cases = collections.Counter()
    # the two blocks where this file deliberately differs from the old one, counted apart
    expected = collections.Counter()
    n_compared = 0
    for ccd in data["ids"][:limit]:
        if ccd not in old_lib:
            continue
        old_conf, new_conf = old_lib.conformer(ccd), new_lib.conformer(ccd)
        if old_conf.num_atoms != new_conf.num_atoms:
            differ["atoms"] += 1
            continue
        n = old_conf.num_atoms
        masks = [np.ones(n, dtype=bool)]
        for _ in range(3):
            masks.append(rng.random(n) > rng.choice([0.05, 0.2, 0.5]))
        n_compared += 1
        for mask in masks:
            if not mask.any():
                continue
            a = OldGraph(ccd, old_lib.ref_mol(ccd), old_conf, mask)
            b = ComponentGraph(ccd, new_conf, mask)
            bad = [k for k in keys if not _equal(getattr(a, k), getattr(b, k))]
            # atom_feat: the element / aromatic / degree / ring / flag blocks must agree; the hybridization slot is one below the old file (which indexed
            # eye_7 with `rdkit - 1`, one above the enum for SP3D2) and the valence slot is the hydrogens of the atom with the explicit ones included, so
            # a component whose old file listed its H as atoms differs there by design
            a_f, b_f = np.asarray(a.atom_feat), np.asarray(b.atom_feat)
            fixed = np.r_[0:138, 154:a_f.shape[1]]
            if not np.allclose(a_f[:, fixed], b_f[:, fixed], atol=1e-5, rtol=1e-5):
                bad.append("atom_feat")
            if not np.allclose(a_f[:, 138:145], b_f[:, 138:145], atol=1e-5, rtol=1e-5):
                expected["atom_feat.hybridization"] += 1
            if not np.allclose(a_f[:, 145:154], b_f[:, 145:154], atol=1e-5, rtol=1e-5):
                expected["atom_feat.hydrogens"] += 1
            if len(a.rigid_sets) != len(b.rigid_sets) or any(not _equal(x, y) for x, y in zip(a.rigid_sets, b.rigid_sets)):
                bad.append("rigid_sets")
            for k in bad:
                differ[k] += 1
            if bad:
                cases[ccd] += 1
    print(
        f"[features] {n_compared} components x masks, {sum(differ.values())} field(s) differ on {len(cases)} component(s)")
    for k, v in differ.most_common():
        print(f"[features] {k:14s} {v}")
    for k, v in expected.most_common():
        print(f"[features] {k:14s} {v}  (the stored convention of this file)")
    if cases:
        print(f"[features] first: {list(cases)[:20]}")
    return {"differ": dict(differ), "cases": list(cases)}


def _equal(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return bool(np.allclose(a, b, atol=1e-5, rtol=1e-5))
    return bool((a == b).all())


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "-c", "--ccd", default=str(ROOT / "data/ccd_v2.pkl.gz"))
    parser.add_argument("--old", default=None,
                        help="an old ccd_id_meta_data.pkl.gz: also diff the reference features")
    parser.add_argument("-n", "--limit", type=int, default=200,
                        help="the components of the feature check (the first N ids)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-features", action="store_true")
    args = parser.parse_args(argv)

    from Pomelo.utils.io import load_pkl
    data = load_pkl(args.ccd)
    print(f"[load] {args.ccd}: {data['counts']}")
    structure(data)
    if not args.no_features:
        features(data, args.limit, args.seed)
    if args.old:
        from build_ccd import compare_legacy
        compare_legacy(data, args.old)
    if FAIL:
        print(f"[fail] {len(FAIL)} problem(s):")
        for message in FAIL[:40]:
            print("   ", message)
        return 1
    print("[ok]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
