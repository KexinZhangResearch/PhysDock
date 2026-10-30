import build_ccd as B
import sys

import gemmi
import numpy as np
from rdkit import Chem, RDLogger

sys.path.insert(0, "/2024133006/zkx_temp/PhysDock")
sys.path.insert(0, "/2024133006/zkx_temp/PhysDock/scripts/data")
RDLogger.DisableLog("rdApp.*")


doc = gemmi.cif.read(
    "/2024133006/zkx_temp/PhysDock/data/raw/ccd_20261025/monomers/components.cif.gz")
vocab, vtype, ids = {}, {}, []

arom_cases, stereo_cases = [], []
n = 0
for block in doc:
    if n >= 300:
        break
    meta = block.get_mmcif_category("_chem_comp.")
    if not meta:
        continue
    n += 1
    cid = meta["id"][0]
    (comp, atom, ref, bond), why = B.build(block, vocab, vtype, ids)
    ids.append(cid)
    atoms = block.get_mmcif_category("_chem_comp_atom.")
    bonds = block.get_mmcif_category("_chem_comp_bond.")
    names = atoms["atom_id"]
    symbols = [s.strip().upper() for s in atoms["type_symbol"]]
    elements = np.array([B.atomic_number(s) for s in symbols], dtype=np.int64)
    charges = np.array([int(B.num(x) or 0) for x in atoms.get(
        "charge", [0] * len(names))], dtype=np.int64)
    ideal = B.xyz(atoms, ("pdbx_model_Cartn_x_ideal",
                  "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal"), len(names))
    model = B.xyz(atoms, ("model_Cartn_x", "model_Cartn_y",
                  "model_Cartn_z"), len(names))
    pos = np.where(np.isfinite(ideal).all(axis=1)[:, None], ideal, model)
    index = {nm: i for i, nm in enumerate(names)}
    bi, bj, border, barom = [], [], [], []
    for a, b, order, arom in zip(bonds["atom_id_1"], bonds["atom_id_2"], bonds["value_order"], bonds["pdbx_aromatic_flag"]):
        if a not in index or b not in index:
            continue
        bi.append(index[a])
        bj.append(index[b])
        border.append(B.BOND_ORDER.get((order or "").strip().upper(), 0))
        barom.append(1 if (arom or "N").strip() == "Y" else 0)
    bi, bj = np.array(bi), np.array(bj)
    border, barom = np.array(border), np.array(barom)
    mol = B.build_mol(elements, charges, list(zip(bi.tolist(), bj.tolist(
    ), border.tolist())), pos if np.isfinite(pos).all() else None)
    err, fb = B.sanitize(mol)
    bad = []
    for b in range(min(mol.GetNumBonds(), len(barom))):
        bb = mol.GetBondWithIdx(b)
        if int(bb.GetIsAromatic()) != int(barom[b]):
            a1, a2 = bb.GetBeginAtomIdx(), bb.GetEndAtomIdx()
            bad.append((names[a1], names[a2], int(border[b]), int(
                barom[b]), int(bb.GetIsAromatic()), symbols[a1], symbols[a2]))
    if bad:
        arom_cases.append((cid, len(bad), err.name, fb, bad[:4]))
    if comp["n_stereo"] != comp["n_stereo_rd"] or comp["n_ez"] != comp["n_ez_rd"]:
        stereo_cases.append(
            (cid, comp["n_stereo"], comp["n_stereo_rd"], comp["n_ez"], comp["n_ez_rd"], fb))

print("=== aromatic cases:", len(arom_cases))
for c in arom_cases[:20]:
    print(" ", c[0], "n_bad=", c[1], "err=", c[2], "fallback=", c[3])
    for x in c[4]:
        print("      ", x)
print("=== stereo cases:", len(stereo_cases))
for c in stereo_cases[:40]:
    print(" ", c)
