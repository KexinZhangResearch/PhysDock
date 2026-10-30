import build_ccd as B
import json
import sys

import gemmi
import numpy as np
from rdkit import Chem, RDLogger

sys.path.insert(0, "/2024133006/zkx_temp/PhysDock")
sys.path.insert(0, "/2024133006/zkx_temp/PhysDock/scripts/data")
RDLogger.DisableLog("rdApp.*")


report = json.load(open("/tmp/ccd_v2_smoke.json"))
WANT = set(report["ids"]["stereo_mismatch"]) | set(
    report["ids"]["aromatic_atom_mismatch"])
print("stereo mismatch", len(report["ids"]["stereo_mismatch"]), "arom atom mismatch", len(
    report["ids"]["aromatic_atom_mismatch"]))

doc = gemmi.cif.read(
    "/2024133006/zkx_temp/PhysDock/data/raw/ccd_20261025/monomers/components.cif.gz")
for block in doc:
    meta = block.get_mmcif_category("_chem_comp.")
    if not meta or meta["id"][0] not in WANT:
        continue
    cid = meta["id"][0]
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
    bi, bj, border, barom, bster = [], [], [], [], []
    for a, b, order, arom, st in zip(bonds["atom_id_1"], bonds["atom_id_2"], bonds["value_order"], bonds["pdbx_aromatic_flag"],
                                     bonds.get("pdbx_stereo_config", [""] * len(names))):
        if a not in index or b not in index:
            continue
        bi.append(index[a])
        bj.append(index[b])
        border.append(B.BOND_ORDER.get((order or "").strip().upper(), 0))
        barom.append(1 if (arom or "N").strip() == "Y" else 0)
        bster.append(B.V2.BOND_STEREO.get((st or "N").strip(), 0))
    mol = B.build_mol(elements, charges, list(
        zip(bi, bj, border)), pos if np.isfinite(pos).all() else None)
    err, fb = B.sanitize(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    cip, ez = B.perceived_stereo(mol)
    ccd_st = atoms.get("pdbx_stereo_config") or ["N"] * len(names)
    print("-" * 90)
    print(cid, meta.get("type"), "err", err.name)
    diffs = []
    for i, nm in enumerate(names):
        if elements[i] <= 1:
            continue
        ccd = ccd_st[i] if ccd_st[i] in ("R", "S") else ""
        rd = cip.get(i, "")
        if ccd != rd:
            at = mol.GetAtomWithIdx(i)
            diffs.append(
                f"{nm}({symbols[i]}) ccd={ccd or '-'} rd={rd or '-'} chg={at.GetFormalCharge()} deg={at.GetDegree()} nH={at.GetTotalNumHs()} ring={at.IsInRing()}")
    for d in diffs:
        print("   atom:", d)
    for k, b in enumerate(range(mol.GetNumBonds())):
        ccd = B.V2.BOND_STEREO_NAMES[bster[k]] if bster[k] else ""
        rd = ez.get(b, "")
        if ccd != rd and (cdd_ok := True):
            bb = mol.GetBondWithIdx(b)
            print(
                f"   bond: {names[bb.GetBeginAtomIdx()]}-{names[bb.GetEndAtomIdx()]} ccd={ccd or '-'} rd={rd or '-'} arom={int(bb.GetIsAromatic())}")
    sa = atoms.get("pdbx_aromatic_flag") or ["N"] * len(names)
    adiff = [f"{nm} ccd={sa[i]} rd={int(mol.GetAtomWithIdx(i).GetIsAromatic())}" for i, nm in enumerate(names)
             if (sa[i] == "Y") != bool(mol.GetAtomWithIdx(i).GetIsAromatic())]
    if adiff:
        print("   arom:", ", ".join(adiff[:8]),
              "..." if len(adiff) > 8 else "")
