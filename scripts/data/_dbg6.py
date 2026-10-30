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
WANT = set(report["ids"]["aromatic_atom_mismatch"])
print("arom atom mismatch:", len(WANT))

doc = gemmi.cif.read(
    "/2024133006/zkx_temp/PhysDock/data/raw/ccd_20261025/monomers/components.cif.gz")
same_as_smiles = agree_ccd = other = 0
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
    bi, bj, border, barom = [], [], [], []
    for a, b, order, arom in zip(bonds["atom_id_1"], bonds["atom_id_2"], bonds["value_order"], bonds["pdbx_aromatic_flag"]):
        if a not in index or b not in index:
            continue
        bi.append(index[a])
        bj.append(index[b])
        border.append(B.BOND_ORDER.get((order or "").strip().upper(), 0))
        barom.append(1 if (arom or "N").strip() == "Y" else 0)
    mol = B.build_mol(elements, charges, list(
        zip(bi, bj, border)), pos if np.isfinite(pos).all() else None)
    B.sanitize(mol)
    smi_ccd, _ = B.descriptor(
        block.get_mmcif_category("_pdbx_chem_comp_descriptor."))
    m3d = Chem.RemoveHs(mol)
    s3d = Chem.MolToSmiles(m3d)
    smol = Chem.MolFromSmiles(smi_ccd) if smi_ccd else None
    s_ccd = Chem.MolToSmiles(smol) if smol is not None else "(unparsed)"
    sa = atoms.get("pdbx_aromatic_flag") or ["N"] * len(names)
    ccd_arom = sum(1 for x in sa if x == "Y")
    rd_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    sami_arom = sum(1 for a in smol.GetAtoms()
                    if a.GetIsAromatic()) if smol is not None else -1
    tag = "SAME3D" if s3d == s_ccd else (
        "CCD" if rd_arom == ccd_arom else "DIFF")
    if s3d == s_ccd:
        same_as_smiles += 1
    elif rd_arom == ccd_arom:
        agree_ccd += 1
    else:
        other += 1
    print(f"{cid} {tag:7s} arom(ccd={ccd_arom} rd3d={rd_arom} smi={sami_arom})")
    if tag == "DIFF":
        print("   ccd smiles:", s_ccd[:120])
        print("   3d  smiles:", s3d[:120])
print("same as ccd smiles:", same_as_smiles,
      "| 3d==ccd count:", agree_ccd, "| other:", other)

# ------------------------------------------------------------------ 01S
for block in doc:
    meta = block.get_mmcif_category("_chem_comp.")
    if not meta or meta["id"][0] != "01S":
        continue
    atoms = block.get_mmcif_category("_chem_comp_atom.")
    bonds = block.get_mmcif_category("_chem_comp_bond.")
    names = atoms["atom_id"]
    print("=" * 90)
    print("01S", meta.get("name"), meta.get("formula"))
    for a, b, order, st in zip(bonds["atom_id_1"], bonds["atom_id_2"], bonds["value_order"], bonds.get("pdbx_stereo_config", [])):
        print(f"  {a:4s}-{b:4s} {order} {st}")
    for nm, sy, st in zip(names, atoms["type_symbol"], atoms.get("pdbx_stereo_config", [])):
        print(f"  {nm:4s} {sy:2s} {st}")
    print("  smiles:", B.descriptor(
        block.get_mmcif_category("_pdbx_chem_comp_descriptor."))[0])
