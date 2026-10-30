import build_ccd as B
import sys

import gemmi
import numpy as np
from rdkit import Chem, RDLogger

sys.path.insert(0, "/2024133006/zkx_temp/PhysDock")
sys.path.insert(0, "/2024133006/zkx_temp/PhysDock/scripts/data")
RDLogger.DisableLog("rdApp.*")


WANT = {"00P", "003"}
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
    print("=" * 100)
    print(cid, meta.get("type"), "formula", meta.get("formula"),
          "charge", meta.get("pdbx_formal_charge"), "err", err.name)
    aarom = atoms.get("pdbx_aromatic_flag")
    print("  atoms (name, sym, charge, ccd_arom, rd_arom):")
    for i, nm in enumerate(names):
        rd = mol.GetAtomWithIdx(i).GetIsAromatic(
        ) if i < mol.GetNumAtoms() else None
        ca = (aarom[i] if aarom else "N")
        if ca == "Y" or rd:
            print(
                f"    {nm:4s} {symbols[i]:2s} q={charges[i]:+d} ccd={ca} rd={rd}")
    print("  bonds (a, b, order, ccd_arom, rd_arom, rd_type):")
    for b in range(mol.GetNumBonds()):
        bb = mol.GetBondWithIdx(b)
        a1, a2 = bb.GetBeginAtomIdx(), bb.GetEndAtomIdx()
        print(
            f"    {names[a1]:4s}-{names[a2]:4s} ord={int(border[b])} ccd={int(barom[b])} rd={int(bb.GetIsAromatic())} {bb.GetBondType()}")
    try:
        Chem.AssignStereochemistryFrom3D(mol)
    except Exception as e:  # noqa: BLE001
        print("  3d stereo failed", e)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    print("  smiles:", Chem.MolToSmiles(mol))
    ccd_st = atoms.get("pdbx_stereo_config")
    print("  per-atom stereo (name, ccd, rdkit CIP, tags):")
    for i, nm in enumerate(names):
        at = mol.GetAtomWithIdx(i)
        code = at.GetPropsAsDict().get("_CIPCode") if at.HasProp("_CIPCode") else ""
        cs = (ccd_st[i] if ccd_st else "N")
        if cs != "N" or code:
            print(
                f"    {nm:4s} {symbols[i]:2s} ccd={cs} rd={code!r} hs={at.GetTotalNumHs()} chg={at.GetFormalCharge()} deg={at.GetDegree()} tag={at.GetChiralTag()}")
    for a, b, st in zip(bonds.get("atom_id_1", []), bonds.get("atom_id_2", []), bonds.get("pdbx_stereo_config", [])):
        if st and st != "N":
            print(f"  bond stereo {a}-{b} ccd={st}")
    bs = [bb.GetStereo() for bb in mol.GetBonds() if bb.GetStereo()
          != Chem.BondStereo.STEREONONE]
    if bs:
        print("  rd bond stereo:", bs)
