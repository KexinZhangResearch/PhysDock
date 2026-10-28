"""The features of Pomelo (Pomelo.models.model), on three nested scales: atoms -> fragments (the rigid groups of Pomelo.data.rigid_groups) -> conformers
(residues, ligand molecules). An atom is in one fragment, a fragment in one conformer; the peptide bonds between conformers are edges of the topology.

Every feature at the finest scale it is defined at:

  atoms        atom_feat: the CCD reference features without the positions and the chirality tag, the random walk on the bond graph (RWSE), the rotatable bonds
               at the atom, the flags (reference conformer, protein / ligand / pocket of its conformer, single-atom fragment, three bonded neighbours, bonded
               neighbours); v_ref: the signed volume of the first three bonded neighbours in the reference (a pseudoscalar); ref_f_nbr (r - mean of the bonded
               neighbours, in the frame of the atom's fragment) and ref_conf (r - conformer centre, in the frame of the conformer): reference vectors, every frame
               randomly rotated and shifted, rotated into the frame of a noisy sample by a Kabsch rotation in the decoder
  fragments    frag_feat: atoms, rigid-set atoms, bonds to other fragments, single atom, slot in a standard residue, has_ref, protein / ligand / pocket;
               rs_frag / rs_atom / rs_ref: the rigid set of every fragment (its atoms and the far atom of each of its rotatable bonds) in a frame of its own;
               frag_ref_offset: member centre - rigid-set centre; bond_ref: every bond in the frame of the fragment of each end
  conformers   conf_feat: restype, protein / ligand / peptide, pocket, key residues, template flags, size, has_ref; templ_pos (the pseudo-beta atom, every chain in
               a frame of its own), templ_next / templ_prev (the chain neighbours of the template); residue_index, asym_id, entity_id, sym_id
  topology     bond_index [Nb, 2], bond_feat (type, ring, conjugated, rotatable, between conformers); edge_src / edge_dst [2 Nb] (every bond both ways),
               edge_cross_frag / edge_cross_conf (an edge between two fragments / two conformers)
  maps         atom_to_frag, atom_to_conf, frag_to_conf; masks atom_mask, frag_mask, conf_mask, rs_mask, bond_mask, edge_mask

The crop takes whole conformers, closest to the crop centre first, until a budget would overflow (atoms <= atom_crop_size, fragments <= fragment_crop_size,
default atom_crop_size / 2, conformers <= crop_size, rigid-set entries and bonds <= 2 atom_crop_size); in training every scale is padded to its budget.
"""
import logging
import os
import random
from collections import OrderedDict
from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np
import torch
from rdkit import Chem

import Pomelo.data.constants as rc
from Pomelo.data.ccd import CCDLibrary
from Pomelo.data.constants.periodic_table import PeriodicTable
from Pomelo.data.meta import SystemMeta
from Pomelo.data.rigid_groups import rigid_groups
from Pomelo.utils.io import load_pkl

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeatureConfig:
    """Featurisation settings (configs features.yaml); train_* are only used with training=True."""
    crop_size: Optional[int] = 256              # max conformers of a crop; None = no crop
    atom_crop_size: int = 2048                  # max atoms of a crop
    fragment_crop_size: Optional[int] = None    # max fragments of a crop (None: atom_crop_size // 2)
    key_res_random_mask_ratio: float = 0.5      # prob. that a key-residue flag is masked (also at inference)
    pocket_type: str = "atom"                   # "atom": any atom / "ca": CA within the cutoff
    pocket_cutoff: float = 6.0
    pocket_dist_type: str = "ligand"            # "ligand": any ligand atom / "ligand_centre": ligand centre
    use_pocket: bool = True
    use_key_res: bool = True
    single_ligand: bool = False                 # True: only the largest single-component ligand chain is kept
    use_sym_id: bool = True                     # False: sym_id is 0
    use_template: bool = True                   # False: no self-template, in training and at inference
    train_pocket_type_atom_ratio: float = 0.5
    train_pocket_cutoff_ligand_min: float = 6.0
    train_pocket_cutoff_ligand_max: float = 12.0
    train_pocket_cutoff_ligand_centre_min: float = 10.0
    train_pocket_cutoff_ligand_centre_max: float = 16.0
    train_pocket_dist_type_ligand_ratio: float = 0.5
    train_use_pocket_ratio: float = 0.5
    train_use_key_res_ratio: float = 0.5
    train_shuffle_sym_id: bool = True
    train_spatial_crop_ligand_ratio: float = 0.2
    train_spatial_crop_interface_ratio: float = 0.4
    train_spatial_crop_interface_threshold: float = 15.0
    train_crop_ligand_centre: bool = False      # True: every crop is centred on the centre of the largest ligand
    train_use_template_ratio: float = 0.25      # prob. that the template is used
    train_template_mask_max_ratio: float = 0.4


@dataclass(frozen=True)
class SystemEntry:
    """One system: the pickle path, an optional id"""
    path: str
    system_id: Optional[str] = None
    remove_ligand: bool = False

    @property
    def name(self) -> str:
        if self.system_id is not None:
            return self.system_id
        base = os.path.basename(self.path)
        return base[:-7] if base.endswith(".pkl.gz") else base[:-4] if base.endswith(".pkl") else base


class Sample(NamedTuple):
    features: dict      # {key: tensor}
    meta: SystemMeta


def _check_system(data, path) -> None:
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: not a system pickle (expected a non-empty {{chain_id: chain}} dict)")
    for chain_id, chain in data.items():
        if not isinstance(chain_id, str):
            raise ValueError(f"{path}: chain ids must be strings, got {chain_id!r}")
        for key in ("ccds", "all_atom_positions", "all_atom_mask"):
            if key not in chain:
                raise ValueError(f"{path}: chain {chain_id!r} has no {key!r}")
        if not len(chain["ccds"]) == len(chain["all_atom_positions"]) == len(chain["all_atom_mask"]):
            raise ValueError(f"{path}: chain {chain_id!r} has inconsistent numbers of components")
        for i, (ccd, pos, mask) in enumerate(zip(chain["ccds"], chain["all_atom_positions"], chain["all_atom_mask"])):
            if not rc.is_unk(ccd) and (np.ndim(pos) != 2 or np.shape(pos)[-1] != 3 or np.shape(mask) != (len(pos),)):
                raise ValueError(f"{path}: chain {chain_id!r} component {i}: positions {np.shape(pos)} and mask "
                                 f"{np.shape(mask)} do not match")


def _present_atoms(chain) -> np.ndarray:
    """Coordinates of the atoms with a position [n, 3]."""
    if not len(chain["all_atom_positions"]):
        return np.zeros([0, 3], dtype=np.float32)
    pos = np.concatenate(chain["all_atom_positions"], axis=0)
    return pos[np.concatenate(chain["all_atom_mask"], axis=0).astype(np.bool_)]


def _pocket(chain, ligand_atoms, pocket_type: str, dist_type: str, cutoff: float, chunk: int = 4096) -> np.ndarray:
    """Pocket flag per component of a receptor chain [n_components]."""
    coords, owner = [], []
    for i, (ccd, pos, mask) in enumerate(zip(chain["ccds"], chain["all_atom_positions"], chain["all_atom_mask"])):
        mask = np.asarray(mask).astype(np.bool_)
        if not rc.is_standard(ccd) or rc.is_unk(ccd) or mask.shape[0] < 2 or not mask[1]:   # [legacy] atom 1 = CA
            continue
        if pocket_type == "atom":
            coords.append(pos[mask])
            owner += [i] * int(mask.sum())
        else:
            coords.append(pos[1][None])
            owner.append(i)
    pocket = np.zeros([len(chain["ccds"])], dtype=np.float32)
    if not coords:
        return pocket
    coords, owner = np.concatenate(coords, axis=0), np.asarray(owner)
    used = []
    for lig in ligand_atoms:
        if not len(lig):
            continue
        if dist_type == "ligand":
            close = np.zeros(len(coords), dtype=np.bool_)
            for s in range(0, len(coords), chunk):              # chunked to bound memory, same float32 values
                close[s:s + chunk] = np.any(np.linalg.norm(coords[s:s + chunk, None] - lig[None], axis=-1) < cutoff, axis=-1)
        else:
            close = np.linalg.norm(coords - np.mean(lig, axis=0, keepdims=True), axis=-1) < cutoff
        used.append(owner[close])
    if used:
        pocket[sorted(set(np.concatenate(used).tolist()))] = 1.
    return pocket


ATOM_COLUMNS = [i for i in range(167) if not (i < 3 or 158 <= i < 161)]      # ref_feat without the positions and the RDKit chirality tag
RWSE_STEPS = 16
BOND_TYPES = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
N_BOND_FEAT = len(BOND_TYPES) + 1 + 4                 # type one-hot (+ other), in ring, conjugated, rotatable, between conformers
ATOM_FLAGS = ("protein", "ligand", "pocket", "single-atom fragment", "three bonded neighbours", "bonded neighbours in its conformer")
FRAG_FLAGS = ("protein", "ligand", "pocket")
N_ATOM_FEAT = len(ATOM_COLUMNS) + RWSE_STEPS + 2 + len(ATOM_FLAGS)      # + n_cut, has_ref, the flags
FRAG_SLOTS = 8
N_FRAG_FEAT = 6 + FRAG_SLOTS + len(FRAG_FLAGS)
N_CONF_FEAT = 32 + 3 + 1 + 7 + 3 + 3 + 3             # restype, kinds, pocket, key residues, template flags, used flags, size
REF_TRANS = 1.0                                       # Angstrom: the random shift of every augmented reference frame
REF_SWAPS = {"ARG": (("NH1", "NH2"),)}                # the CCD reference of ARG has NH1 trans to CD (PDB: cis; aligned 0.66 A as named, 0.12 A swapped)


def random_rotation(n: int) -> np.ndarray:
    """[n, 3, 3] uniform proper rotations"""
    q, r = np.linalg.qr(np.random.randn(n, 3, 3))
    q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    q[np.linalg.det(q) < 0, :, 0] *= -1
    return q


def signed_volume_np(y: np.ndarray, idx: np.ndarray, has3: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """u1 . (u2 x u3) of the unit vectors to the three neighbours (Pomelo.models.primitives.geometry.signed_volume)"""
    v = y[idx] - y[:, None]
    u = v / np.sqrt((v ** 2).sum(-1, keepdims=True) + eps)
    return (u[:, 0] * np.cross(u[:, 1], u[:, 2])).sum(-1) * has3


class ComponentGraph:
    """the per-component part of the features (cached per CCD and set of present atoms): local atom indices 0 .. n - 1 (the present atoms in CCD order)"""

    def __init__(self, ccd: str, mol, conf, mask: np.ndarray) -> None:
        present = np.flatnonzero(mask)
        n_full, n = len(mask), len(present)
        local = -np.ones(n_full, dtype=np.int64)
        local[present] = np.arange(n)
        self.atoms = present
        self.n = n
        ref = np.array(conf.ref_feat[:, :3], dtype=np.float64)
        for a, b in REF_SWAPS.get(ccd, ()):
            i, j = conf.index(a), conf.index(b)
            if i is not None and j is not None:
                ref[[i, j]] = ref[[j, i]]
        self.has_ref = bool(n_full < 2 or np.abs(ref - ref.mean(0)).max() > 1e-6)
        self.ref = ref[present]
        if mol is not None and mol.GetNumAtoms() == n_full:
            rg = rigid_groups(mol, mask)
            cut = {frozenset(c) for c in rg.cut}
            bonds, feat = [], []
            for b in mol.GetBonds():
                i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                if not (mask[i] and mask[j]):
                    continue
                t = BOND_TYPES.index(b.GetBondType()) if b.GetBondType() in BOND_TYPES else len(BOND_TYPES)
                f = np.zeros(N_BOND_FEAT, dtype=np.float32)
                f[t] = 1
                f[len(BOND_TYPES) + 1:len(BOND_TYPES) + 4] = (b.IsInRing(), b.GetIsConjugated(), frozenset((i, j)) in cut)
                bonds.append((local[i], local[j]))
                feat.append(f)
            g = rg.group[present]
            sets = [local[s] for s in rg.rigid_sets]
            n_cut = np.zeros(n, dtype=np.float32)
            for i, j in rg.cut:
                n_cut[local[i]] += 1
                n_cut[local[j]] += 1
        else:                                             # (no RDKit molecule: the component one rigid fragment, the bonds of the CCD table)
            bt = np.asarray(conf.bonds)[np.ix_(present, present)]
            ii, jj = np.nonzero(np.triu(bt > 0, 1))
            bonds = list(zip(ii.tolist(), jj.tolist()))
            feat = [np.eye(N_BOND_FEAT, dtype=np.float32)[len(BOND_TYPES)] for _ in bonds]
            g = np.zeros(n, dtype=np.int64)
            sets = [np.arange(n_full)[present]]
            sets = [local[s] for s in sets]
            n_cut = np.zeros(n, dtype=np.float32)
        uniq = {}
        self.group = np.array([uniq.setdefault(x, len(uniq)) for x in g.tolist()], dtype=np.int64)       # fragments in the order of their first atom
        old = {v: k for k, v in uniq.items()}
        self.rigid_sets = [np.sort(sets[old[k]]) for k in range(len(uniq))]
        self.n_fragments = len(uniq)
        self.bonds = np.array(bonds, dtype=np.int64).reshape(-1, 2)
        self.bond_feat = np.array(feat, dtype=np.float32).reshape(-1, N_BOND_FEAT)
        self.n_cut = n_cut
        nbrs = [[] for _ in range(n)]
        for i, j in self.bonds.tolist():
            nbrs[i].append(j)
            nbrs[j].append(i)
        self.nbrs = [sorted(x) for x in nbrs]
        self.nbr3 = np.array([(x + [0, 0, 0])[:3] if len(x) >= 3 else [0, 0, 0] for x in self.nbrs], dtype=np.int64).reshape(-1, 3)
        self.has3 = np.array([len(x) >= 3 for x in self.nbrs], dtype=np.float32)
        self.v_ref = signed_volume_np(self.ref, self.nbr3, self.has3) * float(self.has_ref) if n else np.zeros(0)
        adj = np.zeros((n, n))
        for i, j in self.bonds.tolist():
            adj[i, j] = adj[j, i] = 1
        p = adj / np.maximum(adj.sum(1, keepdims=True), 1)
        walk, rw = p, np.zeros((n, RWSE_STEPS), dtype=np.float32)
        for k in range(RWSE_STEPS):
            rw[:, k] = np.diagonal(walk)
            walk = walk @ p
        self.rwse = rw
        self.atom_feat = np.asarray(conf.ref_feat, dtype=np.float32)[present][:, ATOM_COLUMNS]
        self.ref_feat = np.asarray(conf.ref_feat, dtype=np.float32)[present]
        self.atom_names = [conf.atom_names[i] for i in present]
        self.elements = [PeriodicTable[conf.elements[i]] for i in present]
        self.entries = int(sum(len(s) for s in self.rigid_sets))


class Featurizer:
    """Featurise one SystemEntry -> Sample with the three-scale features (see the module docstring). The settings of FeatureConfig (the pocket, the key residues,
    the crop centre, the template, the random settings of training) as SystemFeaturizer; the MSA is not read."""

    def __init__(self, ccd: CCDLibrary, config: FeatureConfig = None, training: bool = False, cache_size: int = 8192) -> None:
        self.ccd = ccd
        self.config = config if config is not None else FeatureConfig()
        self.training = training
        if training and self.config.crop_size is None:
            raise ValueError("training needs crop_size (features are padded to the crop sizes)")
        self._graphs = OrderedDict()
        self.cache_size = cache_size

    def budgets(self) -> dict:
        cfg = self.config
        na = cfg.atom_crop_size
        return {"atoms": na, "fragments": cfg.fragment_crop_size or na // 2, "conformers": cfg.crop_size, "entries": 2 * na, "bonds": 2 * na}

    def graph(self, ccd: str, mask: np.ndarray) -> ComponentGraph:
        key = (ccd, mask.tobytes())
        if key in self._graphs:
            self._graphs.move_to_end(key)
            return self._graphs[key]
        g = ComponentGraph(ccd, self.ccd.ref_mol(ccd), self.ccd.conformer(ccd), mask)
        self._graphs[key] = g
        if len(self._graphs) > self.cache_size:
            self._graphs.popitem(last=False)
        return g

    # ------------------------------------------------------------------ components
    def _components(self, chain_id, label, pocket, use_pocket, use_key_res, path):
        """the complete components of an input chain (as SystemFeaturizer._chain: a standard residue needs CA, CB and its centre / pseudo-beta atoms)"""
        ccds = list(label["ccds"])
        n = len(ccds)
        protein = not chain_id.isdigit()
        if "salt bridges" in label and use_key_res:
            key_res = np.stack([label["salt bridges"], label["pi-cation interactions"], label["hydrophobic interactions"], label["pi-stacking"],
                                label["hydrogen bonds"], label["metal complexes"], np.zeros_like(label["salt bridges"])], axis=-1).astype(np.float32)
        else:
            key_res = np.zeros([n, 7], dtype=np.float32)
        key_res = key_res * (np.random.random([n, 7]) > self.config.key_res_random_mask_ratio)
        if pocket is None or not use_pocket:
            pocket = np.zeros([n], dtype=np.float32)
        out = []
        for i, ccd in enumerate(ccds):
            if rc.is_unk(ccd) or ccd not in self.ccd:
                continue
            conf = self.ccd.conformer(ccd)
            mask = np.asarray(label["all_atom_mask"][i]).astype(np.bool_)
            if mask.shape[0] != conf.num_atoms:
                raise ValueError(f"{path}: chain {chain_id!r} component {i} ({ccd!r}) has {mask.shape[0]} atom slots, the CCD library has {conf.num_atoms}")
            std = rc.is_standard(ccd)
            if not mask.any():
                continue
            centre = beta = None
            if std:
                if not mask[1] or (ccd != "GLY" and not mask[4]):
                    continue
                centre, beta = conf.index(rc.standard_ccd_to_token_centre_atom_name[ccd]), conf.index(rc.standard_ccd_to_token_pseudo_beta_atom_name[ccd])
                if centre is None or beta is None or not mask[centre] or not mask[beta]:
                    continue
            g = self.graph(ccd, mask)
            local = -np.ones(len(mask), dtype=np.int64)
            local[g.atoms] = np.arange(g.n)
            out.append(dict(chain=chain_id, ccd=ccd, res=i, graph=g, x=np.asarray(label["all_atom_positions"][i], dtype=np.float32)[g.atoms],
                            protein=protein, standard=std, pocket=float(pocket[i]), key_res=key_res[i],
                            restype=rc.standard_ccds.index(ccd) if ccd in rc.standard_ccds else 20,
                            centre=int(local[centre]) if centre is not None else 0, beta=int(local[beta]) if beta is not None else 0,
                            n_atom=local[conf.index("N")] if std and conf.index("N") is not None else -1,
                            c_atom=local[conf.index("C")] if std and conf.index("C") is not None else -1))
        return out

    def __call__(self, entry: SystemEntry) -> Sample:
        cfg = self.config
        if self.training:
            pocket_type = random.choices(["atom", "ca"], [cfg.train_pocket_type_atom_ratio, 1 - cfg.train_pocket_type_atom_ratio])[0]
            dist_type = random.choices(["ligand", "ligand_centre"], [cfg.train_pocket_dist_type_ligand_ratio, 1 - cfg.train_pocket_dist_type_ligand_ratio])[0]
            lo, hi = ((cfg.train_pocket_cutoff_ligand_min, cfg.train_pocket_cutoff_ligand_max) if dist_type == "ligand"
                      else (cfg.train_pocket_cutoff_ligand_centre_min, cfg.train_pocket_cutoff_ligand_centre_max))
            cutoff = lo + random.random() * (hi - lo)
            use_pocket, use_key_res = random.random() < cfg.train_use_pocket_ratio, random.random() < cfg.train_use_key_res_ratio
        else:
            pocket_type, cutoff, dist_type = cfg.pocket_type, cfg.pocket_cutoff, cfg.pocket_dist_type
            use_pocket, use_key_res = cfg.use_pocket, cfg.use_key_res
        data = load_pkl(entry.path)
        _check_system(data, entry.path)
        receptor_ids = [c for c in data if not c.isdigit()]
        ligand_ids = [c for c in data if c.isdigit()]
        if cfg.single_ligand:
            single = [c for c in ligand_ids if len(data[c]["ccds"]) == 1 and len(_present_atoms(data[c]))]
            ligand_ids = [max(single, key=lambda c: (len(_present_atoms(data[c])), c))] if single else []
        ligand_atoms = [_present_atoms(data[c]) for c in ligand_ids]
        pockets = {c: _pocket(data[c], ligand_atoms, pocket_type, dist_type, cutoff) for c in receptor_ids if ligand_ids}
        chain_ids = receptor_ids + ([] if entry.remove_ligand else ligand_ids)
        chains = OrderedDict()
        for c in chain_ids:
            comps = self._components(c, data[c], pockets.get(c), use_pocket, use_key_res, entry.path)
            if comps:
                chains[c] = comps
            else:
                logger.warning("%s: chain %s has no complete component and is skipped", entry.name, c)
        if not chains:
            raise ValueError(f"{entry.name}: no chain with a complete component")
        asym_to_chain = self._assembly(chains, data)
        comps = [x for c in chains.values() for x in c]
        if cfg.crop_size is not None:
            comps = self._crop(comps, entry.name)
        remap = {}                                            # the chains of the crop numbered 0 .. n - 1 (an asym id is then below the number of conformers)
        for x in comps:
            remap.setdefault(x["asym"], len(remap))
        for x in comps:
            x["asym"] = remap[x["asym"]]
        asym_to_chain = {remap[a]: c for a, c in asym_to_chain.items() if a in remap}
        ents = {}                                             # the entities of the crop numbered 0 .. too (the codes of the attention)
        for x in comps:
            x["entity"] = ents.setdefault(x["entity"], len(ents))
        return self._features(comps, asym_to_chain, entry, use_pocket, use_key_res)

    def _assembly(self, chains, data) -> dict:
        entities = OrderedDict()
        for c in chains:
            entities.setdefault("-".join(data[c]["ccds"]), []).append(c)
        asym_to_chain = {}
        for entity_id, ids in enumerate(entities.values()):
            ids = list(ids)
            if self.training and self.config.train_shuffle_sym_id:
                random.shuffle(ids)
            for sym_id, c in enumerate(ids):
                asym = len(asym_to_chain)
                for x in chains[c]:
                    x.update(asym=asym, sym=sym_id, entity=entity_id)
                asym_to_chain[asym] = c
        order = sorted(chains, key=lambda c: chains[c][0]["asym"])
        for c in order:
            chains.move_to_end(c)
        return asym_to_chain

    def _crop(self, comps, name: str):
        """whole conformers by distance to the crop centre until a budget would overflow (the order of the components kept)"""
        cfg, budget = self.config, self.budgets()
        lig = [x["x"] for x in comps if not x["protein"] and sum(1 for y in comps if y["chain"] == x["chain"]) == 1]
        reps = [x["x"][[x["centre"]]] if x["standard"] else x["x"] for x in comps]
        rep_pts = np.stack([r.mean(0) for r in reps])
        asym = np.array([x["asym"] for x in comps])
        seed = random.random()
        if not self.training and len(lig) == 1:
            centre = lig[0].mean(0)[None]
        elif self.training and cfg.train_crop_ligand_centre and lig:
            centre = max(lig, key=len).mean(0)[None]
        elif seed < (cfg.train_spatial_crop_ligand_ratio if self.training else 1.0) and lig:
            centre = random.choice(np.concatenate(lig))[None]
        elif seed < cfg.train_spatial_crop_ligand_ratio + cfg.train_spatial_crop_interface_ratio and len(set(asym.tolist())) > 1:
            d = np.linalg.norm(rep_pts[:, None] - rep_pts[None], axis=-1) + (asym[:, None] == asym[None]) * 1e4
            interface = (d < cfg.train_spatial_crop_interface_threshold).any(-1)
            centre = random.choice(rep_pts[interface] if interface.any() else rep_pts)[None]
        else:
            centre = random.choice(rep_pts)[None]
        dist = np.array([np.linalg.norm(r - centre, axis=-1).min() for r in reps])
        used = dict.fromkeys(budget, 0)
        keep = np.zeros(len(comps), dtype=bool)
        for k in np.argsort(dist, kind="stable").tolist():
            g = comps[k]["graph"]
            need = {"atoms": g.n, "fragments": g.n_fragments, "conformers": 1, "entries": g.entries, "bonds": len(g.bonds) + 1}
            if any(used[b] + need[b] > budget[b] for b in budget):
                break
            keep[k] = True
            for b in budget:
                used[b] += need[b]
        if not keep.any():
            raise ValueError(f"{name}: the component closest to the crop centre does not fit into the crop budgets {budget}")
        return [x for x, k in zip(comps, keep) if k]

    # ------------------------------------------------------------------ arrays
    def _features(self, comps, asym_to_chain, entry, use_pocket, use_key_res) -> Sample:
        cfg = self.config
        nc = len(comps)
        a_off = np.cumsum([0] + [x["graph"].n for x in comps])
        f_off = np.cumsum([0] + [x["graph"].n_fragments for x in comps])
        na, nf = int(a_off[-1]), int(f_off[-1])
        x_gt = np.concatenate([x["x"] for x in comps]).astype(np.float32)
        a2c = np.concatenate([np.full(x["graph"].n, k) for k, x in enumerate(comps)])
        a2f = np.concatenate([x["graph"].group + f_off[k] for k, x in enumerate(comps)])
        f2c = np.concatenate([np.full(x["graph"].n_fragments, k) for k, x in enumerate(comps)])
        atom_feat = np.concatenate([np.concatenate([x["graph"].atom_feat, x["graph"].rwse, x["graph"].n_cut[:, None],
                                                    np.full((x["graph"].n, 1), float(x["graph"].has_ref))], -1) for x in comps]).astype(np.float32)
        v_ref = np.concatenate([x["graph"].v_ref for x in comps]).astype(np.float32)
        nbr3 = np.concatenate([x["graph"].nbr3 + a_off[k] for k, x in enumerate(comps)])
        has3 = np.concatenate([x["graph"].has3 for x in comps])
        # the bonds: inside the components, then the peptide bonds
        bonds = [x["graph"].bonds + a_off[k] for k, x in enumerate(comps)]
        bfeat = [x["graph"].bond_feat for x in comps]
        for k in range(nc - 1):
            p, q = comps[k], comps[k + 1]
            if (p["standard"] and q["standard"] and p["chain"] == q["chain"] and q["res"] == p["res"] + 1 and p["c_atom"] >= 0 and q["n_atom"] >= 0):
                bonds.append(np.array([[a_off[k] + p["c_atom"], a_off[k + 1] + q["n_atom"]]]))
                f = np.zeros((1, N_BOND_FEAT), dtype=np.float32)
                f[0, 0], f[0, len(BOND_TYPES) + 2], f[0, -1] = 1, 1, 1          # single, conjugated (the amide), between conformers
                bfeat.append(f)
        bond_index = np.concatenate(bonds).astype(np.int64).reshape(-1, 2)
        bond_feat = np.concatenate(bfeat).astype(np.float32).reshape(-1, N_BOND_FEAT)
        # the references: every fragment's rigid set and every conformer in a random frame of its own (Angstrom)
        rot_f, sh_f = random_rotation(max(nf, 1)), np.random.randn(max(nf, 1), 3) * REF_TRANS
        rot_c, sh_c = random_rotation(max(nc, 1)), np.random.randn(max(nc, 1), 3) * REF_TRANS
        rs_frag, rs_atom, rs_ref, atom_rs = [], [], [], np.zeros(na, dtype=np.int64)
        ref_f_nbr, ref_conf = np.zeros((na, 3), np.float32), np.zeros((na, 3), np.float32)
        frag_offset = np.zeros((nf, 3), np.float32)
        frag_feat = np.zeros((nf, N_FRAG_FEAT - len(FRAG_FLAGS)), np.float32)   # (the flags appended below)
        bond_ref = np.zeros((len(bond_index), 2, 3), np.float32)
        frame_of = np.zeros((nf, 3), np.float64)                # the centre of every rigid set in the reference (for bond_ref)
        e = 0
        for k, x in enumerate(comps):
            g = x["graph"]
            y = g.ref
            yc = (y - y.mean(0)) if g.n else y
            ref_conf[a_off[k]:a_off[k + 1]] = yc @ rot_c[k].T + sh_c[k]
            for j, s in enumerate(g.rigid_sets):
                fi = f_off[k] + j
                c = y[s].mean(0)
                members = np.flatnonzero(g.group == j)
                for a in s.tolist():
                    rs_frag.append(fi)
                    rs_atom.append(a_off[k] + a)
                    rs_ref.append((y[a] - c) @ rot_f[fi].T + sh_f[fi])
                    if g.group[a] == j:
                        atom_rs[a_off[k] + a] = e
                    e += 1
                frag_offset[fi] = (y[members].mean(0) - c) @ rot_f[fi].T
                frame_of[fi] = c
                ncut = sum(1 for i2, j2 in g.bonds.tolist() if (g.group[i2] == j) != (g.group[j2] == j))
                slot = np.eye(FRAG_SLOTS)[min(j, FRAG_SLOTS - 1)] if x["standard"] else np.zeros(FRAG_SLOTS)
                frag_feat[fi] = np.concatenate([[len(members) / 8, len(s) / 8, ncut, float(len(members) == 1), float(x["standard"]), float(g.has_ref)], slot])
            for a in range(g.n):
                nb = g.nbrs[a]
                if nb:
                    fi = f_off[k] + g.group[a]
                    ref_f_nbr[a_off[k] + a] = (y[a] - y[nb].mean(0)) @ rot_f[fi].T
        for b, (i, j) in enumerate(bond_index.tolist()):
            if a2c[i] != a2c[j]:
                continue                                       # (a peptide bond: no common reference; its vector is the sample's only)
            k = a2c[i]
            y = comps[k]["graph"].ref
            yi, yj = y[i - a_off[k]], y[j - a_off[k]]
            bond_ref[b, 0] = (yj - yi) @ rot_f[a2f[i]].T
            bond_ref[b, 1] = (yi - yj) @ rot_f[a2f[j]].T
        for i, j in bond_index.tolist():                       # bonds to other conformers of every fragment
            if a2c[i] != a2c[j]:
                frag_feat[a2f[i], 2] += 1
                frag_feat[a2f[j], 2] += 1
        # conformers
        restype = np.array([x["restype"] for x in comps], dtype=np.int64)
        is_protein = np.array([x["protein"] for x in comps], dtype=np.float32)
        std = np.array([x["standard"] for x in comps], dtype=np.float32)
        short_poly = np.array([(not x["protein"]) and x["standard"] for x in comps], dtype=np.float32)
        is_protein = np.maximum(is_protein, short_poly)                 # a peptide ligand counts as protein (as SystemFeaturizer)
        is_ligand = 1 - is_protein
        is_pocket = np.array([x["pocket"] for x in comps], dtype=np.float32)
        key_res = np.stack([x["key_res"] for x in comps]).astype(np.float32)
        res_idx = np.array([x["res"] for x in comps], dtype=np.int64)
        asym = np.array([x["asym"] for x in comps], dtype=np.int64)
        entity = np.array([x["entity"] for x in comps], dtype=np.int64)
        sym = np.array([x["sym"] for x in comps], dtype=np.int64) if cfg.use_sym_id else np.zeros(nc, dtype=np.int64)
        centre_atom = np.array([a_off[k] + (x["centre"] if x["standard"] else 0) for k, x in enumerate(comps)], dtype=np.int64)
        beta_atom = np.array([a_off[k] + (x["beta"] if x["standard"] else 0) for k, x in enumerate(comps)], dtype=np.int64)
        # template: the pseudo-beta atoms of the protein residues, every chain centred, rotated and shifted on its own
        templ_used = bool(cfg.use_template)
        templ_on = (std > 0) & (is_protein > 0)
        if self.training:
            templ_used = templ_used and random.random() > 1 - cfg.train_use_template_ratio
            if templ_used:
                templ_on = templ_on & (np.random.rand(nc) > random.random() * (1 - cfg.train_template_mask_max_ratio))
        templ_on = templ_on & templ_used
        templ_pos = np.zeros((nc, 3), np.float32)
        for c in np.unique(asym).tolist():
            sel = (asym == c) & templ_on
            if sel.any():
                p = x_gt[beta_atom[sel]]
                templ_pos[sel] = (p - p.mean(0)) @ random_rotation(1)[0].T + np.random.randn(3) * REF_TRANS
        lookup = {(int(a), int(r)): k for k, (a, r) in enumerate(zip(asym, res_idx))}
        nxt = np.array([lookup.get((int(asym[k]), int(res_idx[k]) + 1), -1) for k in range(nc)])
        prv = np.array([lookup.get((int(asym[k]), int(res_idx[k]) - 1), -1) for k in range(nc)])
        nxt = np.where((nxt >= 0) & templ_on & templ_on[np.maximum(nxt, 0)], nxt, -1)
        prv = np.where((prv >= 0) & templ_on & templ_on[np.maximum(prv, 0)], prv, -1)
        used = np.array([is_pocket.sum() > 0, np.abs(key_res).sum() > 0, templ_on.any()], dtype=np.float32)
        conf_feat = np.concatenate([np.eye(32)[restype], np.stack([is_protein, is_ligand, short_poly], -1), is_pocket[:, None], key_res,
                                    np.stack([templ_on, nxt >= 0, prv >= 0], -1).astype(np.float32), np.repeat(used[None], nc, 0),
                                    np.stack([np.diff(a_off) / 16, np.diff(f_off) / 8, [float(x["graph"].has_ref) for x in comps]], -1)], -1)
        # the per-structure parts of the model's inputs: the flags of the atoms and fragments, the edges (every bond both ways) and their kinds
        e_src, e_dst = np.concatenate([bond_index[:, 0], bond_index[:, 1]]), np.concatenate([bond_index[:, 1], bond_index[:, 0]])
        cross_conf = (a2c[e_src] != a2c[e_dst]).astype(np.float32)
        intra_deg = np.bincount(e_dst, weights=1 - cross_conf, minlength=na)
        atom_feat = np.concatenate([atom_feat, np.stack([is_protein[a2c], is_ligand[a2c], is_pocket[a2c], frag_feat[a2f, 3], has3, intra_deg > 0], -1)], -1)
        frag_feat = np.concatenate([frag_feat, np.stack([is_protein[f2c], is_ligand[f2c], is_pocket[f2c]], -1)], -1)
        t = {
            "x_gt": x_gt, "atom_mask": np.ones(na, np.float32), "atom_to_frag": a2f, "atom_to_conf": a2c, "atom_feat": atom_feat.astype(np.float32),
            "v_ref": v_ref, "nbr3": nbr3, "has3": has3.astype(np.float32), "ref_f_nbr": ref_f_nbr, "ref_conf": ref_conf, "atom_rs": atom_rs,
            "ref_feat": np.concatenate([x["graph"].ref_feat for x in comps]),
            "frag_mask": np.ones(nf, np.float32), "frag_to_conf": f2c, "frag_feat": frag_feat.astype(np.float32), "frag_ref_offset": frag_offset,
            "rs_frag": np.array(rs_frag, np.int64), "rs_atom": np.array(rs_atom, np.int64), "rs_ref": np.array(rs_ref, np.float32).reshape(-1, 3),
            "rs_mask": np.ones(len(rs_frag), np.float32), "conf_has_ref": np.array([float(x["graph"].has_ref) for x in comps], np.float32),
            "bond_index": bond_index, "bond_feat": bond_feat, "bond_ref": bond_ref, "bond_mask": np.ones(len(bond_index), np.float32),
            "edge_src": e_src, "edge_dst": e_dst, "edge_feat": np.concatenate([bond_feat, bond_feat]), "edge_mask": np.ones(len(e_src), np.float32),
            "edge_cross_frag": (a2f[e_src] != a2f[e_dst]).astype(np.float32), "edge_cross_conf": cross_conf,
            "conf_mask": np.ones(nc, np.float32), "conf_feat": conf_feat.astype(np.float32), "restype": restype, "is_protein": is_protein,
            "is_ligand": is_ligand, "is_pocket": is_pocket, "key_res_feat": key_res, "residue_index": res_idx, "asym_id": asym, "entity_id": entity,
            "sym_id": sym, "conf_centre_atom": centre_atom, "conf_beta_atom": beta_atom,
            "templ_pos": templ_pos, "templ_on": templ_on.astype(np.float32), "templ_next": nxt, "templ_prev": prv,
        }
        t = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in t.items()}
        if self.training:
            self._pad(t)
        meta = SystemMeta(system_id=entry.name, ref_mol=None, ccds=[x["ccd"] for x in comps], conformer_sizes=np.diff(a_off).astype(np.int64),
                          residue_index=res_idx.copy(), asym_id=asym.astype(np.int32), conformer_is_ligand=[not x["protein"] for x in comps],
                          chain_ids=dict(asym_to_chain), atom_names=[n for x in comps for n in x["graph"].atom_names],
                          atom_elements=[e_ for x in comps for e_ in x["graph"].elements],
                          atom_to_conformer_atom=np.concatenate([x["graph"].atoms for x in comps]).astype(np.int64))
        return Sample(t, meta)

    def _pad(self, t) -> None:
        """every scale padded to its budget (the padding at the end; index 0 and mask 0)"""
        b = self.budgets()
        sizes = {"atoms": b["atoms"], "fragments": b["fragments"], "conformers": b["conformers"], "entries": b["entries"], "bonds": b["bonds"],
                 "edges": 2 * b["bonds"]}
        keys = {"atoms": ("x_gt", "atom_mask", "atom_to_frag", "atom_to_conf", "atom_feat", "v_ref", "nbr3", "has3", "ref_f_nbr", "ref_conf",
                          "atom_rs", "ref_feat"),
                "fragments": ("frag_mask", "frag_to_conf", "frag_feat", "frag_ref_offset"),
                "entries": ("rs_frag", "rs_atom", "rs_ref", "rs_mask"),
                "bonds": ("bond_index", "bond_feat", "bond_ref", "bond_mask"),
                "edges": ("edge_src", "edge_dst", "edge_feat", "edge_mask", "edge_cross_frag", "edge_cross_conf"),
                "conformers": ("conf_mask", "conf_has_ref", "conf_feat", "restype", "is_protein", "is_ligand", "is_pocket", "key_res_feat", "residue_index", "asym_id",
                               "entity_id", "sym_id", "conf_centre_atom", "conf_beta_atom", "templ_pos", "templ_on", "templ_next", "templ_prev")}
        for scale, names in keys.items():
            for k in names:
                v = t[k]
                pad = sizes[scale] - v.shape[0]
                if pad < 0:
                    raise ValueError(f"{k}: {v.shape[0]} rows over the budget {sizes[scale]} of the {scale}")
                if pad:
                    fill = -1 if k in ("templ_next", "templ_prev") else 0
                    t[k] = torch.cat([v, torch.full((pad, *v.shape[1:]), fill, dtype=v.dtype)])
