"""The CCD as Pomelo needs it, on three nested scales (data/ccd_v2.pkl.gz, built by scripts/data/build_ccd.py).

conformer   one entry per component: its type, release status, formal charge, weight, formula, the parent of a modified residue, the InChIKey and the SMILES of
            its descriptor, the ideal reference coordinates of its heavy atoms (the model ones where the CCD has no ideal ones), and the offsets of its atoms and
            bonds in the flat tables below
atoms       every atom of the entry, hydrogens included (the mmCIF parser needs the names, the leaving atoms of the polymer links and the formal charges): the
            name and alt name (into a vocabulary), the element, the charge, the CCD stereo configuration and the leaving / backbone / terminal flags
fragments   the heavy atoms with the atom features the reference conformer is built from (aromaticity, heavy degree, hybridization, the number of hydrogens, the
            ring sizes, the CIP label perceived from the 3D coordinates), the rigid group (Pomelo.data_v2.rigid_groups) of every heavy atom, and the bonds with
            their order and the aromatic / ring / conjugated / stereo / metal / rotatable flags

Nothing is stored twice: `ref_feat` [n, 167], the dense bond matrix of a component and the RDKit molecule are built on demand (from the same values; the caches of
the library make the per-component cost a one-off). The rigid groups of the whole component are stored (the group of every atom): the fragment scale of the file.
For a partial set of present atoms only the degree test of the rotatable-bond rule is re-applied, the other half being stored per bond.
"""
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import numpy as np
from rdkit import Chem

from Pomelo.data_v2.rigid_groups import RigidGroups, degrees, rigid_groups, rigid_sets, rotatable

_REPO_ROOT = Path(__file__).resolve().parents[2]

REF_DIM = 167
N_ELEMENT = 128
N_DEGREE = 9
# (the placeholder of _chem_comp_atom.type_symbol X / UNK / the XD1 of ASX: four CCD entries, an all-zero element one-hot)
UNKNOWN_ELEMENT = 0
# (the stored degree is the perceived one, up to 10 at a metal centre; the feature clips it into the last of the N_DEGREE slots)
MAX_DEGREE = 15
# rdkit S .. SP3D2 (2 .. 8 of Chem.HybridizationType; 0 unspecified and 9 other: no slot)
N_HYBRIDIZATION = 7
N_VALENCE = 9
N_CHIRALITY = 3
RING_SIZES = range(3, 9)
# ref_feat offsets: positions 0-2, charge 3, element 4-131, aromatic 132, degree 133-141, hybridization 142-148, hydrogens 149-157, CCD chirality 158-160,
# ring of 3 .. 8 161-166
OFF_ELEMENT, OFF_AROMATIC, OFF_DEGREE, OFF_HYBRIDIZATION = 4, 132, 133, 142
OFF_VALENCE, OFF_CHIRALITY, OFF_RING = 149, 158, 161

# _chem_comp.pdbx_release_status
STATUS = ("REL", "OBS", "DEL")
# (the encoding of Pomelo.data.ccd: 0 R, 1 S, 2 N, the eye_3 slots)
CHIRALITY = {"R": 0, "S": 1, "N": 2}
CHIRALITY_NAMES = ("R", "S", "N")
BOND_STEREO = {"N": 0, "E": 1, "Z": 2}
BOND_STEREO_NAMES = ("N", "E", "Z")
# (the encoding of ref.cip: the CIP label rdkit perceived from the 3D coordinates)
CIP = (None, "R", "S", "r", "s")
# comp.flags
HAS_REF, HAS_IDEAL, HAS_SMILES, SMILES_OK, GRAPH_OK, STEREO_OK, KEY_OK, SANITIZE_OK = (
    1 << i for i in range(8))
# (the reference coordinates were swapped by REF_SWAPS, which build_ccd.py applies to the stored positions)
REF_SWAPPED = 1 << 8
# comp.check.flags
CH_REF_MISSING, CH_SANITIZE_FALLBACK, CH_AROMATIC_MISMATCH, CH_NO_DESCRIPTOR, CH_SMILES_PARSED, CH_SMILES_STEREO = (
    1 << i for i in range(6))
# atom.flags
LEAVING, BACKBONE, N_TERMINAL, C_TERMINAL = (1 << i for i in range(4))
# ref.flag
POS_OK, POS_MODEL, AROMATIC_CCD = 1, 2, 4
# (bit 2 of ref.flag: _chem_comp_atom.pdbx_aromatic_flag, which is not reliable; ref.arom is the perceived flag)
AROMATIC_CCD_SHIFT = 2
# bond.flags
B_AROMATIC, B_RING, B_CONJUGATED, B_METAL, B_ROTATABLE = (
    1 << i for i in range(5))
B_STEREO_SHIFT = 5                                      # 2 bits: 0 N, 1 E, 2 Z
# (_chem_comp_bond.pdbx_aromatic_flag, next to the perceived B_AROMATIC)
B_AROMATIC_CCD_SHIFT = 7
POLYMER_TYPES = ("PEPTIDE", "DNA", "RNA")
# the CCD ideal coordinates of ARG put NH1 trans to CD; in the PDB entries (the training targets) they are cis, and Pomelo has always swapped the two
REF_SWAPS = {"ARG": (("NH1", "NH2"),)}


def default_path() -> Path:
    """<repo>/data/ccd_v2.pkl.gz (or <repo>/params/...)."""
    for path in (_REPO_ROOT / "data" / "ccd_v2.pkl.gz", _REPO_ROOT / "params" / "ccd_v2.pkl.gz"):
        if path.is_file():
            return path
    raise FileNotFoundError(
        "ccd_v2.pkl.gz not found in <repo>/data or <repo>/params (scripts/data/build_ccd.py)")


def atom_name_chars(name: str) -> np.ndarray:
    """[4] uint8: the CCD atom name in a 4-character field (the ref_atom_name_chars of OpenFold's features)"""
    return np.frombuffer(name.ljust(4)[:4].encode("ascii"), dtype=np.uint8)


class Component:
    """One CCD entry as the mmCIF parser and the featuriser need it: every atom of the entry (hydrogens included) with its name, alt name, element, formal charge
    and leaving flag; the reference coordinates of all its heavy atoms (`pos` [n_heavy, 3], NaN where the CCD has none); the _chem_comp metadata."""

    __slots__ = ("id", "name", "type", "formula", "formula_weight", "one_letter", "charge", "status", "parent", "replaced_by", "smiles", "inchi_key", "flags",
                 "atom_names", "alt_names", "element", "atom_charge", "stereo", "atom_flags", "pos", "pos_flag", "heavy", "index_all", "_symbols")

    def __init__(self, lib: "CCDLibrary", k: int) -> None:
        d = lib.data
        c, a, r = d["comp"], d["atom"], d["ref"]
        i0, i1 = int(c["atom_off"][k]), int(c["atom_off"][k + 1])
        h0, h1 = int(c["ref_off"][k]), int(c["ref_off"][k + 1])
        names = d["vocab"]["atom_name"]
        self.id = d["ids"][k]
        self.name = c["name"][k]
        self.type = d["vocab"]["type"][int(c["type"][k])]
        self.formula = c["formula"][k]
        self.formula_weight = float(c["mw"][k])
        self.one_letter = chr(
            int(c["one_letter"][k])) if c["one_letter"][k] else ""
        self.charge = int(c["charge"][k])
        self.status = STATUS[int(c["status"][k])] if int(
            c["status"][k]) < len(STATUS) else "?"
        self.parent = d["ids"][int(c["parent"][k])
                               ] if c["parent"][k] >= 0 else None
        self.replaced_by = d["ids"][int(
            c["replaced_by"][k])] if c["replaced_by"][k] >= 0 else None
        self.smiles = c["smiles"][k]
        self.inchi_key = c["inchi_key"][k]
        self.flags = int(c["flags"][k])
        self.atom_names = tuple(names[int(x)] for x in a["name"][i0:i1])
        self.alt_names = tuple(names[int(x)] for x in a["alt"][i0:i1])
        self.element = np.array(a["element"][i0:i1], dtype=np.int64)
        self.atom_charge = np.array(a["charge"][i0:i1], dtype=np.int64)
        self.stereo = np.array(a["ster"][i0:i1], dtype=np.int64)
        self.atom_flags = np.array(a["flags"][i0:i1], dtype=np.int64)
        self.pos = np.array(r["pos"][h0:h1], dtype=np.float64)
        self.pos_flag = np.array(r["flag"][h0:h1], dtype=np.int64)
        self.heavy = self.element > 1
        self.index_all = {n: i for i, n in enumerate(self.atom_names)}
        self.index_all.update({n: i for i, n in enumerate(
            self.alt_names) if n not in self.index_all})
        self._symbols = None

    # ------------------------------------------------------------------ queries
    @property
    def symbols(self) -> tuple:
        """the element symbol of every atom ('X' for an unknown element)"""
        if self._symbols is None:
            from Pomelo.data.constants.periodic_table import PeriodicTable
            self._symbols = tuple(PeriodicTable[z - 1] if 0 < z <= len(
                PeriodicTable) else "X" for z in self.element.tolist())
        return self._symbols

    @property
    def n_atoms(self) -> int:
        return len(self.atom_names)

    @property
    def leaving(self) -> np.ndarray:
        """[n] bool: the atoms a polymer link removes from the residue (_chem_comp_atom.pdbx_leaving_atom_flag)"""
        return (self.atom_flags & LEAVING).astype(bool)

    @property
    def leaving_atoms(self) -> tuple:
        return tuple(n for n, l in zip(self.atom_names, self.leaving.tolist()) if l)

    @property
    def heavy_atoms(self) -> tuple:
        return tuple(n for n, h in zip(self.atom_names, self.heavy.tolist()) if h)

    def index(self, name: str) -> Optional[int]:
        """the index of an atom name (or alt name) in the CCD atom order"""
        return self.index_all.get(name)


class CCDConformer:
    """The reference conformer of one component: its heavy atoms in CCD order, with the atom features (`ref_feat` [n, 167]) and its rigid groups."""

    def __init__(self, lib: "CCDLibrary", k: int, component: Component) -> None:
        self.lib = lib
        self.k = k
        self.component = component
        d = lib.data
        self._comp = d["comp"]
        self._atom = d["atom"]
        self._ref = d["ref"]
        self._bond = d["bond"]
        self._frag = d["frag"]
        self._rs = d["rs"]
        self._r = slice(int(self._comp["ref_off"][k]), int(
            self._comp["ref_off"][k + 1]))
        self._b = slice(int(self._comp["bond_off"][k]), int(
            self._comp["bond_off"][k + 1]))
        self._g = slice(int(self._comp["frag_off"][k]), int(
            self._comp["frag_off"][k + 1]))
        self.num_atoms = int(self._comp["n_atom"][k])
        self.n_fragments = int(self._comp["n_group"][k])
        # the index of every heavy atom in the CCD atom order
        self.atoms = np.flatnonzero(component.heavy)
        self.atom_names = tuple(
            component.atom_names[i] for i in self.atoms.tolist())
        # (the 0-based element index of Pomelo.data.ccd)
        self.elements = np.array(
            self._ref["element"][self._r], dtype=np.int64) - 1
        # (the formal charges live on the atom scale: the hydrogens have none)
        self.charge = np.array(
            component.atom_charge[component.heavy], dtype=np.int64)
        # (the CCD chirality flag of the heavy atoms, as Pomelo.data.ccd's ref_chirality)
        self.stereo = np.array(
            component.stereo[component.heavy], dtype=np.int64)
        self._index = {name: i for i, name in enumerate(self.atom_names)}
        self._ref_feat = None
        self._bonds = None

    # ------------------------------------------------------------------ atoms
    def index(self, atom_name: str) -> Optional[int]:
        return self._index.get(atom_name)

    @property
    def raw_pos(self) -> np.ndarray:
        """[n, 3] float32: the reference coordinates as stored (the ideal ones, uncentred)"""
        return np.array(self._ref["pos"][self._r], dtype=np.float32)

    @property
    def ref_pos(self) -> np.ndarray:
        """[n, 3] float32: the reference coordinates centred on their mean (the positions of ref_feat)"""
        pos = self.raw_pos
        return pos - pos.mean(axis=0, keepdims=True) if len(pos) else pos

    @property
    def ref_feat(self) -> np.ndarray:
        """[n, 167] float32: the CCD reference features (positions, charge, element, aromatic, degree, hybridization, hydrogens, CCD chirality, rings)"""
        if self._ref_feat is None:
            self._ref_feat = self._build_ref_feat()
        return self._ref_feat

    def _build_ref_feat(self) -> np.ndarray:
        r = self._ref
        s = self._r
        n = self.num_atoms
        out = np.zeros((n, REF_DIM), dtype=np.float32)
        out[:, :3] = self.ref_pos
        out[:, 3] = self.charge
        row = np.arange(n)
        # Z = 0 (the placeholder of a dummy atom) has no column: the row stays all-zero instead of landing in the slot of hydrogen
        element = r["element"][s].astype(np.int64)
        known_z = (element >= 1) & (element <= N_ELEMENT)
        out[row[known_z], OFF_ELEMENT + element[known_z] - 1] = 1
        out[:, OFF_AROMATIC] = r["arom"][s]
        out[row, OFF_DEGREE + np.minimum(r["degree"][s], N_DEGREE - 1)] = 1
        hyb = r["hyb"][s].astype(np.int64)
        # (0 unspecified and 1 S: no slot)
        known = (hyb >= 2) & (hyb < 2 + N_HYBRIDIZATION)
        # the old file stored `ref_hybridization` = rdkit hybridization - 1 and the feature indexed eye_7 with it, so the slot is one below the enum here too
        # (SP3D2 is the only value that would reach slot 7: clipped into 6, the last slot, as the degree is clipped)
        out[row[known], OFF_HYBRIDIZATION +
            np.minimum(hyb[known] - 1, N_HYBRIDIZATION - 1)] = 1
        # `nh` is the hydrogens of the atom, the explicit ones of the CCD included: it is the valence the old file lost whenever the entry listed its H as atoms
        out[row, OFF_VALENCE + np.minimum(r["nh"][s], N_VALENCE - 1)] = 1
        out[row, OFF_CHIRALITY + np.minimum(self.stereo, N_CHIRALITY - 1)] = 1
        ring = r["ring"][s].astype(np.int64)
        for b in range(len(RING_SIZES)):
            out[:, OFF_RING + b] = (ring >> b) & 1
        return out

    # ------------------------------------------------------------------ bonds
    @property
    def bond_index(self) -> np.ndarray:
        """[n_bonds, 2] int64: the two heavy atoms of every bond"""
        return np.stack([self._bond["i"][self._b], self._bond["j"][self._b]], axis=-1).astype(np.int64)

    @property
    def bond_order(self) -> np.ndarray:
        """[n_bonds] int64: 1 single, 2 double, 3 triple, 4 aromatic"""
        return np.array(self._bond["order"][self._b], dtype=np.int64)

    @property
    def bond_flags(self) -> np.ndarray:
        return np.array(self._bond["flags"][self._b], dtype=np.int64)

    @property
    def bonds(self) -> np.ndarray:
        """[n, n] float32: 1 where two heavy atoms are bonded (the token_bonds matrix of Pomelo.data.ccd)"""
        if self._bonds is None:
            out = np.zeros((self.num_atoms, self.num_atoms), dtype=np.float32)
            if self.num_atoms:
                i, j = self.bond_index.T
                out[i, j] = out[j, i] = 1
            self._bonds = out
        return self._bonds

    # ------------------------------------------------------------------ fragments
    # the fragment scale as stored: the rigid sets of the whole component and their coordinates in the frame of the rigid set (the loader only rotates and
    # shifts them), the offset of the centre of the group members, the size of the group, of the rigid set and the number of its bonds to other groups
    @property
    def frag_offset(self) -> np.ndarray:
        """[n_frag, 3] float32: the centre of the atoms of a group minus the centre of its rigid set, in the reference frame"""
        return np.array(self._frag["offset"][self._g], dtype=np.float32).reshape(-1, 3)

    @property
    def frag_size(self) -> np.ndarray:
        """[n_frag] int64: the number of atoms of every group"""
        return np.array(self._frag["size"][self._g], dtype=np.int64)

    @property
    def frag_n_entry(self) -> np.ndarray:
        """[n_frag] int64: the number of atoms of the rigid set of every group (its members and the far atom of every cut bond of it)"""
        return np.array(self._frag["n_entry"][self._g], dtype=np.int64)

    @property
    def frag_n_cut(self) -> np.ndarray:
        """[n_frag] int64: the bonds between the atoms of the group and the atoms of another group"""
        return np.array(self._frag["n_cut"][self._g], dtype=np.int64)

    @property
    def _rs_rows(self) -> slice:
        """the rows of the `rs` table of this component (the file holds the rigid sets of every component in one table)"""
        off = self._frag["entry_off"][self._g]
        if not len(off):
            return slice(0, 0)
        return slice(int(off[0]), int(off[-1]) + int(self._frag["n_entry"][self._g.stop - 1]))

    @property
    def frag_entry_off(self) -> np.ndarray:
        """[n_frag + 1] int64: the rows of the rigid set of every group, into `rs_coor` / `rs_member` / `rigid_sets` (0 .. n_entry)"""
        off = np.array(self._frag["entry_off"][self._g], dtype=np.int64)
        if not len(off):
            return np.zeros(1, dtype=np.int64)
        return np.concatenate([off, [self._rs_rows.stop]]) - self._rs_rows.start

    @property
    def rigid_sets(self) -> list:
        """the atoms of the rigid set of every group, as the heavy-atom indices of the component (CCD order), sorted"""
        off = self.frag_entry_off
        atoms = self._rs["atom"][self._rs_rows]
        return [np.array(atoms[off[j]:off[j + 1]], dtype=np.int64) for j in range(len(off) - 1)]

    @property
    def rs_coor(self) -> np.ndarray:
        """[n_entry, 3] float32: the reference coordinates of every rigid-set row in the frame of its rigid set (the loader rotates and shifts them)"""
        return np.array(self._rs["coor"][self._rs_rows], dtype=np.float32).reshape(-1, 3)

    @property
    def rs_member(self) -> np.ndarray:
        """[n_entry] bool: the row is an atom of the group (not the far atom of a cut bond)"""
        return np.array(self._rs["member"][self._rs_rows], dtype=bool)

    def rigid_groups(self, mask: np.ndarray = None) -> RigidGroups:
        """The groups and rigid sets for a set of present atoms [n] (None: all). The stored group of every atom for the whole component, and the cut bonds whose
        two atoms have heavy degree >= 2 in the mask (the only half of the rotatable-bond rule that depends on the mask)"""
        present = np.ones(self.num_atoms, dtype=bool) if mask is None else np.asarray(
            mask, dtype=bool)
        i, j = self.bond_index.T
        eligible = (self.bond_flags & B_ROTATABLE).astype(bool)
        if present.all():
            group = np.array(self._ref["group"][self._r], dtype=np.int64)
            cut = eligible & (self._ref["degree"][self._r] >= 2)[
                i] & (self._ref["degree"][self._r] >= 2)[j]
            return RigidGroups(group=group, rigid_sets=self.rigid_sets,          # (the stored partition, not the same graph walked again)
                               cut=[(int(a), int(b)) for a, b in zip(i[cut].tolist(), j[cut].tolist())])
        cut = rotatable(eligible, i, j, degrees(
            self.num_atoms, i, j, present)) & present[i] & present[j]
        both = present[i] & present[j]
        return rigid_groups(self.num_atoms, i[cut], j[cut], i[both], j[both], present)

    # ------------------------------------------------------------------ rdkit
    def mol(self) -> Optional[Chem.Mol]:
        """The component as an RDKit molecule (its heavy atoms, the CCD hydrogens as explicit H counts) or None if RDKit cannot build it"""
        return self.lib.ref_mol(self.lib.data["ids"][self.k])

    def __len__(self) -> int:
        return self.num_atoms

    def __repr__(self) -> str:
        return f"CCDConformer({self.lib.data['ids'][self.k]!r}, atoms={self.num_atoms}, fragments={self.n_fragments})"


class CCDLibrary:
    """data/ccd_v2.pkl.gz (its path, the loaded dict, or a library) with caches of the Component, CCDConformer and RDKit molecule of a component.

    Args:
        source: the path of ccd_v2.pkl.gz, a loaded dict, or None (data/ccd_v2.pkl.gz)
        cache_size: the number of components whose conformer and molecule are kept
    """

    def __init__(self, source=None, cache_size: int = 1024) -> None:
        if source is None:
            source = default_path()
        self.path = None if isinstance(source, dict) else str(source)
        if isinstance(source, dict):
            self.data = source
        else:
            from Pomelo.utils.io import load_pkl
            self.data = load_pkl(self.path)
        if not isinstance(self.data, dict) or self.data.get("format") != "ccd_v2":
            raise ValueError(
                f"{self.path or 'the source'}: not a ccd_v2 file (scripts/data/build_ccd.py)")
        if int(self.data.get("version", 0)) < 3:
            raise ValueError(
                f"{self.path or 'the source'}: ccd_v2 version {self.data.get('version')} has no fragment scale (rebuild it: scripts/data/build_ccd.py)")
        self.cache_size = cache_size
        self._components = OrderedDict()
        self._conformers = OrderedDict()
        self._mols = OrderedDict()
        self._groups = OrderedDict()

    # ------------------------------------------------------------------ the file
    @property
    def ids(self) -> list:
        return self.data["ids"]

    @property
    def index(self) -> dict:
        return self.data["index"]

    def __contains__(self, ccd) -> bool:
        return ccd in self.data["index"]

    def __len__(self) -> int:
        return len(self.data["ids"])

    def _k(self, ccd: str) -> int:
        k = self.data["index"].get(ccd)
        if k is None:
            raise KeyError(
                f"component {ccd!r} is not in the CCD library {self.path or ''}")
        return k

    @staticmethod
    def _cache(cache: OrderedDict, key, build, size: int = 1024):
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        value = build()
        if value is not None:
            cache[key] = value
            while len(cache) > size:
                cache.popitem(last=False)
        return value

    # ------------------------------------------------------------------ conformer scale
    def component(self, ccd: str) -> Component:
        """the entry of a component: every atom of the CCD entry, the metadata, the leaving atoms"""
        return self._cache(self._components, ccd, lambda: Component(self, self._k(ccd)), self.cache_size)

    def conformer(self, ccd: str) -> CCDConformer:
        """the reference conformer of a component: heavy atoms, ref_feat, rigid groups"""
        k = self._k(ccd)
        return self._cache(self._conformers, ccd, lambda: CCDConformer(self, k, self.component(ccd)), self.cache_size)

    def n_atoms(self, ccd: str) -> int:
        return int(self.data["comp"]["n_atom"][self._k(ccd)])

    def rigid_groups(self, ccd: str, mask: np.ndarray = None) -> RigidGroups:
        """the rigid groups of a component for a set of present heavy atoms (None: all)"""
        key = (ccd, None if mask is None else np.asarray(
            mask, dtype=bool).tobytes())
        return self._cache(self._groups, key, lambda: self.conformer(ccd).rigid_groups(mask), self.cache_size)

    # ------------------------------------------------------------------ metadata, mmCIF parsing
    def type(self, ccd: str) -> str:
        return self.data["vocab"]["type"][int(self.data["comp"]["type"][self._k(ccd)])]

    def is_polymer(self, ccd: str) -> bool:
        """a peptide / DNA / RNA linking component (_chem_comp.type)"""
        kind = self.type(ccd).upper()
        return any(x in kind for x in POLYMER_TYPES)

    def is_obsolete(self, ccd: str) -> bool:
        return int(self.data["comp"]["status"][self._k(ccd)]) != 0

    def parent(self, ccd: str) -> Optional[str]:
        """the parent component of a modified residue (mon_nstd_parent_comp_id)"""
        k = self._k(ccd)
        return self.data["ids"][int(self.data["comp"]["parent"][k])] if self.data["comp"]["parent"][k] >= 0 else None

    def replaced_by(self, ccd: str) -> Optional[str]:
        """the component that replaces an obsolete one (pdbx_replaced_by)"""
        k = self._k(ccd)
        return self.data["ids"][int(self.data["comp"]["replaced_by"][k])] if self.data["comp"]["replaced_by"][k] >= 0 else None

    def metadata(self, ccd: str) -> dict:
        """the _chem_comp row of a component and its leaving atoms"""
        c = self.component(ccd)
        return {"id": c.id, "name": c.name, "type": c.type, "formula": c.formula, "formula_weight": c.formula_weight, "charge": c.charge,
                "one_letter_code": c.one_letter, "status": c.status, "parent": c.parent, "replaced_by": c.replaced_by, "smiles": c.smiles,
                "inchi_key": c.inchi_key, "flags": c.flags, "n_atoms": c.n_atoms, "n_heavy": len(c.heavy_atoms), "leaving_atoms": c.leaving_atoms}

    def entry(self, ccd: str) -> dict:
        """the entry in the field names of Pomelo.data.ccd (compatibility for the analysis scripts; the pair features of PhysDock are not built)"""
        conf = self.conformer(ccd)
        component = self.component(ccd)
        r, s = self.data["ref"], conf._r
        out = {"ref_pos": np.array(r["pos"][s], dtype=np.float32), "ref_charge": conf.charge.astype(np.float32),
               "ref_element": np.array(r["element"][s], dtype=np.int8) - 1, "ref_is_aromatic": np.array(r["arom"][s], dtype=np.float32),
               "ref_degree": np.array(r["degree"][s], dtype=np.int64), "ref_hybridization": np.array(r["hyb"][s], dtype=np.int64) - 1,
               "ref_implicit_valence": np.array(r["nh"][s], dtype=np.int64), "ref_chirality": conf.stereo,
               "ref_atom_name_chars": list(conf.atom_names), "ref_mask_in_polymer": (~component.leaving[component.heavy]).astype(np.int64),
               "token_bonds": conf.bonds, "bond_type": self._bond_matrix(conf, "order"), "bond_is_aromatic": self._bond_matrix(conf, B_AROMATIC),
               "bond_in_ring": self._bond_matrix(conf, B_RING), "bond_is_conjugated": self._bond_matrix(conf, B_CONJUGATED), "ref_mol": self.ref_mol(ccd)}
        for k in RING_SIZES:
            out[f"ref_in_ring_of_{k}"] = (
                (np.array(r["ring"][s], dtype=np.int64) >> (k - 3)) & 1).astype(np.float32)
        return out

    @staticmethod
    def _bond_matrix(conf: CCDConformer, bit) -> np.ndarray:
        """[n, n] float32: the bond order, or 1 where the flag bit is set"""
        out = np.zeros((conf.num_atoms, conf.num_atoms), dtype=np.float32)
        if not conf.num_atoms:
            return out
        i, j = conf.bond_index.T
        if isinstance(bit, str):
            out[i, j] = out[j, i] = conf.bond_order
        else:
            out[i, j] = out[j, i] = (
                (conf.bond_flags & bit) > 0).astype(np.int64)
        return out

    # ------------------------------------------------------------------ rdkit
    def _build_mol(self, ccd: str) -> Optional[Chem.Mol]:
        """The heavy atoms of a component as an RDKit molecule: the bond orders and aromatic flags, the formal charges, the CCD hydrogens as explicit H counts.
        The stored hybridization, ring sizes and conjugation are already the sanitized ones; this molecule is what the callers that walk an RDKit graph use."""
        conf = self.conformer(ccd)
        if not conf.num_atoms:
            return None
        r, s = self.data["ref"], conf._r
        rw = Chem.RWMol()
        for z, q, nh in zip(r["element"][s].tolist(), conf.charge.tolist(), r["nh"][s].tolist()):
            atom = Chem.Atom(int(z))
            atom.SetFormalCharge(int(q))
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(int(nh))
            rw.AddAtom(atom)
        for atom, flag in zip(rw.GetAtoms(), (np.array(r["arom"][s]) == 1).tolist()):
            atom.SetIsAromatic(bool(flag))
        for (i, j), order, flag in zip(conf.bond_index.tolist(), conf.bond_order.tolist(), conf.bond_flags.tolist()):
            rw.AddBond(int(i), int(j), {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE,
                                        4: Chem.BondType.AROMATIC}.get(int(order), Chem.BondType.SINGLE))
            if int(flag) & B_AROMATIC:
                rw.GetBondBetweenAtoms(int(i), int(j)).SetIsAromatic(True)
        mol = rw.GetMol()
        for flags in (Chem.SanitizeFlags.SANITIZE_ALL, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE):
            try:
                Chem.SanitizeMol(mol, sanitizeOps=flags)
                break
            except Exception:                                     # noqa: BLE001 (a CCD entry RDKit rejects: the stored features are still used)
                continue
        return mol

    def ref_mol(self, ccd: str) -> Optional[Chem.Mol]:
        """a copy of the RDKit molecule of a component (the CCD heavy atoms in order) or None"""
        mol = self._cache(
            self._mols, ccd, lambda: self._build_mol(ccd), self.cache_size)
        return Chem.Mol(mol) if mol is not None else None
