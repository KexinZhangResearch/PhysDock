"""The encoder of Pomelo (ConditionEncoder): PhysDock's input features -> the conditions of the decoder, once per structure, shared by all noisy samples. No pair representation, no pair
features, no attention: as SimpleFold, everything is per atom and per token.

  atoms   scalars  0e = linear(ref_feat without the positions and the RDKit chirality tag);  0o = V_ref * linear(0e), V_ref the signed volume of the first three bonded
                   neighbours (by atom index) in the reference conformer
          vectors  the reference positions, centred on their conformer and on the bonded-neighbour mean: they enter the vector channels of the atoms in the decoder, rotated
                   into the frame of every noisy sample by the proper Kabsch rotation of their conformer (PhysDock.pomelo.primitives.alignment)
  tokens  scalars  0e = linear(target_feat) + linear(key_res_feat) + linear(the flags) + the mean over the atoms of silu(linear(atom 0e))
                   (PhysDock's TokenEmbedder.embed);  0o = linear(the mean over the atoms of the atom 0o)
          vectors  the template positions of the tokens (PhysDock's self-template: the pseudo-beta atom of x_gt, where templ_feat says the template is there; every chain
                   in a frame of its own, chain_template): they enter the vector channels of the tokens in the decoder, rotated into the frame of every noisy sample by the
                   Kabsch rotation of their chain
  flags    0 / 1 scalars of where an input is there (ATOM_FLAGS into the atom 0e, TOKEN_FLAGS into the token 0e): an absent vector (no template for a ligand
           token, no x - token centre for a one-atom token, no neighbour vectors / signed volume without bonded neighbours, no next / previous residue at a chain end)
           or scalar (no pocket, no key residues, no template in this structure) is a 0 that the network cannot tell from a measured 0 otherwise
  bond graph  the ligands (every component tokenised per atom): RWSE, the bonds of every edge feature (bond type, order, ring, conjugated, aromatic) into the atom 0e,
           then a few rounds of messages along the bonds (PhysDock.pomelo.primitives.relations)
  and what the attentions of the decoder need: the boolean key masks of the atoms and of the tokens [N, N] (the padding; the diagonal always kept), the RoPE angles (residue
  index, chain) of the tokens and of the atoms (by their token), the codes of the chain and the entity (the same chain / entity as
  columns of q and k), the pool matrix atoms -> tokens.

Padding: PhysDock pads the crop; a padded atom has atom_to_token 0 and atom_to_conformer 0, so every reduction goes through atom_mask / token_mask.
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from PhysDock.pomelo.primitives.attentions import rope_angles
from PhysDock.pomelo.primitives.geometry import pad_rows, signed_volume
from PhysDock.pomelo.primitives.irreps import Mult
from PhysDock.pomelo.primitives.relations import BondMessagePassing, bond_graph, chain_entity_codes, graph_features, n_graph_features
from PhysDock.utils.tensor_utils import group_random_augmentation

TEMPL_TRANS = 1.0                       # Angstrom: std of the random translation of every chain of the template (as the reference conformers)
REF_TRANS = 1.0                         # Angstrom: std of the random translation of every reference conformer
REF_SCALE = 0.25                        # Angstrom -> units of 4 Angstrom (the unit of the positions of the decoder; the template)
BOND_CUTOFF = 2.05                      # Angstrom: a covalent bond between heavy atoms in a reference conformer (C-Br 1.94; the shortest 1-3 distance is ~2.2)
POS, CHIRALITY = slice(0, 3), slice(158, 161)                                                      # the columns of ref_feat
USED = ["pocket_used", "key_res_used", "template_used"]                                              # of the structure: the input was given at all
TOKEN_FLAGS = ["is_protein", "is_ligand", "is_pocket", "templ_on", "has_next", "has_prev", "multi_atom_token"] + USED
ATOM_FLAGS = ["is_protein_atom", "is_ligand_atom", "is_pocket_atom", "templ_on", "multi_atom_token", "has_neighbour", "has_three_neighbours", "multi_atom_conformer"] + USED
N_ATOM_FLAGS, N_TOKEN_FLAGS = len(ATOM_FLAGS), len(TOKEN_FLAGS)


def atom_columns(ref_dim: int):
    """the columns of ref_feat used: all but the positions and the RDKit chirality tag"""
    return [i for i in range(ref_dim) if not (POS.start <= i < POS.stop or CHIRALITY.start <= i < CHIRALITY.stop)]


def chain_template(pos: torch.Tensor, chain: torch.Tensor, on: torch.Tensor, trans: float = TEMPL_TRANS) -> torch.Tensor:
    """the template of every chain on its own: pos [Nt, 3] (Angstrom), chain [Nt] (asym_id, < Nt), on [Nt] (the tokens with a template) -> every chain centred on its
    template tokens, rotated by a random rotation and shifted by N(0, trans^2) of its own [Nt, 3] (Angstrom, 0 where there is no template): the positions of the chains
    relative to each other are not in it (as PhysDock's template distogram, within the chains only)"""
    return group_random_augmentation(pos, chain, on, trans)


def neighbours(ref_pos: torch.Tensor, conformer: torch.Tensor, atom_mask: torch.Tensor):
    """the bonded neighbours of every atom in its reference conformer (real atoms of one conformer closer than BOND_CUTOFF): the first three by atom index idx [Na, 3] and
    has3 [Na] (the atom has three), the mean matrix [Na, Na] (rows of zeros without neighbours)"""
    real = atom_mask > 0
    n = ref_pos.shape[0]
    d2 = (ref_pos[:, None] - ref_pos[None]).square().sum(-1)                                        # (one fused kernel; torch.cdist took 9 ms at 2048 atoms)
    eye = torch.eye(n, dtype=torch.bool, device=ref_pos.device)
    bonded = (d2 < BOND_CUTOFF ** 2) & (conformer[:, None] == conformer[None]) & real[:, None] & real[None] & ~eye
    order = torch.arange(n, 0, -1, device=ref_pos.device, dtype=ref_pos.dtype)                      # larger for a smaller index
    top = (bonded.to(ref_pos.dtype) * order[None]).topk(3, dim=1)
    adj = bonded.to(ref_pos.dtype)
    return top.indices, (top.values > 0).all(1), adj / adj.sum(1, keepdim=True).clamp(min=1)


class ConditionEncoder(nn.Module):
    """PhysDock's input features -> the conditions of the decoder (see the module docstring), once per structure.

    Args:
        c_a, c_s: channels of every kind of the atom / token stream ({"0e", "0o", "1o", "1e"}: the scalar kinds are the conditions here)
        ref_dim, target_dim, key_res_dim: per-atom reference features, per-token target features, key-residue flags
        ligand_graph: the bond graph of the ligands as atom features (RWSE, the bonds of every edge feature; PhysDock.pomelo.primitives.relations)
        rwse_steps: RWSE: the return probabilities after 1 .. rwse_steps steps
        no_rounds_bond: rounds of the message passing along the bonds (0: none)
        rope_res, rope_chain: RoPE frequencies of the residue index / of the chain index
        chain_codes: size of the random orthonormal chain / entity codes (0: none)
        sigma_data_conformer: Angstrom: the scale of the reference conformers (the unit of the positions of the decoder)
        esm_dim: the width of the protein language model embeddings (b["esm_feat"] [Nt, esm_dim], the featuriser's esm_dir; 0 for a non-protein token): their
            LayerNorm (no affine) projected into the token 0e, the protein tokens only; 0: none
    """

    def __init__(self, c_a: Mult, c_s: Mult, ref_dim: int = 167, target_dim: int = 65, key_res_dim: int = 7, ligand_graph: bool = True, rwse_steps: int = 16,
                 no_rounds_bond: int = 2, rope_res: int = 9, rope_chain: int = 3, chain_codes: int = 16, sigma_data_conformer: float = 4.0,
                 esm_dim: int = 0) -> None:
        super().__init__()
        self.atom_columns = atom_columns(ref_dim)
        self.rwse_steps, self.rope_res, self.rope_chain, self.chain_codes = rwse_steps, rope_res, rope_chain, chain_codes
        self.sigma_data_conformer = sigma_data_conformer
        self.n_graph = n_graph_features(rwse_steps) if ligand_graph else 0
        self.linear_c = nn.Linear(len(self.atom_columns) + N_ATOM_FLAGS + self.n_graph, c_a["0e"], bias=False)   # ref_feat, the atom flags, the bond graph
        self.bond_mp = BondMessagePassing(c_a["0e"], no_rounds_bond) if ligand_graph and no_rounds_bond else None
        self.linear_v = nn.Linear(c_a["0e"], c_a["0o"], bias=False)                                   # times V_ref: 0e -> 0o (no bias)
        self.linear_a = nn.Linear(c_a["0e"], c_s["0e"])
        self.linear_ao = nn.Linear(c_a["0o"], c_s["0o"], bias=False)
        self.linear_target_feat, self.linear_key_res_feat = nn.Linear(target_dim, c_s["0e"], bias=False), nn.Linear(key_res_dim, c_s["0e"], bias=False)
        self.linear_flags_s = nn.Linear(N_TOKEN_FLAGS, c_s["0e"], bias=False)
        self.esm_dim = esm_dim
        self.linear_esm = nn.Linear(esm_dim, c_s["0e"], bias=False) if esm_dim else None

    @staticmethod
    def template(b, tm: torch.Tensor):
        """the template positions [Nt, 3] (units of 4 A) and where there are (PhysDock's self-template: templ_feat[i, i, 39], templ_mask): b["templ_pos"] if given, else the
        pseudo-beta atom of x_gt (the positions of PhysDock's template distogram); every chain centred, randomly rotated and shifted on its own (chain_template)"""
        dt = tm.dtype
        pos = b["templ_pos"] if "templ_pos" in b else b["x_gt"][b["token_to_pseudo_beta_atom"]]
        on = (torch.diagonal(b["templ_feat"][..., 39]) > 0) & (tm > 0) & (b["templ_mask"] > 0)
        return chain_template(pos, b["asym_id"], on).to(dt) * REF_SCALE, on

    @staticmethod
    def flags(b, am, tm, a2t, conf, onehot, has3, nbr_mean, templ_on, nxt, prv):
        """0 / 1 scalars of where the inputs are there (an absent vector or scalar is a 0 that the network cannot tell from a measured 0): atoms [Na, N_ATOM_FLAGS],
        tokens [Nt, N_TOKEN_FLAGS] (0 at the padding), in the order of ATOM_FLAGS / TOKEN_FLAGS"""
        dt = am.dtype
        nt = tm.shape[0]
        tok_multi = onehot.sum(1) > 1                                                                  # x - token centre exists (not for a ligand atom: its own token)
        conf_size = torch.zeros(nt, dtype=dt, device=am.device).index_add(0, conf, am)
        is_pocket = b["is_pocket"].to(dt) * tm
        used = torch.stack([is_pocket.sum() > 0, (b["key_res_feat"].to(dt) * tm[:, None]).abs().sum() > 0, (b["templ_mask"] > 0) & templ_on.any()]).to(dt)
        tok = torch.stack([b["is_protein"].to(dt) > 0, b["is_ligand"].to(dt) > 0, is_pocket > 0, templ_on, nxt.sum(1) > 0, prv.sum(1) > 0, tok_multi], -1).to(dt)
        atom = torch.cat([tok[a2t][:, [0, 1, 2, 3, 6]], torch.stack([nbr_mean.sum(1) > 0, has3, conf_size[conf] > 1], -1).to(dt)], -1)
        return (torch.cat([atom, used.expand(atom.shape[0], 3)], -1) * am[:, None],
                torch.cat([tok, used.expand(nt, 3)], -1) * tm[:, None])

    def forward(self, b: Dict[str, torch.Tensor]) -> Dict[str, object]:
        """b: the features of one (padded) structure -> the conditions of the decoder: the atom / token conditions a, s {0e, 0o}, the reference conformers, the
        template, the bond neighbours, the pool matrix and the static geometry of the atom / token attentions (atom_geo, token_geo)"""
        ref, conf, a2t = b["ref_pos"], b["atom_to_conformer"], b["atom_to_token"]
        dt = ref.dtype
        am, tm = b["atom_mask"].to(dt), b["token_mask"].to(dt)
        na, nt = am.shape[0], tm.shape[0]
        npad = na
        ref_p, conf_p, am_p, a2t_p = pad_rows(ref, npad), pad_rows(conf, npad), pad_rows(am, npad), pad_rows(a2t, npad)
        with torch.autocast(ref.device.type, enabled=False):                                         # the geometry in float32, under any autocast
            ref_p = ref_p.to(torch.promote_types(ref_p.dtype, torch.float32))
            ref_p = group_random_augmentation(ref_p, conf_p, am_p, REF_TRANS)                       # every conformer centred, randomly rotated and shifted on its own (Angstrom)
            idx, has3, nbr_mean = neighbours(ref_p, conf_p, am_p)
            v_ref = signed_volume(ref_p, idx, has3)
            ref_s = ref_p / self.sigma_data_conformer * am_p[:, None]                              # units of sigma_data_conformer (4 A: the unit of the decoder)
            ref_nbr = torch.where(nbr_mean.sum(1, keepdim=True) > 0, ref_s - nbr_mean @ ref_s, torch.zeros_like(ref_s))    # r - mean of the bonded neighbours (frame-free difference)
        onehot = F.one_hot(a2t_p, nt).T.to(dt) * am_p[None]                                            # [Nt, Na]: the real atoms of every token
        pool = onehot / onehot.sum(1, keepdim=True).clamp(min=1)
        templ_pos, templ_on = self.template(b, tm)
        res, chain = b["residue_index"], b["asym_id"]
        both = (chain[None] == chain[:, None]) & templ_on[None] & templ_on[:, None]
        nxt, prv = ((res[None] - res[:, None] == 1) & both).to(dt), ((res[None] - res[:, None] == -1) & both).to(dt)     # [i, j]: j is the next / previous residue of i
        flags_a, flags_s = self.flags(b, am_p, tm, a2t_p, conf_p, onehot, has3, nbr_mean, templ_on, nxt, prv)
        atom_in = [pad_rows(b["ref_feat"][:, self.atom_columns].to(dt), npad), flags_a]
        if self.n_graph:                                                                               # the bond graph (per token: a ligand token is one atom)
            adj, edges = bond_graph(b, tm)
            atom_in.append(graph_features(adj, edges, self.rwse_steps).to(dt)[a2t_p] * am_p[:, None])
        a0e = self.linear_c(torch.cat(atom_in, -1)) * am_p[:, None]
        if self.bond_mp is not None:                                                                   # messages along the bonds (the tokens in the graph only)
            h = pool @ a0e
            a0e = a0e + (self.bond_mp(h, edges) - h)[a2t_p] * am_p[:, None]
        a0o = v_ref[:, None] * self.linear_v(a0e)
        s0e = (self.linear_target_feat(b["target_feat"].to(dt)) + self.linear_key_res_feat(b["key_res_feat"].to(dt)) + self.linear_flags_s(flags_s)
               + pool @ F.silu(self.linear_a(a0e))) * tm[:, None]
        if self.linear_esm is not None:                                                                # the language model embeddings of the protein tokens
            if "esm_feat" not in b:
                raise KeyError("encoder.esm_dim is set but the batch has no esm_feat (features.esm_dir / val_features.esm_dir)")
            e = b["esm_feat"].to(dt)
            if e.shape[-1] != self.esm_dim:
                raise ValueError(f"esm_feat has {e.shape[-1]} channels, encoder.esm_dim is {self.esm_dim}")
            prot = (b["is_protein"].to(dt) > 0).to(dt) * tm
            s0e = s0e + self.linear_esm(F.layer_norm(e, (self.esm_dim,))) * prot[:, None]
        s0o = self.linear_ao(pool @ a0o)
        angles = rope_angles(res, chain, self.rope_res, self.rope_chain, dt)
        eye = torch.eye(nt, dtype=torch.bool, device=tm.device)
        codes = chain_entity_codes(b, tm, self.chain_codes).to(dt) if self.chain_codes else None
        ids = torch.stack([b["asym_id"], b["entity_id"]], -1).to(torch.int32)                      # [Nt, 2]: the triton attention (same chain / entity in the kernel)
        n_valid_a, n_valid_t = (am_p > 0).sum().to(torch.int32).reshape(1), (tm > 0).sum().to(torch.int32).reshape(1)   # the padding is at the end
        return {"a": {"0e": a0e, "0o": a0o}, "s": {"0e": s0e, "0o": s0o}, "v_ref": v_ref, "idx": idx, "has3": has3, "nbr_mean": nbr_mean, "pool": pool,
                "atom_to_token": a2t_p, "atom_to_conformer": conf_p, "atom_mask": am_p, "token_mask": tm, "n_atoms": na,
                "ref": ref_s, "ref_nbr": ref_nbr, "templ_pos": templ_pos, "templ_on": templ_on, "templ_chain": chain, "templ_next": nxt, "templ_prev": prv,
                "atom_geo": {"mask": (am_p > 0)[None].expand(na, na) | torch.eye(na, dtype=torch.bool, device=tm.device), "angles": angles[a2t_p],
                             "n_valid": n_valid_a, "ids": ids[a2t_p], **({"codes": codes[a2t_p] * am_p[:, None]} if codes is not None else {})},
                "token_geo": {"mask": (tm > 0)[None].expand(nt, nt) | eye, "angles": angles, "n_valid": n_valid_t, "ids": ids,
                              **({"codes": codes} if codes is not None else {})}}
