"""The encoder of Pomelo: the features of PhysDock.data.multiscale -> the scalar conditions of the three scales (atom_0e, atom_0o, frag_0e, frag_0o, conf_0e,
conf_0o) and the static geometry of their attentions, once per structure (shared by its noisy samples), in float32, without coordinates:

  AtomEmbedder       atom_0e = linear(atom_feat) -> rounds of message passing along the bonds;  atom_0o = v_ref * linear(atom_0e) (the hand of the reference)
  FragmentEmbedder   frag_0e = linear(frag_feat) + mean over the atoms of silu(linear(atom_0e)) -> message passing along the bonds between fragments;
                     frag_0o = linear(mean over the atoms of atom_0o)
  ConformerEmbedder  conf_0e, conf_0o: the same from the fragments, message passing along the bonds between conformers (the peptide bonds)
  geometry           per scale: the key mask (the padding), the RoPE angles (residue index, chain) and the chain / entity ids and codes of the conformers
                     (inherited by their fragments and atoms), the number of real rows

Every tensor has the leading batch dimension of the structures G.
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from PhysDock.data.multiscale import N_ATOM_FEAT, N_BOND_FEAT, N_CONF_FEAT, N_FRAG_FEAT
from PhysDock.pomelo.primitives.attention import relation_codes, rope_angles
from PhysDock.pomelo.primitives.irreps import Mult
from PhysDock.pomelo.primitives.scatter import gather, scatter_mean


class EdgeMessagePassing(nn.Module):
    """rounds of h_i += in_graph_i * down(silu(u) * g), (u, g) = up(rmsnorm(sum over the edges j -> i of sum_k e_k W_k h_j)): one linear map per edge feature
    (R-GCN) on the edge lists of the structures; down starts at 0 (a no-op at the start)"""

    def __init__(self, dim: int, n_edge: int, rounds: int) -> None:
        super().__init__()
        self.n_edge = n_edge
        self.rounds = nn.ModuleList([nn.ModuleDict({"edge": nn.Linear(dim, n_edge * dim, bias=False), "norm": nn.RMSNorm(dim, eps=1e-5),
                                                    "up": nn.Linear(dim, 2 * dim, bias=False), "down": nn.Linear(dim, dim, bias=False)})
                                     for _ in range(rounds)])
        for r in self.rounds:
            nn.init.zeros_(r["down"].weight)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, e: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """h [G, N, D], src / dst [G, E] (rows of h; every edge in both directions), e [G, E, K], valid [G, E] -> h"""
        g, n, d = h.shape
        off = torch.arange(g, device=h.device)[:, None] * n
        s, t = (src + off).reshape(-1), (dst + off).reshape(-1)
        w = (e * valid[..., None]).reshape(-1, self.n_edge)
        hf = h.reshape(g * n, d)
        in_graph = (torch.zeros(g * n, dtype=h.dtype, device=h.device).index_add(0, t, valid.reshape(-1).to(h.dtype)) > 0).to(h.dtype)[:, None]
        for r in self.rounds:
            m = (r["edge"](hf)[s].unflatten(-1, (self.n_edge, d)) * w[..., None]).sum(1)
            msg = torch.zeros_like(hf).index_add(0, t, m)
            u, gt = r["up"](r["norm"](msg)).chunk(2, -1)
            hf = hf + in_graph * r["down"](F.silu(u) * gt)
        return hf.reshape(g, n, d)


class AtomEmbedder(nn.Module):
    def __init__(self, c_a: Mult, rounds: int) -> None:
        super().__init__()
        self.linear_feat = nn.Linear(N_ATOM_FEAT, c_a["0e"], bias=False)
        self.message_passing = EdgeMessagePassing(c_a["0e"], N_BOND_FEAT, rounds)
        self.linear_0o = nn.Linear(c_a["0e"], c_a["0o"], bias=False)                                # times V_ref: 0e -> 0o (no bias)

    def forward(self, b) -> Dict[str, torch.Tensor]:
        am = b["atom_mask"][..., None]
        atom_0e = self.linear_feat(b["atom_feat"]) * am
        atom_0e = self.message_passing(atom_0e, b["edge_src"], b["edge_dst"], b["edge_feat"], b["edge_mask"]) * am
        return {"atom_0e": atom_0e, "atom_0o": b["v_ref"][..., None] * self.linear_0o(atom_0e)}


class CoarseEmbedder(nn.Module):
    """a coarse scale (fragments, conformers) from its features and the mean over its members of the finer scale; message passing along the bonds between
    its rows (the edges whose two atoms are in different rows)"""

    def __init__(self, n_feat: int, c_fine: Mult, c: Mult, rounds: int) -> None:
        super().__init__()
        self.linear_feat = nn.Linear(n_feat, c["0e"], bias=False)
        self.linear_pool_0e = nn.Linear(c_fine["0e"], c["0e"])
        self.linear_pool_0o = nn.Linear(c_fine["0o"], c["0o"], bias=False)
        self.message_passing = EdgeMessagePassing(c["0e"], N_BOND_FEAT, rounds)

    def forward(self, feat, fine_0e, fine_0o, member, fine_mask, mask, edge_src, edge_dst, b, cross):
        """member [G, N_fine]: the row of every fine row; edge_src / edge_dst [G, E] in the rows of this scale; cross [G, E]: the edges between two rows"""
        n = mask.shape[-1]
        x0e = (self.linear_feat(feat) + scatter_mean(F.silu(self.linear_pool_0e(fine_0e)), member, n, fine_mask)) * mask[..., None]
        x0e = self.message_passing(x0e, edge_src, edge_dst, b["edge_feat"], b["edge_mask"] * cross) * mask[..., None]
        return x0e, self.linear_pool_0o(scatter_mean(fine_0o, member, n, fine_mask))


def geometry(valid: torch.Tensor, angles: torch.Tensor, ids: torch.Tensor, codes: torch.Tensor) -> Dict[str, torch.Tensor]:
    """the static geometry of the attention of one scale (the padding at the end): key_mask [G, 1, 1, N] (the torch backend), the RoPE angles [G, N, F], the
    number of real rows n_valid [G] and the chain / entity ids [G, N, 2] (triton), the codes [G, N, 2 dim] (torch)"""
    return {"key_mask": valid[:, None, None, :], "angles": angles, "n_valid": valid.sum(-1).to(torch.int32), "ids": ids.to(torch.int32),
            "codes": codes * valid.to(codes.dtype)[..., None]}


class Encoder(nn.Module):
    """see the module docstring.

    Args:
        c_atom, c_frag, c_conf: channels of every kind of the atom / fragment / conformer streams (their scalar kinds are the conditions)
        rounds_atom, rounds_frag, rounds_conf: rounds of message passing along the bonds / between fragments / between conformers
        rope_res, rope_chain: RoPE frequencies of the residue index / of the chain index
        chain_codes: the size of the chain / entity codes of the torch attention (0: none)
    """

    def __init__(self, c_atom: Mult, c_frag: Mult, c_conf: Mult, rounds_atom: int = 2, rounds_frag: int = 2, rounds_conf: int = 1, rope_res: int = 9,
                 rope_chain: int = 3, chain_codes: int = 16) -> None:
        super().__init__()
        self.rope_res, self.rope_chain, self.chain_codes = rope_res, rope_chain, chain_codes
        self.atom = AtomEmbedder(c_atom, rounds_atom)
        self.frag = CoarseEmbedder(N_FRAG_FEAT, c_atom, c_frag, rounds_frag)
        self.conf = CoarseEmbedder(N_CONF_FEAT, c_frag, c_conf, rounds_conf)

    def forward(self, b: Dict[str, torch.Tensor]) -> Dict[str, object]:
        """b: the features [G, ...] (float32) -> the conditions (see the module docstring)"""
        a2f, f2c, a2c = b["atom_to_fragment"], b["fragment_to_conformer"], b["atom_to_conformer"]
        src, dst = b["edge_src"], b["edge_dst"]
        c = self.atom(b)
        frag_0e, frag_0o = self.frag(b["frag_feat"], c["atom_0e"], c["atom_0o"], a2f, b["atom_mask"], b["fragment_mask"], gather(a2f, src), gather(a2f, dst), b,
                                     b["edge_cross_frag"])
        conf_0e, conf_0o = self.conf(b["conf_feat"], frag_0e, frag_0o, f2c, b["fragment_mask"], b["token_mask"], gather(a2c, src), gather(a2c, dst), b,
                                     b["edge_cross_conf"])
        cm = b["token_mask"]
        angles = rope_angles(b["residue_index"], b["asym_id"], self.rope_res, self.rope_chain, cm.dtype)
        ids = torch.stack([b["asym_id"], b["entity_id"]], -1)
        codes = (torch.cat([relation_codes(b["asym_id"], cm, self.chain_codes), relation_codes(b["entity_id"], cm, self.chain_codes)], -1) if self.chain_codes
                 else cm.new_zeros(*cm.shape, 0))
        up = lambda x, idx: gather(x, idx)
        return {**c, "frag_0e": frag_0e, "frag_0o": frag_0o, "conf_0e": conf_0e, "conf_0o": conf_0o,
                "atom_geo": geometry(b["atom_mask"] > 0, up(angles, a2c), up(ids, a2c), up(codes, a2c)),
                "frag_geo": geometry(b["fragment_mask"] > 0, up(angles, f2c), up(ids, f2c), up(codes, f2c)),
                "conf_geo": geometry(cm > 0, angles, ids, codes)}
