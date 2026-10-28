"""The encoder: the features -> the scalar conditions of the atoms, fragments and conformers (even | odd) and the geometry of their attentions, once per structure
(shared by its noisy samples), without coordinates.

  atoms       even = linear(atom_feat) -> message passing along the bonds;  odd = v_ref * linear(even) (the hand of the reference conformer)
  fragments   even = linear(frag_feat) + mean over the atoms of silu(linear(atom even)) -> message passing along the bonds between fragments;
              odd = linear(mean over the atoms of the atom odd)
  conformers  the same from the fragments, message passing along the bonds between conformers (the peptide bonds)
"""
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from Pomelo.data.featurizer import N_ATOM_FEAT, N_BOND_FEAT, N_CONF_FEAT, N_FRAG_FEAT
from Pomelo.models.primitives import Geometry, Irreps
from Pomelo.models.primitives.attention import relation_codes, rope_angles
from Pomelo.models.primitives.geometry import gather, scatter_mean


class Conditions(NamedTuple):
    """the encoder's output: the scalars of every scale [B, N, even + odd] and the geometry of its attention"""
    atom: torch.Tensor
    frag: torch.Tensor
    conf: torch.Tensor
    atom_geo: Geometry
    frag_geo: Geometry
    conf_geo: Geometry


class MessagePassing(nn.Module):
    """rounds of h_i += in_graph_i * down(silu(u) * g), (u, g) = up(norm(sum over the edges j -> i of sum_k e_k W_k h_j)): one linear map per edge feature
    (R-GCN) on the edge lists of the structures; down starts at 0"""

    def __init__(self, dim: int, n_edge: int, rounds: int) -> None:
        super().__init__()
        self.n_edge = n_edge
        self.rounds = nn.ModuleList([nn.ModuleDict({"edge": nn.Linear(dim, n_edge * dim, bias=False), "norm": nn.RMSNorm(dim, eps=1e-5),
                                                    "up": nn.Linear(dim, 2 * dim, bias=False), "down": nn.Linear(dim, dim, bias=False)})
                                     for _ in range(rounds)])
        for r in self.rounds:
            nn.init.zeros_(r["down"].weight)

    def forward(self, h, src, dst, edge_feat, edge_mask):
        """h [B, N, D], src / dst [B, E] (rows of h), edge_feat [B, E, K], edge_mask [B, E] -> h"""
        b, n, d = h.shape
        off = torch.arange(b, device=h.device)[:, None] * n
        s, t = (src + off).reshape(-1), (dst + off).reshape(-1)
        w = (edge_feat * edge_mask[..., None]).reshape(-1, self.n_edge)
        h = h.reshape(b * n, d)
        in_graph = (torch.zeros(b * n, device=h.device).index_add(0, t, edge_mask.reshape(-1).float()) > 0).to(h.dtype)[:, None]
        for r in self.rounds:
            msg = torch.zeros_like(h).index_add(0, t, (r["edge"](h)[s].unflatten(-1, (self.n_edge, d)) * w[..., None]).sum(1))
            u, g = r["up"](r["norm"](msg)).chunk(2, -1)
            h = h + in_graph * r["down"](F.silu(u) * g)
        return h.reshape(b, n, d)


class AtomEmbedder(nn.Module):
    def __init__(self, c: Irreps, rounds: int) -> None:
        super().__init__()
        self.linear = nn.Linear(N_ATOM_FEAT, c.even, bias=False)
        self.message_passing = MessagePassing(c.even, N_BOND_FEAT, rounds)
        self.linear_odd = nn.Linear(c.even, c.odd, bias=False)                                   # times v_ref: even -> odd (no bias)

    def forward(self, batch):
        m = batch["atom_mask"][..., None]
        even = self.linear(batch["atom_feat"]) * m
        even = self.message_passing(even, batch["edge_src"], batch["edge_dst"], batch["edge_feat"], batch["edge_mask"]) * m
        return torch.cat([even, batch["v_ref"][..., None] * self.linear_odd(even)], -1)


class CoarseEmbedder(nn.Module):
    """a coarser scale from its features and the mean over its members of the finer one"""

    def __init__(self, n_feat: int, c_fine: Irreps, c: Irreps, rounds: int) -> None:
        super().__init__()
        self.c_fine = c_fine
        self.linear = nn.Linear(n_feat, c.even, bias=False)
        self.linear_pool = nn.Linear(c_fine.even, c.even)
        self.linear_pool_odd = nn.Linear(c_fine.odd, c.odd, bias=False)
        self.message_passing = MessagePassing(c.even, N_BOND_FEAT, rounds)

    def forward(self, feat, mask, fine, fine_mask, member, src, dst, batch, cross):
        """fine [B, N_fine, even + odd], member [B, N_fine] (the row of every fine row), src / dst [B, E] the edges in the rows of this scale, cross [B, E]: the
        edges between two rows"""
        n = mask.shape[-1]
        fe, fo = fine.split([self.c_fine.even, self.c_fine.odd], -1)
        even = (self.linear(feat) + scatter_mean(F.silu(self.linear_pool(fe)), member, n, fine_mask)) * mask[..., None]
        even = self.message_passing(even, src, dst, batch["edge_feat"], batch["edge_mask"] * cross) * mask[..., None]
        return torch.cat([even, self.linear_pool_odd(scatter_mean(fo, member, n, fine_mask))], -1)


def geometry(mask, angles, ids, codes) -> Geometry:
    valid = mask > 0
    return Geometry(valid[:, None, None, :], angles, valid.sum(-1).to(torch.int32), ids.to(torch.int32), codes * mask[..., None])


class Encoder(nn.Module):
    """see the module docstring.

    Args:
        c_atom, c_frag, c_conf: the channels of every kind of the three streams (their even and odd channels are the conditions)
        rounds_atom, rounds_frag, rounds_conf: rounds of message passing along the bonds / between fragments / between conformers
        rope_res, rope_chain: RoPE frequencies of the residue index / chain
        chain_codes: the size of the chain / entity codes of the torch attention (0: none)
    """

    def __init__(self, c_atom, c_frag, c_conf, rounds_atom: int = 2, rounds_frag: int = 2, rounds_conf: int = 1, rope_res: int = 9, rope_chain: int = 3,
                 chain_codes: int = 16) -> None:
        super().__init__()
        c_atom, c_frag, c_conf = Irreps.of(c_atom), Irreps.of(c_frag), Irreps.of(c_conf)
        self.rope_res, self.rope_chain, self.chain_codes = rope_res, rope_chain, chain_codes
        self.atom = AtomEmbedder(c_atom, rounds_atom)
        self.frag = CoarseEmbedder(N_FRAG_FEAT, c_atom, c_frag, rounds_frag)
        self.conf = CoarseEmbedder(N_CONF_FEAT, c_frag, c_conf, rounds_conf)

    def forward(self, batch) -> Conditions:
        a2f, f2c, a2c = batch["atom_to_frag"], batch["frag_to_conf"], batch["atom_to_conf"]
        src, dst = batch["edge_src"], batch["edge_dst"]
        atom = self.atom(batch)
        frag = self.frag(batch["frag_feat"], batch["frag_mask"], atom, batch["atom_mask"], a2f, gather(a2f, src), gather(a2f, dst), batch,
                         batch["edge_cross_frag"])
        conf = self.conf(batch["conf_feat"], batch["conf_mask"], frag, batch["frag_mask"], f2c, gather(a2c, src), gather(a2c, dst), batch,
                         batch["edge_cross_conf"])
        cm = batch["conf_mask"]
        angles = rope_angles(batch["residue_index"], batch["asym_id"], self.rope_res, self.rope_chain, cm.dtype)
        ids = torch.stack([batch["asym_id"], batch["entity_id"]], -1)
        codes = (torch.cat([relation_codes(batch["asym_id"], cm, self.chain_codes), relation_codes(batch["entity_id"], cm, self.chain_codes)], -1)
                 if self.chain_codes else cm.new_zeros(*cm.shape, 0))
        on = lambda idx: (gather(angles, idx), gather(ids, idx), gather(codes, idx))
        return Conditions(atom, frag, conf, geometry(batch["atom_mask"], *on(a2c)), geometry(batch["frag_mask"], *on(f2c)), geometry(cm, angles, ids, codes))
