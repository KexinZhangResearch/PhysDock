"""The encoder: the features -> the scalar conditions (0e, 0o) of the atoms, fragments and conformers and the geometry of their attentions, once per structure
(shared by its noisy samples), without coordinates.

  atoms       atom_0e = linear(atom_feat) -> message passing along the bonds;  atom_0o = v_ref * linear(atom_0e) (the hand of the reference conformer)
  fragments   frag_0e = linear(frag_feat) + mean over the atoms of silu(linear(atom_0e)) -> message passing along the bonds between fragments;
              frag_0o = linear(mean over the atoms of atom_0o)
  conformers  the same from the fragments, message passing along the bonds between conformers (the peptide bonds)
"""
import warnings
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from Pomelo.data.featurizer import N_ATOM_FEAT, N_BOND_FEAT, N_CONF_FEAT, N_FRAG_FEAT
from Pomelo.models.primitives import Geometry
from Pomelo.models.primitives.attention import relation_codes, rope_angles
from Pomelo.models.primitives.geometry import gather, scatter_mean


class Conditions(NamedTuple):
    """the encoder's output: the scalars of every scale [B, N, C] and the geometry of its attention"""
    atom_0e: torch.Tensor
    atom_0o: torch.Tensor
    frag_0e: torch.Tensor
    frag_0o: torch.Tensor
    conf_0e: torch.Tensor
    conf_0o: torch.Tensor
    atom_geo: Geometry
    frag_geo: Geometry
    conf_geo: Geometry


def csr(rows: torch.Tensor, cols: torch.Tensor, vals: torch.Tensor, n_rows: int, n_cols: int) -> torch.Tensor:
    """a CSR matrix from entries sorted by row"""
    counts = torch.bincount(rows, minlength=n_rows)
    crow = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
        return torch.sparse_csr_tensor(crow, cols, vals, (n_rows, n_cols))


class Incidence(NamedTuple):
    """the weighted incidence of the edges src -> dst (weights w [E, K]) of M rows: forward [M K, M] (row dst K + k, column src) and its transpose"""
    forward: torch.Tensor
    transpose: torch.Tensor


@torch.compiler.disable
def incidence(src: torch.Tensor, dst: torch.Tensor, w: torch.Tensor, m: int, dtype) -> Incidence:
    """the CSR incidence matrices of the nonzero weights (an edge has ~2 of its K features; the padding none: ~1 / 9 of the E K entries), once per message
    passing (a host synchronisation for their number: the encoder is eager)"""
    k = w.shape[-1]
    e, kk = torch.nonzero(w, as_tuple=True)
    vals = w[e, kk].to(dtype)
    rows = dst[e] * k + kk
    cols = src[e]
    by_row = rows.argsort()
    fwd = csr(rows[by_row], cols[by_row], vals[by_row], m * k, m)
    by_col = cols.argsort()
    bwd = csr(cols[by_col], rows[by_col], vals[by_col], m, m * k)
    return Incidence(fwd, bwd)


class Aggregate(torch.autograd.Function):
    """h [M, D] -> [M K, D]: the sum over the edges into every row of w_k h_src (one sparse matrix product; the gradient: the transpose)"""

    @staticmethod
    def forward(ctx, h, inc):
        ctx.inc = inc
        return torch.sparse.mm(inc.forward, h)

    @staticmethod
    def backward(ctx, g):
        return torch.sparse.mm(ctx.inc.transpose, g.contiguous()), None


@torch.compiler.disable
def aggregate(h: torch.Tensor, inc: Incidence) -> torch.Tensor:
    """[M, K D] (eager: torch.compile has no sparse kernels; no [E, K, D] tensor)"""
    m, d = h.shape
    return Aggregate.apply(h, inc).view(m, -1)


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
        inc = incidence(s, t, w, b * n, h.dtype)
        in_graph = (torch.zeros(b * n, device=h.device).index_add(0, t, edge_mask.reshape(-1).float()) > 0).to(h.dtype)[:, None]
        for r in self.rounds:
            # sum over the edges j -> i of sum_k w_k W_k h_j = sum_k W_k (sum over the edges of w_k h_j): the edges aggregated first, one matrix product after
            agg = aggregate(h, inc)
            weight = r["edge"].weight.view(self.n_edge, d, d).transpose(0, 1).reshape(d, self.n_edge * d)
            msg = F.linear(agg, weight)
            u, g = r["up"](r["norm"](msg)).chunk(2, -1)
            h = h + in_graph * r["down"](F.silu(u) * g)
        return h.reshape(b, n, d)


class AtomEmbedder(nn.Module):
    def __init__(self, c, rounds: int) -> None:
        super().__init__()
        self.linear = nn.Linear(N_ATOM_FEAT, c["0e"], bias=False)
        self.message_passing = MessagePassing(c["0e"], N_BOND_FEAT, rounds)
        self.linear_0o = nn.Linear(c["0e"], c["0o"], bias=False)                                 # times v_ref: 0e -> 0o (no bias)

    def forward(self, batch):
        m = batch["atom_mask"][..., None]
        x0e = self.linear(batch["atom_feat"]) * m
        x0e = self.message_passing(x0e, batch["edge_src"], batch["edge_dst"], batch["edge_feat"], batch["edge_mask"]) * m
        return x0e, batch["v_ref"][..., None] * self.linear_0o(x0e)


class CoarseEmbedder(nn.Module):
    """a coarser scale from its features and the mean over its members of the finer one"""

    def __init__(self, n_feat: int, c_fine, c, rounds: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_feat, c["0e"], bias=False)
        self.linear_pool_0e = nn.Linear(c_fine["0e"], c["0e"])
        self.linear_pool_0o = nn.Linear(c_fine["0o"], c["0o"], bias=False)
        self.message_passing = MessagePassing(c["0e"], N_BOND_FEAT, rounds)

    def forward(self, feat, mask, fine_0e, fine_0o, fine_mask, member, src, dst, batch, cross):
        """fine_0e, fine_0o [B, N_fine, C], member [B, N_fine] (the row of every fine row), src / dst [B, E] the edges in the rows of this scale, cross [B, E]:
        the edges between two rows"""
        n = mask.shape[-1]
        x0e = (self.linear(feat) + scatter_mean(F.silu(self.linear_pool_0e(fine_0e)), member, n, fine_mask)) * mask[..., None]
        x0e = self.message_passing(x0e, src, dst, batch["edge_feat"], batch["edge_mask"] * cross) * mask[..., None]
        return x0e, self.linear_pool_0o(scatter_mean(fine_0o, member, n, fine_mask))


def geometry(mask, angles, ids, codes) -> Geometry:
    valid = mask > 0
    return Geometry(valid[:, None, None, :], angles, valid.sum(-1).to(torch.int32), ids.to(torch.int32), codes * mask[..., None])


class Encoder(nn.Module):
    """see the module docstring.

    Args:
        c_atom, c_frag, c_conf: the channels of every kind of the three streams (their 0e and 0o channels are the conditions)
        rounds_atom, rounds_frag, rounds_conf: rounds of message passing along the bonds / between fragments / between conformers
        rope_res, rope_chain: RoPE frequencies of the residue index / chain
        chain_codes: the size of the chain / entity codes of the torch attention (0: none)
    """

    def __init__(self, c_atom, c_frag, c_conf, rounds_atom: int = 2, rounds_frag: int = 2, rounds_conf: int = 1, rope_res: int = 9, rope_chain: int = 3,
                 chain_codes: int = 16) -> None:
        super().__init__()
        self.rope_res = rope_res
        self.rope_chain = rope_chain
        self.chain_codes = chain_codes
        self.atom = AtomEmbedder(c_atom, rounds_atom)
        self.frag = CoarseEmbedder(N_FRAG_FEAT, c_atom, c_frag, rounds_frag)
        self.conf = CoarseEmbedder(N_CONF_FEAT, c_frag, c_conf, rounds_conf)

    def forward(self, batch) -> Conditions:
        a2f, f2c, a2c = batch["atom_to_frag"], batch["frag_to_conf"], batch["atom_to_conf"]
        src, dst = batch["edge_src"], batch["edge_dst"]
        atom_0e, atom_0o = self.atom(batch)
        frag_0e, frag_0o = self.frag(batch["frag_feat"], batch["frag_mask"], atom_0e, atom_0o, batch["atom_mask"], a2f, gather(a2f, src), gather(a2f, dst),
                                     batch, batch["edge_cross_frag"])
        conf_0e, conf_0o = self.conf(batch["conf_feat"], batch["conf_mask"], frag_0e, frag_0o, batch["frag_mask"], f2c, gather(a2c, src), gather(a2c, dst),
                                     batch, batch["edge_cross_conf"])
        cm = batch["conf_mask"]
        angles = rope_angles(batch["residue_index"], batch["asym_id"], self.rope_res, self.rope_chain, cm.dtype)
        ids = torch.stack([batch["asym_id"], batch["entity_id"]], -1)
        codes = (torch.cat([relation_codes(batch["asym_id"], cm, self.chain_codes), relation_codes(batch["entity_id"], cm, self.chain_codes)], -1)
                 if self.chain_codes else cm.new_zeros(*cm.shape, 0))
        on = lambda idx: (gather(angles, idx), gather(ids, idx), gather(codes, idx))
        return Conditions(atom_0e, atom_0o, frag_0e, frag_0o, conf_0e, conf_0o, geometry(batch["atom_mask"], *on(a2c)), geometry(batch["frag_mask"], *on(f2c)), geometry(cm, angles, ids, codes))
