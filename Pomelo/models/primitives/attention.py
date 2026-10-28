"""The equivariant attention of the blocks, global over the rows of one scale (atoms, fragments or conformers):

    logit_ij = q_i . k_j / sqrt(D)         q . k over every kind (all even); RoPE (residue index, chain) on the even channels of q and k
             - w_h |x_i - x_j|^2           the positions of the noisy sample, w >= 0 per head
             + w'_h [same chain] + w''_h [same entity]

The weights are even, so every kind of value keeps its kind; the last polar value channel of every head carries the positions, and the direction message
squash(sum_j alpha_ij x_j - x_i) comes out of the same sum. One projection linear_qkvg: per kind q | k | v, the even channels also the output gates of every
kind. Backends: "triton" (Pomelo.models.kernels: the distance and chain / entity terms in the kernel) or an SDPA backend of BACKENDS (the terms as extra
columns of q and k: the reference).
"""
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from Pomelo.models.primitives.geometry import squash
from Pomelo.models.primitives.layers import EquivariantLinear, Irreps, gate, join

BACKENDS = {"efficient": [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], "math": [SDPBackend.MATH]}


class Geometry(NamedTuple):
    """the static geometry of the attention of one scale, per structure [B, ...]: key_mask [B, 1, 1, N], RoPE angles [B, N, F], n_valid [B] (the real rows, at
    the start), ids [B, N, 2] (chain, entity), codes [B, N, 2 dim] (the chain / entity codes of the torch backend)"""
    key_mask: torch.Tensor
    angles: torch.Tensor
    n_valid: torch.Tensor
    ids: torch.Tensor
    codes: torch.Tensor


def rope_angles(index: torch.Tensor, chain: torch.Tensor, n_res: int, n_chain: int, dtype) -> torch.Tensor:
    """[..., N, n_res + n_chain]: the residue index on n_res frequencies (base 1000), the chain on n_chain frequencies (base 10)"""
    f_res = 1000.0 ** (-torch.arange(n_res, dtype=dtype, device=index.device) / max(1, n_res))
    f_chain = 10.0 ** (-torch.arange(n_chain, dtype=dtype, device=index.device) / max(1, n_chain))
    return torch.cat([index.to(dtype)[..., None] * f_res, chain.to(dtype)[..., None] * f_chain], -1)


def apply_rope(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """x [S, N, H, d] (the even channels of q or k), angles [B, N, F]: the first 2 F channels rotated pairwise"""
    f = angles.shape[-1]
    c, s = torch.cos(angles)[:, :, None], torch.sin(angles)[:, :, None]
    a, b = x[..., 0:2 * f:2], x[..., 1:2 * f:2]
    return torch.cat([torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2), x[..., 2 * f:]], -1)


def relation_codes(ids: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """ids [B, N] (numbered 0 .. < N), mask [B, N] -> [B, N, dim]: per structure a random code per id, orthonormal for the first dim ids (the torch backend's
    [same id] = the dot product of the codes: exact up to dim ids), random unit vectors after; 0 at the padding"""
    b, n = ids.shape
    k = max(n, dim)
    q = torch.linalg.qr(torch.randn(b, dim, dim, dtype=torch.float32, device=ids.device))[0]
    table = torch.cat([q, F.normalize(torch.randn(b, k - dim, dim, device=ids.device), dim=-1)], 1)
    return torch.gather(table, 1, ids.clamp(0, k - 1)[..., None].expand(b, n, dim)) * mask[..., None]


def _head_norm(x: torch.Tensor, n_scalar: int, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """the q / k norm of every head [..., H, D] (its scalars, then its vector components): the scalars by their RMS, the vector components by theirs, then a
    learned scale per column"""
    s, v = x[..., :n_scalar], x[..., n_scalar:]
    rs = torch.rsqrt(s.square().mean(-1, keepdim=True) + eps)
    rv = torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)
    return torch.cat([s * rs, v * rv], -1) * weight


class EquivariantAttention(nn.Module):
    """see the module docstring.

    Args:
        irreps: the channels of the stream
        heads: the number of heads (a power of two for the triton backend)
        head: the channels of every kind in one head of q, k and v (v: the last polar channel the positions)
        rope_res, rope_chain: RoPE frequencies of the residue index / chain on the even channels of a head
        chain_codes: the size of the chain / entity codes of the torch backend (0: no chain / entity terms)
        direction_length: the direction messages squashed at this length
    """

    def __init__(self, irreps, heads: int, head, rope_res: int, rope_chain: int, chain_codes: int, direction_length: float) -> None:
        super().__init__()
        self.irreps, self.head, self.heads = Irreps.of(irreps), Irreps.of(head), heads
        h = self.head
        if h.polar < 2 or 2 * (rope_res + rope_chain) > h.even:
            raise ValueError(f"a head needs two polar channels (one of them the positions) and 2 (rope_res + rope_chain) <= its even channels: {h}")
        self.rope_res, self.rope_chain, self.direction_length = rope_res, rope_chain, direction_length
        hh = h * heads
        self.gates = hh.scalars + hh.vectors
        self.linear_qkvg = EquivariantLinear(self.irreps, Irreps(3 * hh.even + self.gates, 3 * hh.odd, 3 * hh.polar - heads, 3 * hh.axial))
        self.q_norm = nn.ParameterDict({k: nn.Parameter(torch.ones(getattr(h, k))) for k in ("even", "odd", "polar", "axial")})
        self.k_norm = nn.ParameterDict({k: nn.Parameter(torch.ones(getattr(h, k))) for k in ("even", "odd", "polar", "axial")})
        self.linear_out = EquivariantLinear(hh, self.irreps)
        self.code_weight = nn.Parameter(torch.zeros(heads, 2)) if chain_codes else None
        self.scale = h.dim ** -0.5
        self.backend = "math"

    def forward(self, s, v, pos: torch.Tensor, w: torch.Tensor, geo: Geometry):
        """s [S, N, ...], v [S, N, 3, ...] (normalised), pos [S, N, 3], w [S, H] >= 0 -> the update (s, v)"""
        e, o, p, a = self.linear_qkvg.kinds(s, v)
        hh = self.head * self.heads
        if self.backend == "triton" and pos.is_cuda:
            from Pomelo.models.kernels import out_unpack, pomelo_attention, qkv_pack
            dims = {"0e": self.head.even, "0o": self.head.odd, "1o": self.head.polar, "1e": self.head.axial}
            q, k, val = qkv_pack({"0e": e, "0o": o, "1o": p, "1e": a}, pos, geo.angles, {"0e": self.q_norm["even"], "0o": self.q_norm["odd"],
                                 "1o": self.q_norm["polar"], "1e": self.q_norm["axial"]}, {"0e": self.k_norm["even"], "0o": self.k_norm["odd"],
                                 "1o": self.k_norm["polar"], "1e": self.k_norm["axial"]}, self.heads, dims)
            codes = self.code_weight is not None
            out = pomelo_attention(q, k, val, geo.n_valid, self.scale, pos, w, geo.ids if codes else None, self.code_weight if codes else None)
            y = out_unpack(out, e[..., 3 * hh.even:], pos, self.heads, dims, self.direction_length)
            return self.linear_out(join(y["0e"], y["0o"]), join(y["1o"], y["1e"]))
        return self._sdpa(e, o, p, a, pos, w, geo)

    def _sdpa(self, e, o, p, a, pos, w, geo):
        H, h = self.heads, self.head
        S, N = pos.shape[:2]
        hh = h * H
        gates = torch.sigmoid(e[..., 3 * hh.even:]).split([hh.even, hh.odd, hh.polar, hh.axial], -1)
        qe, ke, ve = e[..., :3 * hh.even].split(hh.even, -1)
        qo, ko, vo = o.split(hh.odd, -1)
        qp, kp, vp = p.split([hh.polar, hh.polar, hh.polar - H], -1)
        qa, ka, va = a.split(hh.axial, -1)
        sc = lambda x: x.unflatten(-1, (H, -1))                                                      # [S, N, H, d]
        vec = lambda x: x.unflatten(-1, (H, -1)).transpose(-3, -2).flatten(-2)                      # [S, N, H, 3 d] (component-major)
        ns = h.scalars
        weight = lambda nw: torch.cat([nw["even"], nw["odd"], nw["polar"].repeat(3), nw["axial"].repeat(3)])
        rope = lambda x: torch.cat([apply_rope(x[..., :h.even], geo.angles), x[..., h.even:]], -1)            # (after the norm, as the kernel)
        q = rope(_head_norm(torch.cat([sc(qe), sc(qo), vec(qp), vec(qa)], -1), ns, weight(self.q_norm)))
        k = rope(_head_norm(torch.cat([sc(ke), sc(ko), vec(kp), vec(ka)], -1), ns, weight(self.k_norm)))
        vp_pos = torch.cat([vp.unflatten(-1, (H, -1)), pos.to(vp.dtype)[:, :, :, None, None].expand(S, N, 3, H, 1)], -1)       # [S, N, 3, H, dp]
        val = torch.cat([sc(ve), sc(vo), vp_pos.transpose(-3, -2).flatten(-2), vec(va)], -1)
        q, k, val = (x.transpose(1, 2) for x in (q, k, val))                                         # [S, H, N, D]
        ph = pos[:, None].expand(S, H, N, 3).to(q.dtype)
        wh = w.to(q.dtype)[:, :, None, None]
        q = torch.cat([q, ph, torch.ones_like(ph[..., :1])], -1)
        k = torch.cat([k, 2 * wh * ph / self.scale, -wh * ph.square().sum(-1, keepdim=True) / self.scale], -1)
        if self.code_weight is not None:
            c = geo.codes.to(q.dtype)[:, None].expand(S, H, N, geo.codes.shape[-1])
            cw = self.code_weight.repeat_interleave(c.shape[-1] // 2, dim=1).to(q.dtype)
            q, k = torch.cat([q, c], -1), torch.cat([k, c * (cw / self.scale)[None, :, None, :]], -1)
        pad = lambda t: F.pad(t, (0, -t.shape[-1] % 8))
        dv = val.shape[-1]
        with sdpa_kernel(BACKENDS[self.backend]):
            out = F.scaled_dot_product_attention(pad(q), pad(k), pad(val), attn_mask=geo.key_mask, scale=self.scale)[..., :dv].transpose(1, 2)
        oe, oo, op, oa = out.split([h.even, h.odd, 3 * h.polar, 3 * h.axial], -1)                   # [S, N, H, ...]
        op = op.unflatten(-1, (3, h.polar))                                                          # [S, N, H, 3, dp]
        direction = squash(op[..., -1] - pos[:, :, None].to(op.dtype), self.direction_length)      # [S, N, H, 3]
        op = torch.cat([op[..., :-1], direction[..., None]], -1)
        merge_v = lambda x: x.transpose(-3, -2).flatten(-2)                                          # [S, N, 3, H d]
        oa = oa.unflatten(-1, (3, h.axial))
        s_o = join(oe.flatten(-2) * gates[0], oo.flatten(-2) * gates[1] if h.odd else None)
        v_o = join(gate(merge_v(op), gates[2]), gate(merge_v(oa), gates[3]) if h.axial else None)
        return self.linear_out(s_o, v_o)
