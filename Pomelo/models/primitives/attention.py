"""The equivariant attention of the blocks, global over the rows of one scale (atoms, fragments or conformers):

    logit_ij = q_i . k_j / sqrt(D)         q . k over the four kinds (all even); RoPE (residue index, chain) on the 0e channels of q and k
             - w_h |x_i - x_j|^2           the positions of the noisy sample, w >= 0 per head
             + w'_h [same chain] + w''_h [same entity]

The weights are even, so every kind of value keeps its kind; the last 1o value channel of every head carries the positions, and the direction message
squash(sum_j alpha_ij x_j - x_i) comes out of the same sum. One projection linear_qkvg: per kind q | k | v, the 0e channels also the output gates of every
kind. Backends: "triton" (Pomelo.models.kernels: the distance and chain / entity terms in the kernel) or an SDPA backend of BACKENDS (the terms as extra
columns of q and k: the reference).
"""
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from Pomelo.models.primitives.geometry import squash
from Pomelo.models.primitives.layers import EquivariantLinear, EquivariantRMSNorm, gate

BACKENDS = {"efficient": [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], "math": [SDPBackend.MATH]}


class Geometry(NamedTuple):
    """the static geometry of the attention of one scale, per structure [B, ...]: key_mask [B, 1, 1, N], RoPE angles [B, N, F], n_valid [B] (the real rows, at
    the start), ids [B, N, 2] (chain, entity), codes [B, N, 2 dim] (the chain / entity codes of the SDPA backend)"""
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
    """x [S, N, H, d] (the 0e channels of q or k), angles [B, N, F]: the first 2 F channels rotated pairwise"""
    f = angles.shape[-1]
    c, s = torch.cos(angles)[:, :, None], torch.sin(angles)[:, :, None]
    a, b = x[..., 0:2 * f:2], x[..., 1:2 * f:2]
    return torch.cat([torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2), x[..., 2 * f:]], -1)


def relation_codes(ids: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """ids [B, N] (numbered 0 .. < N), mask [B, N] -> [B, N, dim]: per structure a random code per id, orthonormal for the first dim ids (the rows of a
    randomly permuted identity with random signs: the SDPA backend's [same id] = the dot product of the codes, exact up to dim ids; no QR), random unit vectors
    after; 0 at the padding"""
    b, n = ids.shape
    k = max(n, dim)
    perm = torch.rand(b, dim, device=ids.device).argsort(-1)
    sign = torch.where(torch.rand(b, dim, 1, device=ids.device) < 0.5, -1.0, 1.0)
    basis = F.one_hot(perm, dim).float() * sign
    table = torch.cat([basis, F.normalize(torch.randn(b, k - dim, dim, device=ids.device), dim=-1)], 1)
    return torch.gather(table, 1, ids.clamp(0, k - 1)[..., None].expand(b, n, dim)) * mask[..., None]


def head_norm(x: torch.Tensor, n_scalar: int, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """the q / k norm of every head [..., H, D] (its scalars, then its vector components): the scalars by their RMS, the vector components by theirs, then a
    learned scale per column (the temperature of the logits)"""
    s, v = x[..., :n_scalar], x[..., n_scalar:]
    return torch.cat([s * torch.rsqrt(s.square().mean(-1, keepdim=True) + eps), v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)], -1) * weight


class EquivariantAttention(nn.Module):
    """see the module docstring.

    Args:
        mult: the channels of every kind of the stream
        heads: the number of heads (a power of two for the triton backend)
        head: the channels of every kind in one head of q, k and v (v: the last 1o channel the positions)
        rope_res, rope_chain: RoPE frequencies of the residue index / chain on the 0e channels of a head
        chain_codes: the size of the chain / entity codes of the SDPA backend (0: no chain / entity terms)
        direction_length: the direction messages squashed at this length
    """

    def __init__(self, mult, heads: int, head, rope_res: int, rope_chain: int, chain_codes: int, direction_length: float) -> None:
        super().__init__()
        self.heads = heads
        self.h0e = head["0e"]
        self.h0o = head["0o"]
        self.h1o = head["1o"]
        self.h1e = head["1e"]
        if self.h1o < 2 or 2 * (rope_res + rope_chain) > self.h0e:
            raise ValueError(f"a head needs two 1o channels (one of them the positions) and 2 (rope_res + rope_chain) <= its 0e channels: {dict(head)}")
        self.rope_res = rope_res
        self.rope_chain = rope_chain
        self.direction_length = direction_length
        o0e = heads * self.h0e                                                                    # the channels of q, k and the output of the attention
        o0o = heads * self.h0o
        o1o = heads * self.h1o
        o1e = heads * self.h1e
        self.qkv0e = 3 * o0e
        self.linear_qkvg = EquivariantLinear(mult, {"0e": 3 * o0e + o0e + o0o + o1o + o1e, "0o": 3 * o0o, "1o": 3 * o1o - heads, "1e": 3 * o1e})
        self.q_norm = EquivariantRMSNorm(head)                                                   # the weights of the per-head q / k norms (head_norm)
        self.k_norm = EquivariantRMSNorm(head)
        self.linear_out = EquivariantLinear({"0e": o0e, "0o": o0o, "1o": o1o, "1e": o1e}, mult)
        self.code_weight = nn.Parameter(torch.zeros(heads, 2)) if chain_codes else None
        self.scale = (self.h0e + self.h0o + 3 * (self.h1o + self.h1e)) ** -0.5
        self.backend = "math"

    def forward(self, x0e, x0o, x1o, x1e, pos: torch.Tensor, w: torch.Tensor, geo: Geometry):
        """the four kinds [S, N, ...] (normalised), pos [S, N, 3], w [S, H] >= 0 -> the update (four kinds)"""
        p0e, p0o, p1o, p1e = self.linear_qkvg(x0e, x0o, x1o, x1e)
        if self.backend == "triton" and pos.is_cuda:
            from Pomelo.models.kernels import out_unpack, pomelo_attention, qkv_pack
            head = (self.h0e, self.h0o, self.h1o, self.h1e)
            q_norm = (self.q_norm.weight_0e, self.q_norm.weight_0o, self.q_norm.weight_1o, self.q_norm.weight_1e)
            k_norm = (self.k_norm.weight_0e, self.k_norm.weight_0o, self.k_norm.weight_1o, self.k_norm.weight_1e)
            q, k, v = qkv_pack((p0e, p0o, p1o, p1e), pos, geo.angles, q_norm, k_norm, self.heads, head)
            codes = self.code_weight is not None
            o = pomelo_attention(q, k, v, geo.n_valid, self.scale, pos, w, geo.ids if codes else None, self.code_weight if codes else None)
            return self.linear_out(*out_unpack(o, p0e[..., self.qkv0e:], pos, self.heads, head, self.direction_length))
        return self.linear_out(*self._sdpa(p0e, p0o, p1o, p1e, pos, w, geo))

    def _sdpa(self, p0e, p0o, p1o, p1e, pos, w, geo):
        """the reference: one F.scaled_dot_product_attention with the distance and chain / entity terms as extra columns of q and k -> the gated output of
        the four kinds"""
        H = self.heads
        h0e = self.h0e
        h0o = self.h0o
        h1o = self.h1o
        h1e = self.h1e
        S, N = pos.shape[:2]
        g0e, g0o, g1o, g1e = torch.sigmoid(p0e[..., self.qkv0e:]).split([h0e * H, h0o * H, h1o * H, h1e * H], -1)
        q0e, k0e, v0e = p0e[..., :self.qkv0e].split(h0e * H, -1)
        q0o, k0o, v0o = p0o.split(h0o * H, -1)
        q1o, k1o, v1o = p1o.split([h1o * H, h1o * H, (h1o - 1) * H], -1)
        q1e, k1e, v1e = p1e.split(h1e * H, -1)
        sc = lambda x: x.unflatten(-1, (H, -1))                                                      # [S, N, H, d]
        vec = lambda x: x.unflatten(-1, (H, -1)).transpose(-3, -2).flatten(-2)                      # [S, N, H, 3 d] (component-major)
        rope = lambda x: torch.cat([apply_rope(x[..., :h0e], geo.angles), x[..., h0e:]], -1)
        q_norm = torch.cat([self.q_norm.weight_0e, self.q_norm.weight_0o, self.q_norm.weight_1o.repeat(3), self.q_norm.weight_1e.repeat(3)])
        k_norm = torch.cat([self.k_norm.weight_0e, self.k_norm.weight_0o, self.k_norm.weight_1o.repeat(3), self.k_norm.weight_1e.repeat(3)])
        q = rope(head_norm(torch.cat([sc(q0e), sc(q0o), vec(q1o), vec(q1e)], -1), h0e + h0o, q_norm))
        k = rope(head_norm(torch.cat([sc(k0e), sc(k0o), vec(k1o), vec(k1e)], -1), h0e + h0o, k_norm))
        v1o = torch.cat([v1o.unflatten(-1, (H, -1)), pos.to(v1o.dtype)[:, :, :, None, None].expand(S, N, 3, H, 1)], -1)      # the positions: the last 1o
        v = torch.cat([sc(v0e), sc(v0o), v1o.transpose(-3, -2).flatten(-2), vec(v1e)], -1)
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))                                             # [S, H, N, D]
        ph = pos[:, None].expand(S, H, N, 3).to(q.dtype)
        wh = w.to(q.dtype)[:, :, None, None]
        q = torch.cat([q, ph, torch.ones_like(ph[..., :1])], -1)
        k = torch.cat([k, 2 * wh * ph / self.scale, -wh * ph.square().sum(-1, keepdim=True) / self.scale], -1)
        if self.code_weight is not None:
            c = geo.codes.to(q.dtype)[:, None].expand(S, H, N, geo.codes.shape[-1])
            cw = self.code_weight.repeat_interleave(c.shape[-1] // 2, dim=1).to(q.dtype)
            q, k = torch.cat([q, c], -1), torch.cat([k, c * (cw / self.scale)[None, :, None, :]], -1)
        pad = lambda t: F.pad(t, (0, -t.shape[-1] % 8))
        dv = v.shape[-1]
        with sdpa_kernel(BACKENDS[self.backend]):
            o = F.scaled_dot_product_attention(pad(q), pad(k), pad(v), attn_mask=geo.key_mask, scale=self.scale)[..., :dv].transpose(1, 2)    # [S, N, H, Dv]
        o0e, o0o, o1o, o1e = o.split([h0e, h0o, 3 * h1o, 3 * h1e], -1)
        o1o, o1e = o1o.unflatten(-1, (3, h1o)), o1e.unflatten(-1, (3, h1e))                         # [S, N, H, 3, d]
        direction = squash(o1o[..., -1] - pos[:, :, None].to(o1o.dtype), self.direction_length)
        o1o = torch.cat([o1o[..., :-1], direction[..., None]], -1)
        merge = lambda x: x.transpose(-3, -2).flatten(-2)                                            # [S, N, 3, H d]
        y0e = o0e.flatten(-2) * g0e
        y0o = o0o.flatten(-2) * g0o if h0o else None
        y1o = gate(merge(o1o), g1o)
        y1e = gate(merge(o1e), g1e) if h1e else None
        return y0e, y0o, y1o, y1e
