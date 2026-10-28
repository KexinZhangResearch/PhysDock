"""The typed attention of the Pomelo blocks (parity-equivariant by construction), global over the rows of one scale (atoms, fragments or conformers), for a batch
of noisy samples [S, N, ...] of one structure each or of one structure (the geometry [G, ...], G = S or 1):

    logit_ij = q_i . k_j / sqrt(D)                q . k over all kinds (0e.0e, 0o.0o, 1o.1o, 1e.1e: even); RoPE (residue index, chain) on the 0e channels
             - w_h |x_i - x_j|^2                  the positions of the noisy sample (w >= 0 per head)
             + w'_h [same chain] + w''_h [same entity]

Every term is even, so the weights are even and every kind of value keeps its kind. The weights also aggregate the positions: the direction message
sum_j alpha_ij (x_j - x_i) (a polar vector) comes out of the same sum, as the last 1o value channel of every head (the positions in, the message out).

One projection linear_qkvg of the normalised stream: per kind q | k | v, and on the 0e channels also the output gates (sigmoid) of every kind: one matrix product
per kind (the 0e: 3 H d_0e + the gates). Backends: "triton" (PhysDock.pomelo.kernels: the packing kernel reads q | k | v of the fused projection, the attention
kernel computes the distance and the chain / entity terms, the unpacking kernel reads the gates of the same projection), or an SDPA backend of BACKENDS (the
distance and the chain / entity terms as extra columns of q and k: the reference).
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from PhysDock.pomelo.primitives import geometry as G
from PhysDock.pomelo.primitives.irreps import Feats, Mult, TypedLinear

KINDS = G.KINDS
BACKENDS = {"efficient": [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], "math": [SDPBackend.MATH]}


def split_heads(x: torch.Tensor, kind: str, heads: int) -> torch.Tensor:
    """[..., C] -> [..., H, C/H], [..., 3, C] -> [..., H, 3, C/H]"""
    return x.unflatten(-1, (heads, -1)) if kind in G.SCALAR_KINDS else x.unflatten(-1, (heads, -1)).transpose(-3, -2)


def merge_heads(x: torch.Tensor, kind: str) -> torch.Tensor:
    return x.flatten(-2) if kind in G.SCALAR_KINDS else x.transpose(-3, -2).flatten(-2)


def head_norm(h: Dict[str, torch.Tensor], weight: nn.ParameterDict, eps: float = 1e-5) -> Dict[str, torch.Tensor]:
    """the query / key norm: in every head the scalars (0e, 0o) divided by their RMS, the vectors (1o, 1e) by the RMS of their components, apart, then a learned
    scale per channel (the temperature of the logits; the components of a vector share it)"""
    out = {}
    for group in (G.SCALAR_KINDS, G.VECTOR_KINDS):
        part = {k: h[k] for k in group if k in h}
        ss = sum(v.square().sum(-1) if k in G.SCALAR_KINDS else v.square().sum((-1, -2)) for k, v in part.items())
        n = sum(v.shape[-1] * (1 if k in G.SCALAR_KINDS else 3) for k, v in part.items())
        r = torch.rsqrt(ss / n + eps)
        out.update({k: v * (r[..., None] if k in G.SCALAR_KINDS else r[..., None, None]) * weight[k] for k, v in part.items()})
    return out


def rope_angles(index: torch.Tensor, chain: torch.Tensor, n_res: int, n_chain: int, dtype) -> torch.Tensor:
    """the RoPE angles [..., N, n_res + n_chain]: residue index on n_res frequencies (base 1000), chain index on n_chain frequencies (base 10)"""
    f_res = 1000.0 ** (-torch.arange(n_res, dtype=dtype, device=index.device) / max(1, n_res))
    f_chain = 10.0 ** (-torch.arange(n_chain, dtype=dtype, device=index.device) / max(1, n_chain))
    return torch.cat([index.to(dtype)[..., None] * f_res, chain.to(dtype)[..., None] * f_chain], -1)


def apply_rope(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """x [S, N, H, d] (0e of q or k), angles [G, N, F]: the first 2F channels rotated pairwise (a linear map of the 0e channels: the kind is kept)"""
    f = angles.shape[-1]
    if f == 0:
        return x
    c, s = torch.cos(angles)[:, :, None], torch.sin(angles)[:, :, None]
    a, b = x[..., 0:2 * f:2], x[..., 1:2 * f:2]
    rot = torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)
    return torch.cat([rot, x[..., 2 * f:]], -1)


def relation_codes(ids: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """ids [G, N] (chain or entity, numbered 0 .., < N), mask [G, N] -> [G, N, dim]: per structure a random code per id, orthonormal for the first dim ids (the
    torch backend's [same id] = the dot product of the codes: exact up to dim ids), random unit vectors after; 0 at the padding"""
    g, n = ids.shape
    dt = torch.promote_types(mask.dtype, torch.float32)
    k = max(n, dim)
    q = torch.linalg.qr(torch.randn(g, dim, dim, dtype=dt, device=ids.device))[0]                 # [G, dim, dim] orthonormal rows
    table = torch.cat([q, F.normalize(torch.randn(g, k - dim, dim, dtype=dt, device=ids.device), dim=-1)], 1)
    return torch.gather(table, 1, ids.clamp(min=0, max=k - 1)[..., None].expand(g, n, dim)) * mask.to(dt)[..., None]


class Attention(nn.Module):
    """see the module docstring.

    Args:
        mult: channels of every kind of the stream
        heads: number of heads (a power of two for the triton backend)
        c_head: channels of every kind in one head of q, k and v (v: the last 1o channel the positions); the out projection reads H c_head
        rope_res, rope_chain: RoPE frequencies of the residue index / of the chain index on the 0e channels of a head
        chain_codes: the size of the codes of the torch backend's chain / entity terms (0: no such terms)
        direction_length: the direction messages squashed at this length
    """

    def __init__(self, mult: Mult, heads: int, c_head: Mult, rope_res: int, rope_chain: int, chain_codes: int, direction_length: float) -> None:
        super().__init__()
        if set(mult) != set(KINDS) or set(c_head) != set(KINDS) or c_head["1o"] < 2:
            raise ValueError(f"the attention needs the four kinds, and at least two 1o channels per head (one of them the positions): {dict(mult)}, {dict(c_head)}")
        if 2 * (rope_res + rope_chain) > c_head["0e"]:
            raise ValueError("RoPE needs 2 * (rope_res + rope_chain) <= the 0e channels of a head")
        self.mult, self.heads, self.hmult = dict(mult), heads, dict(c_head)
        self.rope_res, self.rope_chain, self.chain_codes, self.direction_length = rope_res, rope_chain, chain_codes, direction_length
        self.qk_mult = {k: c * heads for k, c in self.hmult.items()}                                # q and k; the output of the attention
        self.v_mult = {k: c * heads - (heads if k == "1o" else 0) for k, c in self.hmult.items()}  # learned values (the positions: the rest)
        self.gate_width = sum(self.qk_mult.values())                                               # a gate per output channel of every kind
        out = {k: 2 * self.qk_mult[k] + self.v_mult[k] for k in KINDS}
        out["0e"] += self.gate_width
        self.linear_qkvg = TypedLinear(self.mult, out)
        self.q_norm = nn.ParameterDict({k: nn.Parameter(torch.ones(c)) for k, c in self.hmult.items()})
        self.k_norm = nn.ParameterDict({k: nn.Parameter(torch.ones(c)) for k, c in self.hmult.items()})
        self.linear_out = TypedLinear(self.qk_mult, self.mult)
        self.code_weight = nn.Parameter(torch.zeros(heads, 2)) if chain_codes else None            # w'_h, w''_h; 0 at the start
        self.dim = sum(c * (1 if k in G.SCALAR_KINDS else 3) for k, c in self.hmult.items())
        self.scale = self.dim ** -0.5
        self.backend = "math"

    def forward(self, x: Feats, pos: torch.Tensor, w: torch.Tensor, geo: Dict[str, torch.Tensor]) -> Feats:
        """x {kind: [S, N, ...]} (normalised), pos [S, N, 3], w [S, H] >= 0, geo: the geometry of the scale (PhysDock.pomelo.encoder.geometry) -> the update"""
        p = self.linear_qkvg(x)
        q0 = 3 * self.qk_mult["0e"]
        if self.backend == "triton" and pos.is_cuda:
            from PhysDock.pomelo.kernels import pomelo_attention
            from PhysDock.pomelo.kernels.pack import out_unpack, qkv_pack
            q, k, v = qkv_pack(p, pos, geo["angles"], self.q_norm, self.k_norm, self.heads, self.hmult)
            codes = self.code_weight is not None
            o = pomelo_attention(q, k, v, geo["n_valid"], self.scale, pos, w, geo["ids"] if codes else None, self.code_weight if codes else None)
            return self.linear_out(out_unpack(o, p["0e"][..., q0:], pos, self.heads, self.hmult, self.direction_length))
        return self._torch(x, p, pos, w, geo)

    def _torch(self, x: Feats, p: Feats, pos: torch.Tensor, w: torch.Tensor, geo) -> Feats:
        H = self.heads
        S, N = pos.shape[:2]
        q0 = 3 * self.qk_mult["0e"]
        gates = torch.sigmoid(p["0e"][..., q0:])
        parts = {kd: (t[..., :q0] if kd == "0e" else t).split([self.qk_mult[kd], self.qk_mult[kd], self.v_mult[kd]], -1) for kd, t in p.items()}
        part = lambda i: {kd: split_heads(t[i], kd, H) for kd, t in parts.items()}
        q, k, v = head_norm(part(0), self.q_norm), head_norm(part(1), self.k_norm), part(2)
        q["0e"], k["0e"] = apply_rope(q["0e"], geo["angles"]), apply_rope(k["0e"], geo["angles"])
        v["1o"] = torch.cat([v["1o"], pos.to(v["1o"].dtype)[:, :, None, :, None].expand(S, N, H, 3, 1)], -1)
        flat = lambda h: torch.cat([h[kd] if kd in G.SCALAR_KINDS else h[kd].flatten(-2) for kd in KINDS], -1).transpose(1, 2)    # [S, H, N, D]
        q, k, v = flat(q), flat(k), flat(v)
        ph = pos[:, None].expand(S, H, N, 3).to(q.dtype)                                          # - w |p_i - p_j|^2 as columns: q [p, 1], k [2 w p, - w |p|^2]
        wh = w.to(q.dtype)[:, :, None, None]
        q = torch.cat([q, ph, torch.ones_like(ph[..., :1])], -1)
        k = torch.cat([k, 2 * wh * ph / self.scale, -wh * ph.square().sum(-1, keepdim=True) / self.scale], -1)
        if self.code_weight is not None:
            c = geo["codes"].to(q.dtype)[:, None].expand(S, H, N, geo["codes"].shape[-1])          # [same id] = the dot product of the codes
            cw = self.code_weight.repeat_interleave(c.shape[-1] // 2, dim=1).to(q.dtype)
            q, k = torch.cat([q, c], -1), torch.cat([k, c * (cw / self.scale)[None, :, None, :]], -1)
        dv = v.shape[-1]
        pad = lambda t: F.pad(t, (0, -t.shape[-1] % 8))
        with sdpa_kernel(BACKENDS[self.backend]):
            o = F.scaled_dot_product_attention(pad(q), pad(k), pad(v), attn_mask=geo["key_mask"], scale=self.scale)[..., :dv].transpose(1, 2)  # [S, N, H, Dv]
        heads, i = {}, 0
        for kd in KINDS:
            d = self.hmult[kd]
            wdt = d if kd in G.SCALAR_KINDS else 3 * d
            heads[kd] = o[..., i:i + wdt] if kd in G.SCALAR_KINDS else o[..., i:i + wdt].unflatten(-1, (3, d))
            i += wdt
        direction = heads["1o"][..., -1] - pos[:, :, None].to(o.dtype)                          # sum_j alpha_ij (x_j - x_i), polar
        heads["1o"] = torch.cat([heads["1o"][..., :-1], G.squash(direction, self.direction_length)[..., None]], -1)
        merged = {kd: merge_heads(t, kd) for kd, t in heads.items()}
        g = gates.split([self.qk_mult[kd] for kd in KINDS], -1)
        return self.linear_out({kd: G.scale(merged[kd], kd, gk, "0e")[0] for kd, gk in zip(KINDS, g)})
