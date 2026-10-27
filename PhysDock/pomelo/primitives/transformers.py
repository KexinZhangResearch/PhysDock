"""The blocks of the typed streams, parity-equivariant by construction (see irreps.py for the rules):

  TypedTransition  the feed-forward layer (SwiGLU of the 0e channels, the other kinds gated by them)
  TypedDiTBlock    products, attention, transition, each behind a typed AdaLN-Zero of the time
  TypedDiT         a stack of TypedDiTBlocks (as PhysDock's DiT: PhysDock.models.primitives.transformers)
"""
import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from PhysDock.pomelo.primitives import geometry as G
from PhysDock.pomelo.primitives.attentions import GlobalAttention
from PhysDock.pomelo.primitives.irreps import Feats, GeometricProduct, Mult, TypedLinear, TypedNorm, add

HIDDEN_RANGE = 64.0         # scaled_linear: the input brought to at most this in magnitude before a half-precision matrix product


def scaled_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """F.linear(x, w) computed as F.linear(x / s, w) * s with s a power of two (no gradient) that brings max |x| to at most HIDDEN_RANGE: the same value and
    gradient in exact arithmetic (a power-of-two scale is exact in every float format), but under float16 autocast neither the input (cast to float16)
    nor the output of the product can overflow (65504) however large x grows; the output in float32. The hidden layer of the SwiGLU is quadratic in its
    input (silu(w1 x) * w3 x): late in training it reached 1e5 in the last token blocks and the float16 product overflowed (every step skipped)."""
    with torch.no_grad():
        m = x.detach().abs().amax().float()
        s = torch.exp2(torch.ceil(torch.log2(m.clamp(min=1e-30) / HIDDEN_RANGE))).clamp(min=1.0)
    return _f32(F.linear(x / s.to(x.dtype), w)) * s.to(_f32(x).dtype)


def _f32(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.promote_types(x.dtype, torch.float32))


W0, W_MAX_LOG = 0.05, math.log(40.0)   # the distance weight at the start, its largest value W0 * 40 = 2 (a logit of -2 at 1 unit, 4 Angstrom)


HIDDEN_PAD = 16             # the hidden widths of TypedTransition padded to a multiple of this in the matrix products (the parameters keep their widths)


class TypedTransition(nn.Module):
    """SwiGLU feed-forward of a feature set. "0e": w2(silu(w1 x) * w3 x), the usual one, from the "0e" channels alone. The other kinds: w2_k((w1_k x_k) * silu(g_k(x_0e))),
    a hidden layer of the same kind scaled by a gate that the even channels compute (the kind is kept): the scalars set the size of every vector channel. forward(x) is the
    update.

    Args:
        mult: channels of every kind
        expansion: hidden width / channels of every kind
        zero_init: the output projection starts at 0
        align: {kind: multiple}: the hidden width of a kind rounded to the nearest multiple (default None: round(expansion * C))
    """

    def __init__(self, mult: Mult, expansion: float = 8 / 3, zero_init: bool = False, align: Mult = None) -> None:
        super().__init__()
        rnd = lambda k, c: max(align[k], int(round(expansion * c / align[k])) * align[k]) if align else max(1, int(round(expansion * c)))
        self.hidden = {k: rnd(k, c) for k, c in mult.items() if c}
        self.norm = TypedNorm(mult)
        self.w1 = TypedLinear(mult, self.hidden, bias=False)
        self.w3 = nn.Linear(mult["0e"], sum(self.hidden.values()), bias=False)            # the 0e half of the SwiGLU and the gates of the other kinds
        self.w2 = TypedLinear(self.hidden, mult, bias=False, zero_init=zero_init)
        self.backend = "torch"                   # "triton": PhysDock.pomelo.kernels.transition (the hidden layers never in memory)

    def forward(self, x: Feats, normed: bool = False) -> Feats:
        """normed: x is normalised already (by the AdaLN of a DiT block)"""
        x = x if normed else self.norm(x)
        if self.backend == "triton" and min(v.shape[-1] for v in x.values()) >= 16:      # (the matmuls of the kernel need 16 channels)
            from PhysDock.pomelo.kernels.transition import typed_transition
            kinds = list(self.hidden)
            return typed_transition(x, kinds, dict(self.w1.weight.items()), self.w3.weight, [self.hidden[k] for k in kinds], dict(self.w2.weight.items()))
        # the hidden widths padded to multiples of HIDDEN_PAD with zero rows of w1 / w3 and zero columns of w2: the same function and gradients (the padded hidden
        # units are 0, their weights get 0), 16-byte aligned matrix products (round(8 / 3 C) = 341: 2x slower in cuBLAS than 352)
        pad = {k: -h % HIDDEN_PAD for k, h in self.hidden.items()}
        w1 = {k: F.pad(w, (0, 0, 0, pad[k])) for k, w in self.w1.weight.items()}
        w3 = torch.cat([F.pad(w, (0, 0, 0, pad[k])) for k, w in zip(self.hidden, self.w3.weight.split(list(self.hidden.values()), 0))], 0)
        w2 = {k: F.pad(w, (0, pad[k])) for k, w in self.w2.weight.items()}
        b = F.linear(x["0e"], w3).split([h + pad[k] for k, h in self.hidden.items()], dim=-1)
        h = {}
        for k, bk in zip(self.hidden, b):
            u = F.linear(x[k], w1[k])
            u, bk = _f32(u), _f32(bk)                                                   # (the hidden layer in at least float32: it is quadratic in the input)
            h[k] = F.silu(u) * bk if k == "0e" else G.scale(u, k, F.silu(bk), "0e")[0]
        return {k: scaled_linear(h[k], w2[k]) for k in self.w2.weight}


class TypedDiTBlock(nn.Module):
    """s += products, s += attention, s += transition, each behind a typed AdaLN (PhysDock's AdaLayerNormZero): the stream normalised (TypedNorm without affine), scaled
    per channel by (1 + scale) (every kind: an even number keeps the kind), shifted on 0e only, the update multiplied per channel by a gate; scale, shift, gate and the weights
    w_h of the distance term are functions of the time embedding of the sample.

    peri_ln (Peri-LN, Kim et al. 2025): the output of every sublayer normalised too, before the gate: s += gate * TypedNorm(update) (an RMS norm of every kind, a learned
    gain per channel, 1 at the start). Without it the size of an update is unbounded: the readers of the stream all normalise, so its scale is a free direction of the
    loss, and the AdaLN scale, the gate and the quadratic SwiGLU multiply (the update of the last token block reached 1e5, over the float16 range, after ~17k steps);
    with it every update is |gate| x gain in size. The gate stays the zero-initialised control of AdaLN-Zero (the norm before it: a zero gate is a zero update).

    Args:
        mult: channels of every kind of the stream
        no_heads: attention heads
        c_t: time embedding channels
        c_product: channels of every product of the GeometricProduct
        rope_res, rope_chain, direction_length, chain_codes, c_head: the attention (GlobalAttention)
        hidden_align: the hidden widths of the transition (TypedTransition align)
        zero_gates: the AdaLN gates start at 0 (AdaLN-Zero)
        peri_ln: the output of every sublayer normalised before the gate (see above)
        adaln: False: no time input and no AdaLN: s += gamma * TypedNorm_out(update(TypedNorm(s))), the input norms with a learned gain per channel (the
            AdaLN scale), the 0e shift left to the bias of the sublayer's input projection, gamma a learned gate per channel (0 at the start: the block
            starts as the identity, as AdaLN-Zero), the distance weights w_h learned constants per head; t is ignored
    """

    def __init__(self, mult: Mult, no_heads: int, c_t: int, c_product: int, rope_res: int, rope_chain: int, direction_length: float, chain_codes: int = 0,
                 c_head: Mult = None, hidden_align: Mult = None, zero_gates: bool = True, peri_ln: bool = False, adaln: bool = True) -> None:
        super().__init__()
        self.mult = {k: c for k, c in mult.items() if c}
        self.product = GeometricProduct(self.mult, self.mult, c_product)
        self.product.norm = None                                                                 # the AdaLN normalises (the sublayers are called normed)
        self.attention = GlobalAttention(self.mult, no_heads, rope_res, rope_chain, direction_length, chain_codes=chain_codes, c_head=c_head)
        self.transition = TypedTransition(self.mult, align=hidden_align)
        self.transition.norm = None
        self.adaln = adaln
        if adaln:
            self.norm = TypedNorm(self.mult, affine=False)
        else:                                                   # a norm with a learned gain per sublayer (the AdaLN scale, constant), gates per channel
            self.norm_in = nn.ModuleList([TypedNorm(self.mult) for _ in range(3)])
            self.gamma = nn.ParameterList([nn.ParameterDict({k: nn.Parameter(torch.full((c,), 0.0 if zero_gates else 1.0)) for k, c in self.mult.items()})
                                           for _ in range(3)])
            self.dist_log = nn.Parameter(torch.zeros(no_heads))  # w_h = W0 exp(dist_log): the distance weights, constants
        self.norm_out = nn.ModuleList([TypedNorm(self.mult, center_0e=False) for _ in range(3)]) if peri_ln else None   # product, attention, transition
        self.width = sum(self.mult.values())
        if not adaln:
            return
        self.linear_mod = nn.Linear(c_t, 3 * (self.mult["0e"] + 2 * self.width))
        self.linear_dist = nn.Linear(c_t, no_heads)                                              # w_h(t) = W0 exp(linear_dist(t)) >= 0: local at small noise, global at large
        with torch.no_grad():
            self.linear_mod.weight.mul_(0.1)
            self.linear_mod.bias.zero_()
            for i in range(3):
                self.linear_mod.bias[self._slices(i)[2]] = 0.0 if zero_gates else 1.0
            self.linear_dist.weight.zero_()
            self.linear_dist.bias.zero_()                                                        # w = W0 at the start: a logit of -1 at 4.5 units (18 Angstrom)

    def _slices(self, i: int):
        w = self.mult["0e"] + 2 * self.width
        o = i * w
        return slice(o, o + self.mult["0e"]), slice(o + self.mult["0e"], o + self.mult["0e"] + self.width), slice(o + self.mult["0e"] + self.width, o + w)

    def _per_kind(self, v: torch.Tensor) -> Dict[str, torch.Tensor]:
        return dict(zip(self.mult, v.split(list(self.mult.values()), dim=-1)))

    def forward(self, s: Feats, pos: torch.Tensor, t: torch.Tensor, geo: Dict[str, torch.Tensor]) -> Feats:
        """s {kind: [B, N, C] / [B, N, 3, C]}, pos [B, N, 3] (centred), t [B, c_t] (unused without AdaLN), geo: the static geometry of the attention -> s"""
        if not self.adaln:
            return self._forward_plain(s, pos, geo)
        tt = F.silu(t)
        m = self.linear_mod(tt)[:, None]                                                         # [B, 1, ...]: per sample, the same for all rows
        w = W0 * torch.exp(self.linear_dist(tt).clamp(max=W_MAX_LOG))                           # log-parametrised: a relative step per update (softplus at 0.05: 20x slower)
        updates = (lambda x: self.product(x, normed=True), lambda x: self.attention(x, pos, w, geo), lambda x: self.transition(x, normed=True))
        for i, update in enumerate(updates):
            sh, sc, ga = (m[..., sl] for sl in self._slices(i))
            sc, ga = self._per_kind(sc), self._per_kind(ga)
            x = {k: G.scale(v, k, 1 + sc[k], "0e")[0] for k, v in self.norm(s).items()}
            x = {**x, "0e": x["0e"] + sh}
            u = update(x)
            if self.norm_out is not None:
                u = self.norm_out[i](u)
            s = add(s, {k: G.scale(v, k, ga[k], "0e")[0] for k, v in u.items()})
        return s


    def _forward_plain(self, s: Feats, pos: torch.Tensor, geo: Dict[str, torch.Tensor]) -> Feats:
        b = pos.shape[0]
        w = (W0 * torch.exp(self.dist_log.clamp(max=W_MAX_LOG)))[None].expand(b, -1)
        updates = (lambda x: self.product(x, normed=True), lambda x: self.attention(x, pos, w, geo), lambda x: self.transition(x, normed=True))
        for i, update in enumerate(updates):
            u = update(self.norm_in[i](s))
            if self.norm_out is not None:
                u = self.norm_out[i](u)
            s = add(s, {k: G.scale(v, k, self.gamma[i][k], "0e")[0] for k, v in u.items()})
        return s


class TypedDiT(nn.Module):
    """no_blocks TypedDiTBlocks (the arguments of a block: see TypedDiTBlock). forward(s, pos, t, geo) -> s; the blocks are compiled one by one in training
    (Pomelo.prepare_training)."""

    def __init__(self, no_blocks: int, **block) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([TypedDiTBlock(**block) for _ in range(no_blocks)])

    def forward(self, s: Feats, pos: torch.Tensor, t: torch.Tensor, geo: Dict[str, torch.Tensor]) -> Feats:
        for block in self.blocks:
            s = block(s, pos, t, geo)
        return s
