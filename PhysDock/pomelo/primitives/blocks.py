"""The blocks of the typed streams and their stack (parity-equivariant by construction):

  GeometricProduct  the products of two projections of the stream (and the signed volume of three): the layer that moves information between the kinds
  Transition        the SwiGLU feed-forward layer (the 0e channels; the other kinds gated by them)
  Block             s += gamma_i * norm(sublayer_i(norm(s))) for the product, the attention and the transition (Peri-LN, gates gamma at 0: identity at the start)
  Stack             a sequence of blocks (as PhysDock.models.primitives.transformers.Stack: the state updated by every block, the rest passed unchanged;
                    each block compiled and optionally activation-checkpointed while training)

Designed for fusion: every sublayer starts with one projection of the normalised stream (linear_abc of the product, linear_qkvg of the attention, linear_up of
the transition: the norms have no scale of their own, the projection holds it) and ends with one projection (linear_out, linear_down) whose output is normalised
and gated; the Peri-LN output norm has no scale either (gamma is it).
"""
import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from PhysDock.pomelo.primitives import geometry as G
from PhysDock.pomelo.primitives.attention import Attention
from PhysDock.pomelo.primitives.irreps import Feats, Mult, TypedLinear, TypedRMSNorm, add, select_terms

HIDDEN_RANGE = 64.0         # scaled_linear: the input brought to at most this in magnitude before a half-precision matrix product
HIDDEN_ALIGN = 16           # the hidden widths of the transition: multiples of this (aligned matrix products)
W0, W_MAX_LOG = 0.05, math.log(40.0)   # the distance weight of the attention at the start, its largest value W0 * 40 = 2 (a logit of -2 at 1 unit, 4 Angstrom)


def _f32(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.promote_types(x.dtype, torch.float32))


def scaled_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """F.linear(x, w) computed as F.linear(x / s, w) * s with s a power of two (no gradient) that brings max |x| to at most HIDDEN_RANGE: the same value and
    gradient in exact arithmetic, but under float16 autocast neither the input nor the output of the product can overflow however large x grows (the hidden layer
    of the SwiGLU is quadratic in its input); the output in float32"""
    with torch.no_grad():
        m = x.detach().abs().amax().float()
        s = torch.exp2(torch.ceil(torch.log2(m.clamp(min=1e-30) / HIDDEN_RANGE))).clamp(min=1.0)
    return _f32(F.linear(x / s.to(x.dtype), w)) * s.to(_f32(x).dtype)


class GeometricProduct(nn.Module):
    """the products of two projections a, b of the input (and, for the signed volume, of a third polar vector c), `channels` channels each, collected per kind,
    normalised and mixed into mult_out (default: the stream): linear_abc (one projection per kind: a | b | c) -> products -> norm -> linear_out. Only the products
    that end in a kind of mult_out are built, and only the projections they read."""

    def __init__(self, mult: Mult, channels: int, mult_out: Mult = None) -> None:
        super().__init__()
        self.mult = {k: c for k, c in mult.items() if c}
        mult_out = {k: c for k, c in (mult_out or self.mult).items() if c}
        self.terms = select_terms(self.mult, set(mult_out))
        self.used_a = [k for k in G.KINDS if any(k in t[1] for t in self.terms)]
        self.used_b = [k for k in G.KINDS if any(k in t[2] for t in self.terms)]
        self.with_c = any(t[3] for t in self.terms)
        self.channels = channels
        self.split = {k: [channels * (k in self.used_a), channels * (k in self.used_b), channels * (k == "1o" and self.with_c)] for k in G.KINDS}
        self.linear_abc = TypedLinear(self.mult, {k: sum(v) for k, v in self.split.items()})
        mult_cat: Dict[str, int] = {}
        for t in self.terms:
            mult_cat[t[0]] = mult_cat.get(t[0], 0) + channels
        self.norm = TypedRMSNorm()
        self.linear_out = TypedLinear(mult_cat, mult_out, bias="0e" in mult_out)

    def forward(self, x: Feats) -> Feats:
        """x normalised -> the update"""
        p = self.linear_abc(x)
        a, b, c = {}, {}, None
        for k, v in p.items():
            pa, pb, pc = v.split(self.split[k], -1)
            if self.split[k][0]:
                a[k] = pa
            if self.split[k][1]:
                b[k] = pb
            if self.split[k][2]:
                c = pc
        cat: Dict[str, list] = {}
        for t in self.terms:
            value, kind = t[4](a, b, c)
            cat.setdefault(kind, []).append(value)
        return self.linear_out(self.norm({k: torch.cat(v, -1) for k, v in cat.items()}))


class Transition(nn.Module):
    """SwiGLU of a feature set: 0e: down(silu(u) * g); the other kinds: down((u_k) * silu(g_k)), u = up(x) per kind, the gates g of every kind from the 0e
    channels (the kind is kept). linear_up: one projection per kind, the 0e one u_0e | g_0e | g_0o | g_1o | g_1e. Hidden widths round(8/3 C) to multiples of
    HIDDEN_ALIGN."""

    def __init__(self, mult: Mult, expansion: float = 8 / 3, align: int = HIDDEN_ALIGN) -> None:
        super().__init__()
        self.mult = {k: c for k, c in mult.items() if c}
        self.hidden = {k: max(align, int(round(expansion * c / align)) * align) for k, c in self.mult.items()}
        up = dict(self.hidden)
        up["0e"] += sum(self.hidden.values())
        self.linear_up = TypedLinear(self.mult, up, bias=False)
        self.linear_down = TypedLinear(self.hidden, self.mult, bias=False)

    def forward(self, x: Feats) -> Feats:
        """x normalised -> the update"""
        p = self.linear_up(x)
        h0 = self.hidden["0e"]
        gates = dict(zip(self.hidden, _f32(p["0e"][..., h0:]).split(list(self.hidden.values()), -1)))
        h = {}
        for k in self.hidden:
            u = _f32(p[k][..., :h0] if k == "0e" else p[k])
            h[k] = F.silu(u) * gates[k] if k == "0e" else G.scale(u, k, F.silu(gates[k]), "0e")[0]
        return {k: scaled_linear(h[k], w) for k, w in self.linear_down.weight.items()}


class Block(nn.Module):
    """s += gamma_i * norm(f_i(norm(s))) for f the geometric product, the attention and the transition (see the module docstring). The distance weights of the
    attention are learned constants per head (w_h = W0 exp(dist_log)); gamma per channel and kind, 0 at the start (the block the identity).

    Args:
        mult: channels of every kind of the stream
        heads, c_head, rope_res, rope_chain, chain_codes, direction_length: the attention (PhysDock.pomelo.primitives.attention.Attention)
        c_product: channels of every product of the GeometricProduct
    """

    def __init__(self, mult: Mult, heads: int, c_head: Mult, c_product: int, rope_res: int, rope_chain: int, chain_codes: int, direction_length: float) -> None:
        super().__init__()
        self.mult = {k: c for k, c in mult.items() if c}
        self.norm = TypedRMSNorm()
        self.product = GeometricProduct(self.mult, c_product)
        self.attention = Attention(self.mult, heads, c_head, rope_res, rope_chain, chain_codes, direction_length)
        self.transition = Transition(self.mult)
        self.gamma = nn.ParameterList([nn.ParameterDict({k: nn.Parameter(torch.zeros(c)) for k, c in self.mult.items()}) for _ in range(3)])
        self.dist_log = nn.Parameter(torch.zeros(heads))

    def forward(self, s: Feats, pos: torch.Tensor, geo: Dict[str, torch.Tensor]) -> Feats:
        """s {kind: [S, N, ...]}, pos [S, N, 3] (centred), geo: the geometry of the scale -> s"""
        w = (W0 * torch.exp(self.dist_log.clamp(max=W_MAX_LOG)))[None].expand(pos.shape[0], -1)
        updates = (self.product, lambda x: self.attention(x, pos, w, geo), self.transition)
        for i, update in enumerate(updates):
            u = self.norm(update(self.norm(s)))
            s = add(s, {k: G.scale(v, k, self.gamma[i][k], "0e")[0] for k, v in u.items()})
        return s


class Stack(nn.Module):
    """no_blocks copies of a block applied in sequence (as PhysDock.models.primitives.transformers.Stack). The first n_state arguments are the state that every
    block updates and returns; the remaining arguments go unchanged to every block. prepare(compiled, checkpointed): while gradients are on, every block runs
    compiled (torch.compile of its forward; mode "reduce-overhead": CUDA graphs) and optionally activation-checkpointed; without gradients eager."""

    def __init__(self, block, no_blocks: int, *args, n_state: int = 1, **kwargs) -> None:
        super().__init__()
        self.n_state = n_state
        self.blocks = nn.ModuleList([block(*args, **kwargs) for _ in range(no_blocks)])
        self.compiled = None
        self.checkpoint = False

    def prepare(self, compile: bool, checkpoint: bool = False, mode: str = None) -> None:
        self.compiled = [torch.compile(b.forward, dynamic=False, mode=mode) for b in self.blocks] if compile else None
        self.checkpoint = checkpoint

    def run_block(self, index: int, *args):
        block = self.blocks[index]
        if not torch.is_grad_enabled():
            return block(*args)
        fn = self.compiled[index] if self.compiled is not None else block
        return checkpoint(fn, *args, use_reentrant=False) if self.checkpoint else fn(*args)

    def forward(self, *args):
        state, rest = args[:self.n_state], args[self.n_state:]
        for i in range(len(self.blocks)):
            out = self.run_block(i, *state, *rest)
            state = out if self.n_state > 1 else (out,)
        return state if self.n_state > 1 else state[0]
