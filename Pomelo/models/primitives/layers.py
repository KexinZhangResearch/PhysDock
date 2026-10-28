"""O(3)-equivariant layers on a pair of tensors: scalars s [..., N, even + odd] and vectors v [..., N, 3, polar + axial].

The channels of every kind are given by an Irreps: even (0e scalars), odd (0o pseudoscalars), polar (1o vectors) and axial (1e pseudovectors), in this order
in s and v. The layers keep every kind (parity-equivariant by construction):

* a linear map mixes the channels of one kind only, the three components of a vector sharing the weights; only the even channels have a bias;
* only the even channels go through a non-linearity; the other kinds are scaled by gates computed from them;
* information moves between the kinds only through products (GeometricProduct), whose kinds combine by the parity rule (odd x odd = even, polar x axial = polar, ...).

The norms (RMSNorm) have no learned scale: every norm feeds a linear map, whose weights hold it.
"""
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN_RANGE = 64.0     # scaled_linear: the input brought to at most this in magnitude before a half-precision matrix product
HIDDEN_ALIGN = 16       # the hidden widths of the transition: multiples of this (aligned matrix products)


@dataclass(frozen=True)
class Irreps:
    """the channels of every kind: even (0e), odd (0o), polar (1o), axial (1e)"""
    even: int = 0
    odd: int = 0
    polar: int = 0
    axial: int = 0

    @classmethod
    def of(cls, x) -> "Irreps":
        return x if isinstance(x, Irreps) else cls(**dict(x))

    @property
    def scalars(self) -> int:
        return self.even + self.odd

    @property
    def vectors(self) -> int:
        return self.polar + self.axial

    @property
    def dim(self) -> int:
        """the numbers per row (a vector channel counts 3)"""
        return self.scalars + 3 * self.vectors

    def __mul__(self, k: int) -> "Irreps":
        return Irreps(self.even * k, self.odd * k, self.polar * k, self.axial * k)


def split(s: Optional[torch.Tensor], v: Optional[torch.Tensor], irreps: Irreps):
    """(s, v) -> (even, odd, polar, axial) (None for a kind without channels)"""
    e, o = (s[..., :irreps.even], s[..., irreps.even:]) if s is not None else (None, None)
    p, a = (v[..., :irreps.polar], v[..., irreps.polar:]) if v is not None else (None, None)
    pick = lambda x, c: x if c else None
    return pick(e, irreps.even), pick(o, irreps.odd), pick(p, irreps.polar), pick(a, irreps.axial)


def join(*parts) -> Optional[torch.Tensor]:
    """the concatenation of the parts that are not None along the channels (None if there are none)"""
    parts = [x for x in parts if x is not None]
    return torch.cat(parts, -1) if len(parts) > 1 else (parts[0] if parts else None)


def gate(v: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """vectors v [..., 3, C] scaled by the scalars g [..., C]"""
    return v * g.unsqueeze(-2)


def scaled_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """F.linear(x, w) computed as F.linear(x / s, w) * s with s a power of two (no gradient) that brings max |x| to at most HIDDEN_RANGE: the same value and
    gradient in exact arithmetic, but under float16 autocast the product cannot overflow however large x grows (the hidden layer of the SwiGLU is quadratic in
    its input); the output in float32"""
    with torch.no_grad():
        m = x.detach().abs().amax().float()
        s = torch.exp2(torch.ceil(torch.log2(m.clamp(min=1e-30) / HIDDEN_RANGE))).clamp(min=1.0)
    x32 = x.to(torch.promote_types(x.dtype, torch.float32))
    return F.linear(x / s.to(x.dtype), w).to(x32.dtype) * s.to(x32.dtype)


class EquivariantLinear(nn.Module):
    """y_k = W_k x_k for every kind k (+ b for the even channels). Several projections of one input (q | k | v | gates, the factors of a product, the up and
    gate halves of a SwiGLU) are one EquivariantLinear whose outputs the reader splits: one matrix product per kind.

    Args:
        irreps_in, irreps_out: the channels of every kind (a kind of the output needs the same kind in the input)
        bias: a bias on the even channels
        init: "default" (lecun normal) or "final" (zeros)
    """

    def __init__(self, irreps_in, irreps_out, bias: bool = True, init: str = "default") -> None:
        super().__init__()
        self.irreps_in, self.irreps_out = Irreps.of(irreps_in), Irreps.of(irreps_out)
        for kind in ("even", "odd", "polar", "axial"):
            c_in, c_out = getattr(self.irreps_in, kind), getattr(self.irreps_out, kind)
            if c_out and not c_in:
                raise ValueError(f"the output has {kind} channels but the input none (a linear map cannot change the kind)")
            w = torch.zeros(c_out, c_in) if init == "final" else torch.randn(c_out, c_in) / math.sqrt(max(c_in, 1))
            setattr(self, f"weight_{kind}", nn.Parameter(w) if c_out else None)
        self.bias = nn.Parameter(torch.zeros(self.irreps_out.even)) if bias and self.irreps_out.even else None

    def kinds(self, s, v, scaled: bool = False):
        """-> (even, odd, polar, axial) of the output (None for a kind without channels)"""
        lin = scaled_linear if scaled else F.linear
        out = []
        for x, kind in zip(split(s, v, self.irreps_in), ("even", "odd", "polar", "axial")):
            w = getattr(self, f"weight_{kind}")
            out.append(None if w is None else lin(x, w))
        if self.bias is not None:
            out[0] = out[0] + self.bias
        return tuple(out)

    def forward(self, s, v=None, scaled: bool = False) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        e, o, p, a = self.kinds(s, v, scaled)
        return join(e, o), join(p, a)


class RMSNorm(nn.Module):
    """every kind divided by its RMS over the channels (the vectors: the root of the mean of the squared lengths), in float32, no learned scale. Not centred: the
    mean over the channels of pseudoscalars or vectors is their common mode (a handedness, a shared direction). eps_odd (odd, polar, axial) is large: the odd
    features can be all zero, and the gradient of x / sqrt(mean(x^2) + eps) at 0 is 1 / sqrt(eps)."""

    def __init__(self, irreps, eps: float = 1e-5, eps_odd: float = 1e-3) -> None:
        super().__init__()
        self.irreps, self.eps, self.eps_odd = Irreps.of(irreps), eps, eps_odd

    def forward(self, s, v=None):
        e, o, p, a = split(s, v, self.irreps)
        f32 = lambda x: x.to(torch.promote_types(x.dtype, torch.float32))
        rms = lambda x, eps: f32(x) * torch.rsqrt(f32(x).square().mean(-1, keepdim=True) + eps)
        vrms = lambda x: f32(x) * torch.rsqrt(f32(x).square().sum(-2, keepdim=True).mean(-1, keepdim=True) + self.eps_odd)
        e, o = (rms(x, eps) if x is not None else None for x, eps in ((e, self.eps), (o, self.eps_odd)))
        p, a = (vrms(x) if x is not None else None for x in (p, a))
        dt_s, dt_v = (s.dtype if s is not None else None), (v.dtype if v is not None else None)
        s, v = join(e, o), join(p, a)
        return (s.to(dt_s) if s is not None else None), (v.to(dt_v) if v is not None else None)


class NormLinear(nn.Module):
    """RMSNorm then EquivariantLinear: how a layer reads a stream it does not own (a condition, the stream of another scale)"""

    def __init__(self, irreps_in, irreps_out, bias: bool = True) -> None:
        super().__init__()
        self.norm, self.linear = RMSNorm(irreps_in), EquivariantLinear(irreps_in, irreps_out, bias)

    def forward(self, s, v=None):
        return self.linear(*self.norm(s, v))


def _dot(u, w):
    return (u * w).sum(-2)


def _cross(u, w):
    return torch.linalg.cross(u, w, dim=-2)


# the products of the factors a, b (and a third polar vector c for the signed volume): (kind out, kind of a, kind of b, function)
PRODUCTS = [
    ("even", "even", "even", lambda a, b, c: a * b),
    ("even", "odd", "odd", lambda a, b, c: a * b),
    ("even", "polar", "polar", lambda a, b, c: _dot(a, b)),
    ("even", "axial", "axial", lambda a, b, c: _dot(a, b)),
    ("odd", "odd", "even", lambda a, b, c: a * b),
    ("odd", "polar", "axial", lambda a, b, c: _dot(a, b)),
    ("odd", "polar", "polar", lambda a, b, c: _dot(a, _cross(b, c))),          # the signed volume
    ("polar", "even", "polar", lambda a, b, c: gate(b, a)),
    ("polar", "odd", "axial", lambda a, b, c: gate(b, a)),
    ("polar", "polar", "axial", lambda a, b, c: _cross(a, b)),
    ("axial", "even", "axial", lambda a, b, c: gate(b, a)),
    ("axial", "odd", "polar", lambda a, b, c: gate(b, a)),
    ("axial", "polar", "polar", lambda a, b, c: _cross(a, b)),
    ("axial", "axial", "axial", lambda a, b, c: _cross(a, b)),
]
KINDS = ("even", "odd", "polar", "axial")


class GeometricProduct(nn.Module):
    """the products of two projections a, b of the input (and of a third polar projection c, the signed volume), `channels` channels each, collected per kind of
    the output, normalised and mixed: linear_abc -> products -> RMSNorm -> linear_out. Only the products of the kinds of irreps_out are built, and only the
    projections they read.

    Args:
        irreps: the channels of the input (normalised by the caller)
        channels: channels of every product
        irreps_out: the channels of the output (default: irreps)
    """

    def __init__(self, irreps, channels: int, irreps_out=None) -> None:
        super().__init__()
        self.irreps = Irreps.of(irreps)
        out = Irreps.of(irreps_out) if irreps_out is not None else self.irreps
        self.terms = [t for t in PRODUCTS if getattr(out, t[0]) and getattr(self.irreps, t[1]) and getattr(self.irreps, t[2])]
        self.volume = any(t[0] == "odd" and t[1] == t[2] == "polar" for t in self.terms)
        self.a = [k for k in KINDS if any(t[1] == k for t in self.terms)]
        self.b = [k for k in KINDS if any(t[2] == k for t in self.terms)]
        self.channels = channels
        width = {k: channels * ((k in self.a) + (k in self.b) + (k == "polar" and self.volume)) for k in KINDS}
        self.linear_abc = EquivariantLinear(self.irreps, Irreps(**width))
        counts = {k: channels * sum(t[0] == k for t in self.terms) for k in KINDS}
        self.irreps_products = Irreps(**counts)
        self.norm = RMSNorm(self.irreps_products)
        self.linear_out = EquivariantLinear(self.irreps_products, out, bias=bool(out.even))

    def forward(self, s, v):
        c = self.channels
        a, b, cv = {}, {}, None
        for kind, x in zip(KINDS, self.linear_abc.kinds(s, v)):
            if x is None:
                continue
            parts = x.split(c, -1)
            i = 0
            if kind in self.a:
                a[kind], i = parts[i], i + 1
            if kind in self.b:
                b[kind], i = parts[i], i + 1
            if kind == "polar" and self.volume:
                cv = parts[i]
        out = {k: [] for k in KINDS}
        for kind, ka, kb, fn in self.terms:
            out[kind].append(fn(a[ka], b[kb], cv))
        s_p, v_p = join(*(join(*out[k]) for k in ("even", "odd"))), join(*(join(*out[k]) for k in ("polar", "axial")))
        return self.linear_out(*self.norm(s_p, v_p))


class Transition(nn.Module):
    """SwiGLU of the stream: even: silu(u) * g; odd: u * silu(g); vectors: u * silu(g) (g from the even channels: the kind is kept), then linear_down. linear_up:
    one projection, its even output u_even | g_even | g_odd | g_polar | g_axial. The hidden layer in float32, the down projection overflow-safe (scaled_linear).

    Args:
        irreps: the channels of the stream
        expansion: the hidden width of every kind / its channels (rounded to multiples of HIDDEN_ALIGN)
    """

    def __init__(self, irreps, expansion: float = 8 / 3) -> None:
        super().__init__()
        self.irreps = Irreps.of(irreps)
        rnd = lambda c: max(HIDDEN_ALIGN, int(round(expansion * c / HIDDEN_ALIGN)) * HIDDEN_ALIGN) if c else 0
        self.hidden = Irreps(*(rnd(getattr(self.irreps, k)) for k in KINDS))
        h = self.hidden
        self.linear_up = EquivariantLinear(self.irreps, Irreps(h.even + h.even + h.odd + h.polar + h.axial, h.odd, h.polar, h.axial), bias=False)
        self.linear_down = EquivariantLinear(self.hidden, self.irreps, bias=False)

    def forward(self, s, v):
        h = self.hidden
        f32 = lambda x: x.to(torch.promote_types(x.dtype, torch.float32)) if x is not None else None
        e, o, p, a = (f32(x) for x in self.linear_up.kinds(s, v))
        u, ge, go, gp, ga = e.split([h.even, h.even, h.odd, h.polar, h.axial], -1)
        s_h = join(F.silu(u) * ge, o * F.silu(go) if h.odd else None)
        v_h = join(gate(p, F.silu(gp)) if h.polar else None, gate(a, F.silu(ga)) if h.axial else None)
        return self.linear_down(s_h, v_h, scaled=True)
