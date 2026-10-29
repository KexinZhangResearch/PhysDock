"""O(3)-equivariant layers on the four kinds of features, passed as four tensors in this order:

    x0e [..., N, C_0e] scalars,  x0o [..., N, C_0o] pseudoscalars,  x1o [..., N, 3, C_1o] polar vectors,  x1e [..., N, 3, C_1e] axial vectors

(None for a kind without channels). The channels of the kinds come as a dict {"0e": .., "0o": .., "1o": .., "1e": ..} (the configs). The layers keep every
kind (parity-equivariant by construction):

* a linear map mixes the channels of one kind only, the three components of a vector sharing the weights; there are no biases;
* only 0e goes through a non-linearity; the other kinds are scaled by gates computed from 0e;
* information moves between the kinds only through products (GeometricProduct): odd x odd = even, polar x axial = polar, ...

The norms (EquivariantRMSNorm) have no learned scale: every norm feeds a linear map, whose weights hold it.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN_RANGE = 64.0     # scaled_linear: the input brought to at most this in magnitude before a half-precision matrix product
HIDDEN_ALIGN = 16       # the hidden widths of the transition: multiples of this (aligned matrix products)


def f32(x):
    """x in at least float32 (None stays None)"""
    if x is None:
        return None
    return x.to(torch.promote_types(x.dtype, torch.float32))


def gate(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """a feature scaled per channel by g [..., C]: x [..., C] or vectors x [..., 3, C]"""
    if x.dim() == g.dim() + 1:
        return x * g.unsqueeze(-2)
    return x * g


def dot(u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """the dot product of vectors [..., 3, C] -> [..., C]"""
    return (u * w).sum(-2)


def cross(u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """the cross product of vectors [..., 3, C] -> [..., 3, C]"""
    return torch.linalg.cross(u, w, dim=-2)


def scaled_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """F.linear(x, w) computed as F.linear(x / s, w) * s with s a power of two (no gradient) that brings max |x| to at most HIDDEN_RANGE: the same value and
    gradient in exact arithmetic, but under float16 autocast the product cannot overflow however large x grows (the hidden layer of the SwiGLU is quadratic in
    its input); the output in float32"""
    with torch.no_grad():
        m = x.detach().abs().amax().float()
        s = torch.exp2(torch.ceil(torch.log2(m.clamp(min=1e-30) / HIDDEN_RANGE))).clamp(min=1.0)
    y = F.linear(x / s.to(x.dtype), w)
    return f32(y) * s


def weight(c_in: int, c_out: int):
    """a weight matrix [c_out, c_in] (lecun normal), None without output channels"""
    if not c_out:
        return None
    if not c_in:
        raise ValueError("a linear map cannot change the kind: output channels of a kind without input channels")
    return nn.Parameter(torch.randn(c_out, c_in) / math.sqrt(c_in))


def linear(x, w, scaled: bool = False):
    """F.linear(x, w) (scaled: scaled_linear), None without the weight"""
    if w is None:
        return None
    if scaled:
        return scaled_linear(x, w)
    return F.linear(x, w)


class EquivariantLinear(nn.Module):
    """x_k -> W_k x_k for every kind, no bias. Several projections of one input (q | k | v | gates, the factors of a product, the up and gate halves of a SwiGLU)
    are one EquivariantLinear whose outputs the reader splits: one matrix product per kind.

    Args:
        mult_in, mult_out: the channels of every kind (a kind of the output needs the same kind in the input)
        scaled: every product overflow-safe under float16 (scaled_linear), the output in float32
    """

    def __init__(self, mult_in, mult_out, scaled: bool = False) -> None:
        super().__init__()
        self.scaled = scaled
        self.weight_0e = weight(mult_in.get("0e", 0), mult_out.get("0e", 0))
        self.weight_0o = weight(mult_in.get("0o", 0), mult_out.get("0o", 0))
        self.weight_1o = weight(mult_in.get("1o", 0), mult_out.get("1o", 0))
        self.weight_1e = weight(mult_in.get("1e", 0), mult_out.get("1e", 0))

    def forward(self, x0e, x0o=None, x1o=None, x1e=None):
        y0e = linear(x0e, self.weight_0e, self.scaled)
        y0o = linear(x0o, self.weight_0o, self.scaled)
        y1o = linear(x1o, self.weight_1o, self.scaled)
        y1e = linear(x1e, self.weight_1e, self.scaled)
        return y0e, y0o, y1o, y1e


def scalar_rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """scalars [..., C] divided by their RMS over the channels, times the scale w [C], in float32 (also the output: the gradient of the output of a residual
    branch is the gradient of the stream, which would overflow float16 at the loss scale)"""
    u = f32(x)
    return u * torch.rsqrt(u.square().mean(-1, keepdim=True) + eps) * w


def vector_rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """vectors [..., 3, C] divided by the root of the mean over the channels of their squared lengths, times the scale w [C], in float32"""
    u = f32(x)
    return u * torch.rsqrt(u.square().sum(-2, keepdim=True).mean(-1, keepdim=True) + eps) * w


def norm_weight(c: int, value: float):
    """a learned scale per channel [c] (all value), None without channels"""
    if not c:
        return None
    return nn.Parameter(torch.full((c,), float(value)))


class EquivariantRMSNorm(nn.Module):
    """every kind divided by its RMS over the channels, then times a learned scale per channel (weight_0e .. weight_1e, the vector components of a channel
    sharing it). Not centred: the mean over the channels of pseudoscalars or vectors is their common mode (a handedness, a shared direction). eps_odd (0o, 1o,
    1e) is large: the odd features can be all zero, and the gradient of x / sqrt(mean(x^2) + eps) at 0 is 1 / sqrt(eps).

    Args:
        mult: the channels of every kind (a kind without channels: None out)
        weight_init: the initial scale (0: the output norm of a residual branch, which then starts at 0)
    """

    def __init__(self, mult, weight_init: float = 1.0, eps: float = 1e-5, eps_odd: float = 1e-3) -> None:
        super().__init__()
        self.weight_0e = norm_weight(mult.get("0e", 0), weight_init)
        self.weight_0o = norm_weight(mult.get("0o", 0), weight_init)
        self.weight_1o = norm_weight(mult.get("1o", 0), weight_init)
        self.weight_1e = norm_weight(mult.get("1e", 0), weight_init)
        self.eps = eps
        self.eps_odd = eps_odd

    def forward(self, x0e, x0o=None, x1o=None, x1e=None):
        y0e = scalar_rms(x0e, self.weight_0e, self.eps) if self.weight_0e is not None else None
        y0o = scalar_rms(x0o, self.weight_0o, self.eps_odd) if self.weight_0o is not None else None
        y1o = vector_rms(x1o, self.weight_1o, self.eps_odd) if self.weight_1o is not None else None
        y1e = vector_rms(x1e, self.weight_1e, self.eps_odd) if self.weight_1e is not None else None
        return y0e, y0o, y1o, y1e


class EquivariantNormLinear(nn.Module):
    """EquivariantRMSNorm then EquivariantLinear: how a layer reads a stream it does not own (a condition, the stream of another scale)"""

    def __init__(self, mult_in, mult_out) -> None:
        super().__init__()
        self.norm = EquivariantRMSNorm(mult_in)
        self.linear = EquivariantLinear(mult_in, mult_out)

    def forward(self, x0e, x0o=None, x1o=None, x1e=None):
        return self.linear(*self.norm(x0e, x0o, x1o, x1e))


class GeometricProduct(nn.Module):
    """the products of two projections a, b of the (normalised) input and of a third polar projection c, `width` channels each, normalised and mixed into the
    output (the layer that moves information between the kinds):

        0e   a0e * b0e,  a0o * b0o,  a1o . b1o,  a1e . b1e
        0o   a0o * b0e,  a1o . b1e,  a1o . (b1o x c1o)  (the signed volume)
        1o   a0e * b1o,  a0o * b1e,  a1o x b1e
        1e   a0e * b1e,  a0o * b1o,  a1o x b1o,  a1e x b1e

    Args:
        mult: the channels of the input (all four kinds)
        width: the channels of every product
        mult_out: the channels of the output (default: mult)
    """

    def __init__(self, mult, width: int, mult_out=None) -> None:
        super().__init__()
        if mult_out is None:
            mult_out = mult
        self.width = width
        self.linear_abc = EquivariantLinear(mult, {"0e": 2 * width, "0o": 2 * width, "1o": 3 * width, "1e": 2 * width})
        products = {"0e": 4 * width, "0o": 3 * width, "1o": 3 * width, "1e": 4 * width}
        products_used = {"0e": products["0e"] if mult_out.get("0e") else 0, "0o": products["0o"] if mult_out.get("0o") else 0,
                         "1o": products["1o"] if mult_out.get("1o") else 0, "1e": products["1e"] if mult_out.get("1e") else 0}
        self.norm = EquivariantRMSNorm(products_used)                                             # the products of the kinds of the output
        self.linear_out = EquivariantLinear(products, mult_out)

    def forward(self, x0e, x0o, x1o, x1e):
        p0e, p0o, p1o, p1e = self.linear_abc(x0e, x0o, x1o, x1e)
        a0e, b0e = p0e.split(self.width, -1)
        a0o, b0o = p0o.split(self.width, -1)
        a1o, b1o, c1o = p1o.split(self.width, -1)
        a1e, b1e = p1e.split(self.width, -1)
        y0e = torch.cat([a0e * b0e, a0o * b0o, dot(a1o, b1o), dot(a1e, b1e)], -1)
        y0o = torch.cat([a0o * b0e, dot(a1o, b1e), dot(a1o, cross(b1o, c1o))], -1)
        y1o = torch.cat([gate(b1o, a0e), gate(b1e, a0o), cross(a1o, b1e)], -1)
        y1e = torch.cat([gate(b1e, a0e), gate(b1o, a0o), cross(a1o, b1o), cross(a1e, b1e)], -1)
        return self.linear_out(*self.norm(y0e, y0o, y1o, y1e))


def hidden_width(c: int, expansion: float) -> int:
    """round(expansion * c) to a multiple of HIDDEN_ALIGN"""
    return max(HIDDEN_ALIGN, int(round(expansion * c / HIDDEN_ALIGN)) * HIDDEN_ALIGN)


class EquivariantTransition(nn.Module):
    """SwiGLU of the stream: 0e: silu(u) * g; the other kinds: u * silu(g), the gates g from 0e (the kind is kept); then linear_down. linear_up: one projection
    per kind, its 0e output u | g_0e | g_0o | g_1o | g_1e. The hidden layer in float32, the down projection overflow-safe (scaled_linear).

    The 0e output is split first and every column range promoted on its own: f32 of the whole [..., 2 h0e + h0o + h1o + h1e] would copy it once to float32 and
    the four kinds of the hidden layer to float32 as well (a third more time than the same arithmetic on the slices, which the compiler fuses into one pass).

    Args:
        mult: the channels of the stream (all four kinds)
        expansion: the hidden width of every kind / its channels (rounded to multiples of HIDDEN_ALIGN)
    """

    def __init__(self, mult, expansion: float = 8 / 3) -> None:
        super().__init__()
        self.h0e = hidden_width(mult["0e"], expansion)
        self.h0o = hidden_width(mult["0o"], expansion)
        self.h1o = hidden_width(mult["1o"], expansion)
        self.h1e = hidden_width(mult["1e"], expansion)
        self.linear_up = EquivariantLinear(mult, {"0e": 2 * self.h0e + self.h0o + self.h1o + self.h1e, "0o": self.h0o, "1o": self.h1o, "1e": self.h1e})
        self.linear_down = EquivariantLinear({"0e": self.h0e, "0o": self.h0o, "1o": self.h1o, "1e": self.h1e}, mult, scaled=True)

    def forward(self, x0e, x0o, x1o, x1e):
        u0e, u0o, u1o, u1e = self.linear_up(x0e, x0o, x1o, x1e)
        u0e, g0e, g0o, g1o, g1e = u0e.split([self.h0e, self.h0e, self.h0o, self.h1o, self.h1e], -1)
        h0e = gate(F.silu(f32(u0e)), g0e)
        h0o = gate(f32(u0o), F.silu(f32(g0o)))
        h1o = gate(f32(u1o), F.silu(f32(g1o)))
        h1e = gate(f32(u1e), F.silu(f32(g1e)))
        return self.linear_down(h0e, h0o, h1o, h1e)
