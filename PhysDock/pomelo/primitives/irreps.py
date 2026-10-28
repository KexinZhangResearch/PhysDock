"""Typed feature sets and the layers that keep them O(3)-equivariant (rotations, translations, reflections).

A feature set is a dict {kind: tensor} with the kinds of geometry.py ("0e", "0o", "1o", "1e"); the tensors are [..., C_kind] for the scalars and
[..., 3, C_kind] for the vectors (the channels last for every kind). `mult` (a dict {kind: C_kind}) is the number of channels of every kind. A representation
of the model (PhysDock.pomelo.model) is named by its scale and kind (atom_0e, frag_1o, conf_0o: named / kinds convert). The rules that make a layer
parity-equivariant:

* a linear map mixes the channels of one kind only (0e with 0e, 0o with 0o, ...; the three components of a vector share the weights);
* only the "0e" channels have a bias, and only they, together with the function of the length of a vector, go through a non-linearity or a softmax;
* the other kinds are scaled by a "0e" gate (the kind is kept), or multiplied with each other by the products of geometry.py (the kinds combine by
  the parity rule), so that information moves between kinds only through products;
* the scales of the normalisation are "0e" numbers (the RMS of a pseudoscalar or of the lengths of vectors is even).

Every norm is an RMS norm without a learned scale (TypedRMSNorm): it always feeds a linear map, whose weights hold the scale (W diag(g) = W'), so the scale would
only be a second parametrisation of the same function.
"""
import math
from typing import Dict, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from PhysDock.pomelo.primitives import geometry as G

Feats = Dict[str, torch.Tensor]
Mult = Mapping[str, int]


def add(a: Feats, b: Feats) -> Feats:
    """residual connection of two feature sets: the kinds of a, plus those of them that b has"""
    return {k: v + b[k] if k in b else v for k, v in a.items()}


def named(scale: str, x: Feats) -> Dict[str, torch.Tensor]:
    """{kind: tensor} -> {scale_kind: tensor} (atom_0e, frag_1o, conf_0o, ...)"""
    return {f"{scale}_{k}": v for k, v in x.items()}


def kinds(scale: str, x: Dict[str, torch.Tensor]) -> Feats:
    """the representations of one scale {scale_kind: tensor} -> {kind: tensor}"""
    p = scale + "_"
    return {k[len(p):]: v for k, v in x.items() if k.startswith(p) and k[len(p):] in G.KINDS}


def width(x: Feats) -> int:
    """the numbers per row of a feature set (a vector channel counts 3)"""
    return sum(v.shape[-1] * (3 if k in G.VECTOR_KINDS else 1) for k, v in x.items())


class TypedLinear(nn.Module):
    """Linear map within every kind: out[k] = W_k in[k] (+ b for "0e" only). A kind of `mult_out` needs the same kind in `mult_in`. A bias on "0o" would break
    the mirror symmetry (a constant is even), one on "1o" / "1e" the rotation symmetry, so there are none. Fused projections (q | k | v | gates, the factors of
    the products, up | gates of the transition) are one TypedLinear whose outputs are split by the reader: one matrix product per kind."""

    def __init__(self, mult_in: Mult, mult_out: Mult, bias: bool = True, zero_init: bool = False) -> None:
        super().__init__()
        self.mult_in, self.mult_out = dict(mult_in), {k: c for k, c in mult_out.items() if c}
        self.weight = nn.ParameterDict()
        for k, c_out in self.mult_out.items():
            c_in = self.mult_in.get(k, 0)
            if not c_in:
                raise ValueError(f"kind {k!r} of the output has no input channels of that kind (a linear map cannot change the kind)")
            self.weight[k] = nn.Parameter(torch.zeros(c_out, c_in) if zero_init else torch.randn(c_out, c_in) / math.sqrt(c_in))
        self.bias = nn.Parameter(torch.zeros(self.mult_out["0e"])) if bias and self.mult_out.get("0e") else None

    def forward(self, x: Feats) -> Feats:
        out = {k: F.linear(x[k], w, self.bias if k == "0e" else None) for k, w in self.weight.items()}
        return out


class TypedRMSNorm(nn.Module):
    """every kind divided by its RMS over the channels (the vectors: by the root of the mean of the squared lengths), in float32, no learned scale (see the module
    docstring). Not centred: the mean over the channels of a pseudoscalar or of vectors is the common mode (a handedness, a shared direction), information.
    `eps_odd` (0o, 1o, 1e) is large on purpose: the odd features can be all zero (no structure yet), and the gradient of x / sqrt(mean(x^2) + eps) at 0 is
    1 / sqrt(eps)."""

    def __init__(self, eps_0e: float = 1e-5, eps_odd: float = 1e-3) -> None:
        super().__init__()
        self.eps_0e, self.eps_odd = eps_0e, eps_odd

    def forward(self, x: Feats) -> Feats:
        out = {}
        for k, v in x.items():
            u = v.to(torch.promote_types(v.dtype, torch.float32))
            ms = u.square().mean(-1, keepdim=True) if k in G.SCALAR_KINDS else u.square().sum(G.COMPONENT_DIM, keepdim=True).mean(-1, keepdim=True)
            out[k] = (u * torch.rsqrt(ms + (self.eps_0e if k == "0e" else self.eps_odd))).to(v.dtype)
        return out


class NormLinear(nn.Module):
    """TypedRMSNorm then TypedLinear: how a layer reads a stream it does not own (a condition, the stream of another scale)"""

    def __init__(self, mult_in: Mult, mult_out: Mult, bias: bool = True) -> None:
        super().__init__()
        self.norm, self.linear = TypedRMSNorm(), TypedLinear(mult_in, mult_out, bias=bias)

    def forward(self, x: Feats) -> Feats:
        return self.linear(self.norm(x))


# The allowed products of the projected features a, b (and a third polar vector c for the signed volume), as (kind out, kinds read of a, kinds read of b, reads c, function).
# Every function is a rule of geometry.py: the kind of its result is the one of the first column (checked by the tests).
TERMS = [
    ("0e", ("0e",), ("0e",), False, lambda a, b, c: G.scale(a["0e"], "0e", b["0e"], "0e")),                          # 0e * 0e
    ("0e", ("0o",), ("0o",), False, lambda a, b, c: G.scale(a["0o"], "0o", b["0o"], "0o")),                          # 0o * 0o = 0e
    ("0e", ("1o",), ("1o",), False, lambda a, b, c: G.dot(a["1o"], "1o", b["1o"], "1o")),                            # 1o . 1o = 0e
    ("0e", ("1e",), ("1e",), False, lambda a, b, c: G.dot(a["1e"], "1e", b["1e"], "1e")),                            # 1e . 1e = 0e
    ("0o", ("0o",), ("0e",), False, lambda a, b, c: G.scale(a["0o"], "0o", b["0e"], "0e")),                          # 0o * 0e = 0o
    ("0o", ("1o",), ("1e",), False, lambda a, b, c: G.dot(a["1o"], "1o", b["1e"], "1e")),                            # 1o . 1e = 0o
    ("0o", ("1o",), ("1o",), True, lambda a, b, c: G.triple(a["1o"], "1o", b["1o"], "1o", c, "1o")),                 # the signed volume = 0o
    ("1o", ("0e",), ("1o",), False, lambda a, b, c: G.scale(b["1o"], "1o", a["0e"], "0e")),                          # 0e * 1o = 1o
    ("1o", ("0o",), ("1e",), False, lambda a, b, c: G.scale(b["1e"], "1e", a["0o"], "0o")),                          # 0o * 1e = 1o
    ("1o", ("1o",), ("1e",), False, lambda a, b, c: G.cross(a["1o"], "1o", b["1e"], "1e")),                          # 1o x 1e = 1o
    ("1e", ("0e",), ("1e",), False, lambda a, b, c: G.scale(b["1e"], "1e", a["0e"], "0e")),                          # 0e * 1e = 1e
    ("1e", ("0o",), ("1o",), False, lambda a, b, c: G.scale(b["1o"], "1o", a["0o"], "0o")),                          # 0o * 1o = 1e
    ("1e", ("1o",), ("1o",), False, lambda a, b, c: G.cross(a["1o"], "1o", b["1o"], "1o")),                          # 1o x 1o = 1e
    ("1e", ("1e",), ("1e",), False, lambda a, b, c: G.cross(a["1e"], "1e", b["1e"], "1e")),                          # 1e x 1e = 1e
]


def select_terms(present, want):
    """the terms whose inputs exist among the kinds `present` and whose output is one of the kinds `want`"""
    return [t for t in TERMS if t[0] in want and set(t[1]) <= set(present) and set(t[2]) <= set(present) and (not t[3] or "1o" in present)]
