"""The feed-forward layer of the typed streams: TypedTransition. Torch only, parity-equivariant by construction (see irreps.py for the rules)."""
import torch.nn as nn
import torch.nn.functional as F

from PhysDock.pomelo.primitives import geometry as G
from PhysDock.pomelo.primitives.irreps import Feats, Mult, TypedLinear, TypedNorm, linear_many


MERGE_W13 = False           # w1 and w3 of the 0e channels as one matrix product: off, 5 ms faster per step apart (the merged backward concatenates the gradients)


class TypedTransition(nn.Module):
    """SwiGLU feed-forward of a feature set. "0e": w2(silu(w1 x) * w3 x), the usual one, from the "0e" channels alone. The other kinds: w2_k((w1_k x_k) * silu(g_k(x_0e))),
    a hidden layer of the same kind scaled by a gate that the even channels compute (the kind is kept): the scalars set the size of every vector channel. forward(x) is the
    update."""

    def __init__(self, mult: Mult, expansion: float = 8 / 3, zero_init: bool = False, align: Mult = None) -> None:
        """align {kind: multiple}: the hidden width of a kind rounded to the nearest multiple (default None: round(expansion * C), the trained presets)"""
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
        if MERGE_W13:
            u, b = linear_many(x, [self.w1, self.w3])                                  # w3 reads the 0e channels: in the matrix product of w1's
            b = b["0e"]
        else:
            u, b = self.w1(x), self.w3(x["0e"])
        b = b.split(list(self.hidden.values()), dim=-1)
        h = {}
        for (k, _), bk in zip(self.hidden.items(), b):
            h[k] = F.silu(u[k]) * bk if k == "0e" else G.scale(u[k], k, F.silu(bk), "0e")[0]
        return self.w2(h)
