"""The equivariant transformer of every scale: a Stack of EquivariantBlocks."""
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from Pomelo.models.primitives.attention import EquivariantAttention, Geometry
from Pomelo.models.primitives.layers import GeometricProduct, Irreps, RMSNorm, Transition, gate

W0, W_MAX_LOG = 0.05, math.log(40.0)   # the distance weight of the attention at the start, its largest value W0 * 40


class Stack(nn.Module):
    """no_blocks copies of a block, applied in sequence. The first n_state arguments are the state that every block updates and returns; the rest go unchanged
    to every block. prepare(): while gradients are on, every block runs compiled (torch.compile; mode "reduce-overhead": CUDA graphs) and optionally
    activation-checkpointed; without gradients eager."""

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


class EquivariantBlock(nn.Module):
    """(s, v) += gamma * norm(f(norm(s, v))) for f the geometric product, the attention and the transition (Peri-LN: the input and the output of every sublayer
    normalised; gamma per channel, 0 at the start: the block starts as the identity). The distance weights of the attention: w_h = W0 exp(dist_log_h)."""

    def __init__(self, irreps, heads: int, head, c_product: int, rope_res: int, rope_chain: int, chain_codes: int, direction_length: float) -> None:
        super().__init__()
        self.irreps = Irreps.of(irreps)
        self.norm = RMSNorm(self.irreps)
        self.product = GeometricProduct(self.irreps, c_product)
        self.attention = EquivariantAttention(self.irreps, heads, head, rope_res, rope_chain, chain_codes, direction_length)
        self.transition = Transition(self.irreps)
        self.gamma_s = nn.Parameter(torch.zeros(3, self.irreps.scalars))
        self.gamma_v = nn.Parameter(torch.zeros(3, self.irreps.vectors))
        self.dist_log = nn.Parameter(torch.zeros(heads))

    def forward(self, s, v, pos: torch.Tensor, geo: Geometry):
        """s [S, N, scalars], v [S, N, 3, vectors], pos [S, N, 3] (centred) -> s, v"""
        w = (W0 * torch.exp(self.dist_log.clamp(max=W_MAX_LOG)))[None].expand(pos.shape[0], -1)
        sublayers = (self.product, lambda s_, v_: self.attention(s_, v_, pos, w, geo), self.transition)
        for i, f in enumerate(sublayers):
            ds, dv = self.norm(*f(*self.norm(s, v)))
            s, v = s + ds * self.gamma_s[i], v + gate(dv, self.gamma_v[i])
        return s, v


class EquivariantTransformer(Stack):
    """the transformer of one scale: (s [S, N, scalars], v [S, N, 3, vectors], pos [S, N, 3], geo) -> (s, v)

    Args:
        irreps: the channels of the stream
        heads, head, rope_res, rope_chain, chain_codes, direction_length: the attention (EquivariantAttention)
        c_product: the channels of every product of the GeometricProduct
        no_blocks: the number of blocks
    """

    def __init__(self, irreps, heads: int, head, c_product: int, rope_res: int, rope_chain: int, chain_codes: int, direction_length: float,
                 no_blocks: int) -> None:
        super().__init__(EquivariantBlock, no_blocks, irreps, heads, head, c_product, rope_res, rope_chain, chain_codes, direction_length, n_state=2)
