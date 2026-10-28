"""The equivariant transformer of every scale: a Stack of EquivariantBlocks."""
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from Pomelo.models.primitives.attention import EquivariantAttention, Geometry
from Pomelo.models.primitives.layers import GeometricProduct, EquivariantRMSNorm, EquivariantTransition

W0, W_MAX_LOG = 0.05, math.log(40.0)   # the distance weight of the attention at the start, its largest value W0 * 40


def checkpointed(block, *args):
    """activation-checkpointed block(*args) (the blocks use no randomness: the RNG state is not saved)"""
    return checkpoint(block, *args, use_reentrant=False, preserve_rng_state=False)


def call(block, *args):
    """block(*args) (without checkpointing)"""
    return block(*args)


class Stack(nn.Module):
    """no_blocks copies of a block, applied in sequence. The first n_state arguments are the state that every block updates and returns; the rest go unchanged
    to every block. While gradients are on, every block runs through self.call or (checkpoint) self.checkpointed: both compiled by Pomelo.prepare_training,
    shared by all the blocks of all the stacks (one graph per input shape); without gradients eager."""

    checkpoint = False
    checkpointed = staticmethod(checkpointed)
    call = staticmethod(call)

    def __init__(self, block, no_blocks: int, *args, n_state: int = 1, **kwargs) -> None:
        super().__init__()
        self.n_state = n_state
        self.blocks = nn.ModuleList([block(*args, **kwargs) for _ in range(no_blocks)])

    def run_block(self, index: int, *args):
        block = self.blocks[index]
        if not torch.is_grad_enabled():
            return block(*args)
        if self.checkpoint:
            return self.checkpointed(block, *args)
        return self.call(block, *args)

    def forward(self, *args):
        state = args[:self.n_state]
        rest = args[self.n_state:]
        for i in range(len(self.blocks)):
            out = self.run_block(i, *state, *rest)
            state = out if self.n_state > 1 else (out,)
        return state if self.n_state > 1 else state[0]


class EquivariantBlock(nn.Module):
    """x += norm_out(f(norm_in(x))) for f the geometric product, the attention and the transition, every kind of x apart (Peri-LN: the input and the output of
    every sublayer normalised; the scales of the output norms start at 0: the block starts as the identity). The distance weights of the attention:
    w_h = W0 exp(dist_log_h)."""

    def __init__(self, mult, heads: int, head, width_product: int, rope_res: int, rope_chain: int, chain_codes: int, direction_length: float) -> None:
        super().__init__()
        self.norm_product = EquivariantRMSNorm(mult)
        self.product = GeometricProduct(mult, width_product)
        self.norm_product_out = EquivariantRMSNorm(mult, weight_init=0.0)
        self.norm_attention = EquivariantRMSNorm(mult)
        self.attention = EquivariantAttention(mult, heads, head, rope_res, rope_chain, chain_codes, direction_length)
        self.norm_attention_out = EquivariantRMSNorm(mult, weight_init=0.0)
        self.norm_transition = EquivariantRMSNorm(mult)
        self.transition = EquivariantTransition(mult)
        self.norm_transition_out = EquivariantRMSNorm(mult, weight_init=0.0)
        self.dist_log = nn.Parameter(torch.zeros(heads))

    def forward(self, x0e, x0o, x1o, x1e, pos: torch.Tensor, geo: Geometry):
        """the four kinds [S, N, ...], pos [S, N, 3] (centred) -> the four kinds"""
        w = (W0 * torch.exp(self.dist_log.clamp(max=W_MAX_LOG)))[None].expand(pos.shape[0], -1)
        # the geometric product
        d0e, d0o, d1o, d1e = self.norm_product_out(*self.product(*self.norm_product(x0e, x0o, x1o, x1e)))
        x0e = x0e + d0e
        x0o = x0o + d0o
        x1o = x1o + d1o
        x1e = x1e + d1e
        # the attention
        d0e, d0o, d1o, d1e = self.norm_attention_out(*self.attention(*self.norm_attention(x0e, x0o, x1o, x1e), pos, w, geo))
        x0e = x0e + d0e
        x0o = x0o + d0o
        x1o = x1o + d1o
        x1e = x1e + d1e
        # the transition
        d0e, d0o, d1o, d1e = self.norm_transition_out(*self.transition(*self.norm_transition(x0e, x0o, x1o, x1e)))
        x0e = x0e + d0e
        x0o = x0o + d0o
        x1o = x1o + d1o
        x1e = x1e + d1e
        return x0e, x0o, x1o, x1e


class EquivariantTransformer(Stack):
    """the transformer of one scale: (x0e, x0o, x1o, x1e [S, N, ...], pos [S, N, 3], geo) -> (x0e, x0o, x1o, x1e)

    Args:
        mult: the channels of every kind of the stream
        heads, head, rope_res, rope_chain, chain_codes, direction_length: the attention (EquivariantAttention)
        width_product: the channels of every product of the GeometricProduct
        no_blocks: the number of blocks
    """

    def __init__(self, mult, heads: int, head, width_product: int, rope_res: int, rope_chain: int, chain_codes: int, direction_length: float,
                 no_blocks: int) -> None:
        super().__init__(EquivariantBlock, no_blocks, mult, heads, head, width_product, rope_res, rope_chain, chain_codes, direction_length, n_state=4)
