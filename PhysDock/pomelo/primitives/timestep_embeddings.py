"""The time embedding of Pomelo's DiT blocks."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimestepEmbeddings(nn.Module):
    """PhysDock's TimestepEmbeddings (PhysDock.models.primitives.timestep_embeddings): 256 sinusoidal features of the noise conditioning (frequencies up to 1), a
    two-layer SiLU MLP to c_t.

    Args:
        c_t: output channels
    """

    def __init__(self, c_t: int) -> None:
        super().__init__()
        self.linear_1, self.linear_2 = nn.Linear(256, c_t), nn.Linear(c_t, c_t)
        self.freqs = nn.Buffer(torch.exp(-math.log(10000) * torch.arange(128) / 128), persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t [B] (the noise conditioning) -> [B, c_t]"""
        a = t[:, None] * self.freqs.to(t.dtype)
        return self.linear_2(F.silu(self.linear_1(torch.cat([torch.cos(a), torch.sin(a)], -1))))
