"""Batched gathers and scatters between the scales (atoms, fragments, conformers) and over the bonds.

The data of every structure has a leading batch dimension G; the noisy samples a leading S. G = S (every sample of its own structure) or G = 1 (every sample of
one structure: the index broadcast over the samples). An index tensor idx [G, N] names, for every row of the fine side, a row of the coarse side (atom ->
fragment, fragment -> conformer, a bond -> its atom). Scatters run in float32 (atomic adds of half precision lose digits).
"""
import torch


def _expand(idx: torch.Tensor, x: torch.Tensor, dim_rows: int = 1) -> torch.Tensor:
    """idx [G, N] -> [B, N, *x.shape[2:]] (B = x.shape[0]; G = 1 broadcast)"""
    b, n = max(x.shape[0], idx.shape[0]), idx.shape[1]
    return idx.reshape(idx.shape[0], n, *([1] * (x.dim() - 2))).expand(b, n, *x.shape[2:])


def gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x [B, M, ...] (B = 1 or the batch of idx), idx [G, N] -> [max(B, G), N, ...]: row idx[g, n] of x for every n"""
    b = max(x.shape[0], idx.shape[0])
    return torch.gather(x.expand(b, *x.shape[1:]), 1, _expand(idx, x))


def scatter_sum(x: torch.Tensor, idx: torch.Tensor, m: int, weight: torch.Tensor = None) -> torch.Tensor:
    """x [B, N, ...], idx [G, N], weight [G, N] (None: 1) -> [B, m, ...]: the (weighted) sum of the rows of x on every target row, float32"""
    x = x.to(torch.promote_types(x.dtype, torch.float32))
    if weight is not None:
        x = x * weight.to(x.dtype).reshape(*weight.shape, *([1] * (x.dim() - 2)))
    b = max(x.shape[0], idx.shape[0])
    x = x.expand(b, *x.shape[1:])
    return x.new_zeros(b, m, *x.shape[2:]).scatter_add_(1, _expand(idx, x), x)


def scatter_mean(x: torch.Tensor, idx: torch.Tensor, m: int, mask: torch.Tensor) -> torch.Tensor:
    """x [B, N, ...], idx [G, N], mask [G, N] -> [B, m, ...]: the mean over the real rows of every target row (0 without any), float32"""
    cnt = scatter_sum(mask[..., None], idx, m, None)[..., 0].clamp(min=1)                       # [G, m]
    s = scatter_sum(x, idx, m, mask)
    return s / cnt.reshape(*cnt.shape, *([1] * (s.dim() - 2)))


def count(idx: torch.Tensor, m: int, mask: torch.Tensor) -> torch.Tensor:
    """[G, m]: the number of real rows of every target row"""
    return scatter_sum(mask[..., None], idx, m, None)[..., 0]
