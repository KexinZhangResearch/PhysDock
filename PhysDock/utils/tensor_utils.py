# Copyright 2021 AlQuraishi Laboratory, 2021 DeepMind Technologies Limited
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Simplified for PhysDock.
"""Tensor helpers: masks, segment pooling, random rigid augmentation, distograms, weighted rigid alignment."""
from functools import partial

import numpy as np
import torch


def masked_mean(mask, value, dim, eps=1e-9):
    """Mean of value over dim where mask is 1 (mask broadcast to value)."""
    mask = mask.expand(*value.shape)
    return torch.sum(mask * value, dim=dim) / (eps + torch.sum(mask, dim=dim))


def pair_mask(mask: torch.Tensor) -> torch.Tensor:
    """mask: [..., N] -> [..., N, N]"""
    return mask[..., None, :] * mask[..., :, None]


def segment_mean_pool(x: torch.Tensor, segment_sizes: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Mean of consecutive rows per segment: sum(rows) / (size + eps); rows after the last segment are ignored.

    The eps is part of the trained model. Every segment is summed on its own (exact: a running sum has a cancellation error that grows with N).

    Args:
        x: [..., N, C]
        segment_sizes: [S] rows per segment (zeros allowed, sum <= N)

    Returns:
        [..., S, C]
    """
    if x.dim() < 2 or segment_sizes.dim() != 1:
        raise ValueError(f"need x [..., N, C] and segment_sizes [S], got {tuple(x.shape)} and {tuple(segment_sizes.shape)}")
    sizes = segment_sizes.to(device=x.device, dtype=torch.long)
    denom = (sizes[:, None] + eps).to(x.dtype if x.dtype.is_floating_point else torch.float32)
    n_rows, n_seg = x.shape[-2], sizes.shape[0]
    # segment_reduce needs lengths that add up to N: the padding rows form a last segment that is dropped
    lengths = torch.cat([sizes, (n_rows - sizes.sum()).reshape(1)])
    flat = x.reshape(-1, n_rows, x.shape[-1])
    try:
        out = torch.segment_reduce(flat, "sum", lengths=lengths[None].expand(flat.shape[0], -1), axis=1)[:, :n_seg]
    except RuntimeError as e:
        if "negative" in str(e):
            raise ValueError(f"segment sizes add up to more than the number of rows ({n_rows})") from e
        raise
    return out.reshape(*x.shape[:-2], n_seg, x.shape[-1]) / denom


def dict_map(fn, dic, leaf_type):
    return {k: dict_map(fn, v, leaf_type) if type(v) is dict else tree_map(fn, v, leaf_type) for k, v in dic.items()}


def tree_map(fn, tree, leaf_type):
    """Apply fn to every leaf of type leaf_type in nested dicts / lists / tuples."""
    if isinstance(tree, dict):
        return dict_map(fn, tree, leaf_type)
    if isinstance(tree, list):
        return [tree_map(fn, x, leaf_type) for x in tree]
    if isinstance(tree, tuple):
        return tuple(tree_map(fn, x, leaf_type) for x in tree)
    if isinstance(tree, leaf_type):
        return fn(tree)
    return None                                     # other leaves are dropped


tensor_tree_map = partial(tree_map, leaf_type=torch.Tensor)


# ======================================================================================
# random rotations and augmentation (AF3 Alg. 19)
# ======================================================================================
def _uniform_sphere_point_np(size):
    phi = np.random.random(*size) * 2 * np.pi
    theta = np.arccos(np.random.random(*size) * 2 - 1)
    return np.stack([np.cos(phi) * np.sin(theta), np.sin(phi) * np.sin(theta), np.cos(theta)], axis=-1)


def uniform_random_rotation_np(size):
    """Random rotation matrices [*size, 3, 3] (np.random)."""
    e0 = _uniform_sphere_point_np(size)
    e1 = _uniform_sphere_point_np(size)
    e1 = e1 - e0 * np.sum(e1 * e0, axis=-1, keepdims=True)
    e1 = e1 / np.linalg.norm(e1, axis=-1, keepdims=True)
    return np.stack([e0, e1, np.cross(e0, e1)], axis=-2)


def centre_random_augmentation_np_apply(ref_pos: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Rotate and shift (N(0, 1)) every group of points independently.

    ref_pos: [N, 3], group: [N] group index (0 .. G-1) -> [N, 3]
    """
    num_groups = int(group.max()) + 1
    R = uniform_random_rotation_np([num_groups])[group]
    T = np.random.normal(size=[num_groups, 3])[group]
    return np.einsum("xij,xi->xj", R, ref_pos) + T


def _uniform_sphere_point(size, device):
    phi = torch.rand([*size], device=device, dtype=torch.float32) * 2 * torch.pi
    theta = torch.acos(torch.rand([*size], device=device, dtype=torch.float32) * 2 - 1)
    return torch.stack([torch.cos(phi) * torch.sin(theta), torch.sin(phi) * torch.sin(theta), torch.cos(theta)], dim=-1)


def uniform_random_rotation(size, device):
    """Random rotation matrices [*size, 3, 3] (torch RNG)."""
    e0 = _uniform_sphere_point(size, device)
    e1 = _uniform_sphere_point(size, device)
    e1 = e1 - e0 * (e1 * e0).sum(dim=-1, keepdim=True)
    e1 = e1 / torch.norm(e1, dim=-1, keepdim=True)
    return torch.stack([e0, e1, torch.cross(e0, e1, dim=-1)], dim=-2)


def random_rotation(n: int, dtype, device) -> torch.Tensor:
    """n uniformly random proper rotations [n, 3, 3] from unit quaternions, orthogonal to the precision of dtype"""
    w, x, y, z = torch.nn.functional.normalize(torch.randn(n, 4, dtype=dtype, device=device), dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).unflatten(-1, (3, 3))


def group_random_augmentation(pos: torch.Tensor, group: torch.Tensor, mask: torch.Tensor, trans: float = 1.0) -> torch.Tensor:
    """every group of rows on its own (the reference conformers, the chains of a template): centred on its rows in mask, rotated by a random rotation and shifted by
    N(0, trans^2) of its own; 0 at the rows not in mask. pos [N, 3], group [N] (indices < N), mask [N] -> [N, 3], in float32 (float64 kept)"""
    with torch.autocast(pos.device.type, enabled=False):
        pos = pos.to(torch.promote_types(pos.dtype, torch.float32))
        m = mask.to(pos.dtype)
        n = pos.shape[0]
        total = torch.zeros(n, 3, dtype=pos.dtype, device=pos.device).index_add(0, group, pos * m[:, None])
        count = torch.zeros(n, dtype=pos.dtype, device=pos.device).index_add(0, group, m)
        centred = pos - (total / count.clamp(min=1)[:, None])[group]
        shift = torch.randn(n, 3, dtype=pos.dtype, device=pos.device) * trans
        return (torch.einsum("nij,nj->ni", random_rotation(n, pos.dtype, pos.device)[group], centred) + shift[group]) * m[:, None]


def centre_random_augmentation(x: torch.Tensor, atom_mask: torch.Tensor, s: float = 1.0) -> torch.Tensor:
    """Centre on the masked mean, random rotation, random translation N(0, s^2) per sample, in float32 (a bf16
    rotation moves the atoms by ~0.06 Angstrom, the size of the smallest noise level).

    x: [S, N, 3], atom_mask: [N] (or [S, N] / [1, N]: the atoms of every sample) -> [S, N, 3] float32
    """
    with torch.autocast(x.device.type, enabled=False):
        x, atom_mask = x.float(), atom_mask.float()
        m = atom_mask if atom_mask.dim() == 2 else atom_mask[None]
        x = x - torch.sum(x * m[..., None], dim=-2, keepdim=True) / torch.sum(m, dim=-1)[:, None, None]
        R = uniform_random_rotation(x.shape[:-2], device=x.device)
        x = torch.einsum("...ij,...kj->...ki", R, x)
        return x + s * torch.normal(mean=0, std=1, size=x.shape[:-2] + (3,), device=x.device, dtype=x.dtype)[..., None, :]


# ======================================================================================
# masks, distograms, alignment
# ======================================================================================
def dgram_from_positions(pos: torch.Tensor, min_bin: float = 3.25, max_bin: float = 50.75, no_bins: int = 39,
                         inf: float = 1e8) -> torch.Tensor:
    """pos: [..., N, 3] -> one-hot distance bins [..., N, N, no_bins]"""
    dgram = torch.sum((pos[..., None, :] - pos[..., None, :, :]) ** 2, dim=-1, keepdim=True)
    lower = torch.linspace(min_bin, max_bin, no_bins, device=pos.device) ** 2
    upper = torch.cat([lower[1:], lower.new_tensor([inf])], dim=-1)
    return ((dgram > lower) * (dgram < upper)).type(dgram.dtype)


class ProperProcrustes(torch.autograd.Function):
    """H [..., 3, 3] -> the proper rotation U D Vh of H = U S Vh (D = diag(1, 1, sign det(U Vh))), the rotation of weighted Kabsch, with the exact gradient
    in closed form: dR = U X Vh, X_ij = d_j (dA_ij - e_ij dA_ji) / (s_j + e_ij s_i), e_ij = d_i d_j, dA = U^T dH V. torch's SVD backward goes through 1 / (s_i^2 - s_j^2)
    for U and V apart, infinite at two equal singular values (a symmetric configuration of the atoms) although R itself is smooth there: the 1 / (s_i - s_j)
    of U and of V cancel in U D Vh. Here only s_j + e_ij s_i appears, 0 only for degenerate geometry (two vanishing singular values: collinear atoms,
    or two equal ones with a reflection fixed by D, where R is not defined); it is kept at least PROCRUSTES_EPS (relative to s_1) in size."""

    @staticmethod
    def forward(ctx, H):
        U, S, Vh = torch.linalg.svd(H)
        d = torch.ones_like(S)
        d[..., -1] = torch.where(torch.det(U @ Vh) < 0, -1.0, 1.0)
        ctx.save_for_backward(U, S, Vh, d)
        return (U * d[..., None, :]) @ Vh

    @staticmethod
    def backward(ctx, G):
        U, S, Vh = ctx.saved_tensors[:3]
        d = ctx.saved_tensors[3]
        M = U.transpose(-1, -2) @ G @ Vh.transpose(-1, -2)                                   # dL/dX in the frame of the SVD
        e = d[..., :, None] * d[..., None, :]                                                 # e_ab = d_a d_b
        den = S[..., None, :] + e * S[..., :, None]                                           # s_b + e_ab s_a
        floor = PROCRUSTES_EPS * S[..., :1, None].clamp(min=torch.finfo(S.dtype).tiny)
        den = torch.where(den.abs() < floor, torch.where(den < 0, -floor, floor), den)
        K = d[..., None, :] * (M - e * M.transpose(-1, -2)) / den                           # K_ab = d_b (M_ab - e_ab M_ba) / den_ab
        K = K * (1 - torch.eye(3, dtype=K.dtype, device=K.device))
        return U @ K @ Vh


PROCRUSTES_EPS = 1e-6


def weighted_rigid_align(x_pred: torch.Tensor, x_gt: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Superpose x_gt onto every x_pred with weighted Kabsch (AF3 Alg. 28), in float32.

    Args:
        x_pred: [..., S, N, 3]
        x_gt: [..., N, 3] or [..., S, N, 3]
        weights: [..., N]

    Returns:
        x_gt aligned to x_pred, [..., S, N, 3]
    """
    with torch.autocast(x_pred.device.type, enabled=False):
        x_pred, x_gt, weights = x_pred.float(), x_gt.float(), weights.float()
        if len(x_gt.shape) == 2:
            x_gt = x_gt[..., None, :, :]
        w_sum = torch.sum(weights[..., None, :], dim=-1, keepdim=True)
        mu_pred = torch.sum(x_pred * weights[..., None, :, None], dim=-2) / w_sum
        mu_gt = torch.sum(x_gt * weights[..., None, :, None], dim=-2) / w_sum
        x_pred_hat = x_pred - mu_pred[..., None, :]
        x_gt_hat = x_gt - mu_gt[..., None, :]

        H = torch.sum(torch.einsum("...ij,...ik->...ijk", x_gt_hat, x_pred_hat) * weights[..., None, :, None, None], dim=-3)
        R = torch.transpose(ProperProcrustes.apply(H), -1, -2)
        return torch.einsum("...ij,...kj->...ki", R, x_gt_hat) + mu_pred[..., None, :]
