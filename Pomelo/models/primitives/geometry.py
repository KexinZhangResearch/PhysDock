"""Batched tensor geometry: gathers and scatters between the scales, proper Kabsch rotations, squashed vectors and signed volumes.

The structures have a leading batch dimension B, the noisy samples S; B = S (one sample of every structure) or B = 1 (every sample of one structure: the
structure broadcast). An index idx [B, N] names, for every row of a fine set (atoms, fragments, bonds), a row of a coarse one.
"""
import torch


def gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x [B or 1, M, ...], idx [B or 1, N] -> [B, N, ...]: row idx[b, n] of x"""
    b = max(x.shape[0], idx.shape[0])
    i = idx.reshape(idx.shape[0], idx.shape[1], *([1] * (x.dim() - 2))).expand(b, idx.shape[1], *x.shape[2:])
    return torch.gather(x.expand(b, *x.shape[1:]), 1, i)


def scatter_sum(x: torch.Tensor, idx: torch.Tensor, m: int, weight: torch.Tensor = None) -> torch.Tensor:
    """x [B, N, ...], idx [B or 1, N], weight [B or 1, N] -> [B, m, ...]: the weighted sum of the rows on every target row, in float32"""
    x = x.to(torch.promote_types(x.dtype, torch.float32))
    if weight is not None:
        x = x * weight.to(x.dtype).reshape(*weight.shape, *([1] * (x.dim() - 2)))
    b = max(x.shape[0], idx.shape[0])
    x = x.expand(b, *x.shape[1:])
    i = idx.reshape(idx.shape[0], idx.shape[1], *([1] * (x.dim() - 2))).expand_as(x)
    return x.new_zeros(b, m, *x.shape[2:]).scatter_add_(1, i, x)


def count(idx: torch.Tensor, m: int, mask: torch.Tensor) -> torch.Tensor:
    """[B, m]: the number of real rows of every target row"""
    return scatter_sum(mask[..., None], idx, m)[..., 0]


def scatter_mean(x: torch.Tensor, idx: torch.Tensor, m: int, mask: torch.Tensor) -> torch.Tensor:
    """[B, m, ...]: the mean of the real rows of every target row (0 without any)"""
    n = count(idx, m, mask).clamp(min=1)
    s = scatter_sum(x, idx, m, mask)
    return s / n.reshape(*n.shape, *([1] * (s.dim() - 2)))


def squash(v: torch.Tensor, length: float) -> torch.Tensor:
    """vectors [..., 3] -> v l / sqrt(l^2 + |v|^2): the direction kept, |v| for a short vector, at most l for a long one"""
    return v * (length / torch.sqrt(length ** 2 + v.square().sum(-1, keepdim=True)))


def signed_volume(x: torch.Tensor, nbr3: torch.Tensor, has3: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """x [S, N, 3], nbr3 [B, N, 3] (the first three bonded neighbours), has3 [B, N] -> [S, N]: u1 . (u2 x u3) of the unit vectors to them (a pseudoscalar)"""
    s, n = x.shape[:2]
    d = gather(x, nbr3.reshape(nbr3.shape[0], -1)).reshape(s, n, 3, 3) - x[:, :, None]
    u = d * torch.rsqrt(d.square().sum(-1, keepdim=True) + eps)
    return (u[..., 0, :] * torch.linalg.cross(u[..., 1, :], u[..., 2, :], dim=-1)).sum(-1) * has3.to(x.dtype)


SQUARINGS = 40              # repeated squarings of the quaternion matrix: an eigenvalue gap of a relative 1e-10 still converges


def quaternion_rotation(h: torch.Tensor) -> torch.Tensor:
    """the rotations of _quaternion_rotation: one Triton kernel for float32 CUDA tensors (Pomelo.models.kernels.quaternion), else torch"""
    if h.is_cuda and h.dtype == torch.float32:
        from Pomelo.models.kernels.quaternion import quaternion_rotation as kernel
        return kernel(h)
    return _quaternion_rotation(h)


def _quaternion_rotation(h: torch.Tensor) -> torch.Tensor:
    """h [..., 3, 3] = sum y x^T -> the proper rotation R minimising sum |R y - x|^2: Horn's quaternion, the eigenvector of the largest eigenvalue of a symmetric
    4 x 4 matrix found by repeated squaring (no cuSOLVER: it runs inside a CUDA graph); the identity for h = 0"""
    sxx, sxy, sxz = h[..., 0, 0], h[..., 0, 1], h[..., 0, 2]
    syx, syy, syz = h[..., 1, 0], h[..., 1, 1], h[..., 1, 2]
    szx, szy, szz = h[..., 2, 0], h[..., 2, 1], h[..., 2, 2]
    n = torch.stack([torch.stack([sxx + syy + szz, syz - szy, szx - sxz, sxy - syx], -1),
                     torch.stack([syz - szy, sxx - syy - szz, sxy + syx, szx + sxz], -1),
                     torch.stack([szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy], -1),
                     torch.stack([sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz], -1)], -2)
    tiny = torch.finfo(h.dtype).tiny
    a = n / n.square().sum((-1, -2), keepdim=True).sqrt().clamp(min=tiny) + torch.eye(4, dtype=h.dtype, device=h.device)
    for _ in range(SQUARINGS):
        a = a @ a
        a = a / a.abs().amax((-1, -2), keepdim=True).clamp(min=tiny)
    col = a.square().sum(-2).argmax(-1)
    q = torch.gather(a, -1, col[..., None, None].expand(*a.shape[:-1], 1))[..., 0]
    w, i, j, k = (q / q.norm(dim=-1, keepdim=True).clamp(min=tiny)).unbind(-1)
    return torch.stack([torch.stack([w * w + i * i - j * j - k * k, 2 * (i * j - w * k), 2 * (i * k + w * j)], -1),
                        torch.stack([2 * (i * j + w * k), w * w - i * i + j * j - k * k, 2 * (j * k - w * i)], -1),
                        torch.stack([2 * (i * k - w * j), 2 * (j * k + w * i), w * w - i * i - j * j + k * k], -1)], -2)


@torch.no_grad()
def kabsch(x: torch.Tensor, y: torch.Tensor, group: torch.Tensor, mask: torch.Tensor, n: int):
    """the proper rotations R_g = argmin sum_a |R (y_a - c_y) - (x_a - c_x)|^2 of the groups of rows: x [S, N, 3] (the samples), y [B, N, 3] (the references,
    every group in a frame of its own), group, mask [B, N] -> R [S, n, 3, 3], y - c_y [B, N, 3], x - c_x [S, N, 3] (0 outside the mask). R (y - c_y) is a polar
    vector of the sample: the references enter the network frame-free. No gradient (a function of the inputs)."""
    cnt = count(group, n, mask).clamp(min=1)[..., None]
    m = mask.to(x.dtype)[..., None]
    yc = (y - gather(scatter_sum(y, group, n, mask) / cnt, group)) * m
    xc = (x - gather(scatter_sum(x, group, n, mask) / cnt, group)) * m
    return quaternion_rotation(scatter_sum(yc[..., :, None] * xc[..., None, :], group, n)), yc, xc


def rotate(r: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """r [S, N, 3, 3] (the rotation of every row), v [B, N, 3] -> [S, N, 3]"""
    return (r * v[..., None, :]).sum(-1)
