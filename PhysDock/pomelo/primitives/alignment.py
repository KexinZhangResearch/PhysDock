"""Proper Kabsch rotations: the frame of the reference positions of every group (a conformer: its reference conformer; the template) moved into the frame of a noisy sample.

    R_g = argmin over proper rotations of  sum_a |R (y_a - c_y) - (x_a - c_x)|^2   (the real atoms a of group g)

computed as the unit quaternion of Horn (1987): the eigenvector of the largest eigenvalue of a symmetric 4 x 4 matrix of H = sum_a (y_a - c_y)(x_a - c_x)^T, found by
repeated squaring of that matrix shifted to be positive definite (the eigenvalues ratio raised to 2^SQUARINGS). The same R as the SVD form R = V diag(1, 1, det(V U^T))
U^T of H = U S V^T (kabsch_svd, the reference of the tests), without cuSOLVER (which cannot run inside a CUDA graph and took 3.7 ms per training step). Under the symmetry of the problem (the noisy sample by Q, the reference
of a group by its own P with det P = det Q) R -> Q R P^T, so R (y - c_y) transforms as a polar vector of the noisy sample: the reference vectors enter the vector channels
of the network as features of the frame of the sample. R is orthogonal: every distance, angle and signed volume inside a group is exact, for any noisy sample (at large noise
only the orientation relative to the noisy vectors is random). R is proper: the hand of the reference is kept, a noisy sample of the other hand cannot be matched.
R depends on the inputs only (the noisy coordinates and the reference positions): it is computed without gradient. A group with fewer than three real atoms (or collinear
ones) has no unique R; the vectors R (y - c_y) are unique anyway (along the axis, or zero).
"""
import torch


SQUARINGS = 40              # repeated squarings: an eigenvalue gap of a relative 1e-10 still converges (2^40 ~ 1e12); a smaller gap: R ill-defined in any method


def _centred(x, y, group, mask, n_groups):
    m = mask.to(x.dtype)
    cnt = torch.zeros(n_groups, dtype=x.dtype, device=x.device).index_add(0, group, m).clamp(min=1)
    cy = torch.zeros(n_groups, 3, dtype=x.dtype, device=x.device).index_add(0, group, y * m[:, None]) / cnt[:, None]
    cx = torch.zeros(x.shape[0], n_groups, 3, dtype=x.dtype, device=x.device).index_add(1, group, x * m[None, :, None]) / cnt[None, :, None]
    yc, xc = (y - cy[group]) * m[:, None], (x - cx[:, group]) * m[None, :, None]
    h = torch.zeros(x.shape[0], n_groups, 3, 3, dtype=x.dtype, device=x.device).index_add(1, group, yc[None, :, :, None] * xc[:, :, None, :])
    return h, yc


def _quaternion_rotation(h: torch.Tensor) -> torch.Tensor:
    """h [..., 3, 3] = sum y x^T -> the proper rotation R [..., 3, 3] minimising sum |R y - x|^2 (Horn's quaternion; the identity for h = 0)"""
    sxx, sxy, sxz = h[..., 0, 0], h[..., 0, 1], h[..., 0, 2]
    syx, syy, syz = h[..., 1, 0], h[..., 1, 1], h[..., 1, 2]
    szx, szy, szz = h[..., 2, 0], h[..., 2, 1], h[..., 2, 2]
    n = torch.stack([torch.stack([sxx + syy + szz, syz - szy, szx - sxz, sxy - syx], -1),
                     torch.stack([syz - szy, sxx - syy - szz, sxy + syx, szx + sxz], -1),
                     torch.stack([szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy], -1),
                     torch.stack([sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz], -1)], -2)          # [..., 4, 4], symmetric, trace 0
    scale = n.square().sum((-1, -2), keepdim=True).sqrt()                                               # >= |every eigenvalue|
    a = n / scale.clamp(min=torch.finfo(h.dtype).tiny) + torch.eye(4, dtype=h.dtype, device=h.device)  # eigenvalues in [0, 2], the order kept
    for _ in range(SQUARINGS):
        a = a @ a
        a = a / a.abs().amax((-1, -2), keepdim=True).clamp(min=torch.finfo(h.dtype).tiny)
    col = a.square().sum(-2).argmax(-1)                                                                  # the column of the largest norm: in the top eigenspace
    q = torch.gather(a, -1, col[..., None, None].expand(*a.shape[:-1], 1))[..., 0]
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=torch.finfo(h.dtype).tiny)
    w, i, j, k = q.unbind(-1)
    return torch.stack([torch.stack([w * w + i * i - j * j - k * k, 2 * (i * j - w * k), 2 * (i * k + w * j)], -1),
                        torch.stack([2 * (i * j + w * k), w * w - i * i + j * j - k * k, 2 * (j * k - w * i)], -1),
                        torch.stack([2 * (i * k - w * j), 2 * (j * k + w * i), w * w - i * i - j * j + k * k], -1)], -2)


@torch.no_grad()
def kabsch(x: torch.Tensor, y: torch.Tensor, group: torch.Tensor, mask: torch.Tensor, n_groups: int):
    """x [B, N, 3] (the noisy sample), y [N, 3] (the references, every group in a frame of its own), group [N], mask [N] -> R [B, G, 3, 3], the centred references
    y - c_y [N, 3] (0 at the padding)"""
    h, yc = _centred(x, y, group, mask, n_groups)
    return _quaternion_rotation(h), yc


@torch.no_grad()
def kabsch_svd(x: torch.Tensor, y: torch.Tensor, group: torch.Tensor, mask: torch.Tensor, n_groups: int):
    """x [B, N, 3] (the noisy sample), y [N, 3] (the references, every group in a frame of its own), group [N], mask [N] -> R [B, G, 3, 3], the centred references
    y - c_y [N, 3] (0 at the padding)"""
    m = mask.to(x.dtype)
    cnt = torch.zeros(n_groups, dtype=x.dtype, device=x.device).index_add(0, group, m).clamp(min=1)
    cy = torch.zeros(n_groups, 3, dtype=x.dtype, device=x.device).index_add(0, group, y * m[:, None]) / cnt[:, None]
    cx = torch.zeros(x.shape[0], n_groups, 3, dtype=x.dtype, device=x.device).index_add(1, group, x * m[None, :, None]) / cnt[None, :, None]
    yc, xc = (y - cy[group]) * m[:, None], (x - cx[:, group]) * m[None, :, None]
    h = torch.zeros(x.shape[0], n_groups, 3, 3, dtype=x.dtype, device=x.device).index_add(1, group, yc[None, :, :, None] * xc[:, :, None, :])
    u, _, vh = torch.linalg.svd(h)
    d = torch.sign(torch.linalg.det(vh.transpose(-1, -2) @ u.transpose(-1, -2)))
    d = torch.where(d == 0, torch.ones_like(d), d)
    flip = torch.ones(*d.shape, 3, dtype=x.dtype, device=x.device)
    flip[..., 2] = d
    return vh.transpose(-1, -2) @ (flip[..., None] * u.transpose(-1, -2)), yc


def rotate(r: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """r [B, N, 3, 3] (the rotation of the group of every row), v [N, 3, C] or [N, 3] -> [B, N, 3, C] / [B, N, 3]"""
    return torch.einsum("bnij,njc->bnic", r, v) if v.dim() == 3 else torch.einsum("bnij,nj->bni", r, v)
