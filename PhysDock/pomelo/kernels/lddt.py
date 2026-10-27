"""The smooth lDDT terms of the training loss (PhysDock.models.loss.smooth_lddt) as Triton kernels, forward and backward:

    eps_ij   = 1/4 sum_c sigmoid(|d_ij - d_gt,ij| - c)                c in (0.5, 1, 2, 4); d = |x_i - x_j| of a sample, d_gt of the ground truth
    all      = mean_s  sum_ij near_ij eps_ij / sum_ij near_ij         near: real pairs i != j with d_gt < cutoff
    within   = mean_s  sum_ij same_ij eps_ij / sum_ij same_ij         same: real pairs i != j of one conformer

torch builds [S, N, N] tensors of the distances, the differences, the sigmoids and their gradients (48 x 2048^2 numbers each: ~8 ms per training step); here
every program takes a block of rows i of one sample and loops over the columns j in registers: only the coordinates are read. The sums are per program
(no atomics: deterministic), reduced by torch. Backward: dx_i = 2 sum_j g_ij (x_i - x_j) / d_ij (the pairs are symmetric), g_ij the gradient of the term of
the pair, 0 where d_ij = 0 (as torch's norm) and the sign of d - d_gt 0 at a tie (as torch's abs). float32 throughout, as the torch loss; the cutoff on the
squared distance; the column tiles that cannot hold a pair of either term (the bounding boxes of the ground truth, the conformer ids) skipped.
"""
from typing import List

import torch
import triton
import triton.language as tl

BLOCK_I, BLOCK_J, WARPS = 16, 16, 2   # swept on an H20 (48 samples, 2048 atoms of a training crop: forward 1.2 ms, backward 1.2 ms; small tiles skip more)


@triton.jit
def _pair_terms(X, XG, AM, CF, s64, oi, oj, N, cutoff, GRAD: tl.constexpr):
    """the pair tile [BI, BJ]: near, same (float 0 / 1), eps (or its derivative times the sign of d - d_gt, GRAD), 1 / d (0 at d = 0, as the gradient of
    torch's norm), the differences of x"""
    mi, mj = oi < N, oj < N
    xb = X + s64 * N * 3
    xi0, xi1, xi2 = tl.load(xb + oi * 3, mask=mi, other=0.0), tl.load(xb + oi * 3 + 1, mask=mi, other=0.0), tl.load(xb + oi * 3 + 2, mask=mi, other=0.0)
    xj0, xj1, xj2 = tl.load(xb + oj * 3, mask=mj, other=0.0), tl.load(xb + oj * 3 + 1, mask=mj, other=0.0), tl.load(xb + oj * 3 + 2, mask=mj, other=0.0)
    gi0, gi1, gi2 = tl.load(XG + oi * 3, mask=mi, other=0.0), tl.load(XG + oi * 3 + 1, mask=mi, other=0.0), tl.load(XG + oi * 3 + 2, mask=mi, other=0.0)
    gj0, gj1, gj2 = tl.load(XG + oj * 3, mask=mj, other=0.0), tl.load(XG + oj * 3 + 1, mask=mj, other=0.0), tl.load(XG + oj * 3 + 2, mask=mj, other=0.0)
    e0, e1, e2 = xi0[:, None] - xj0[None, :], xi1[:, None] - xj1[None, :], xi2[:, None] - xj2[None, :]
    q = e0 * e0 + e1 * e1 + e2 * e2
    rq = tl.math.rsqrt(tl.maximum(q, 1e-30))
    d = q * rq                                                                      # (0 at q = 0)
    f0, f1, f2 = gi0[:, None] - gj0[None, :], gi1[:, None] - gj1[None, :], gi2[:, None] - gj2[None, :]
    qg = f0 * f0 + f1 * f1 + f2 * f2
    dg = qg * tl.math.rsqrt(tl.maximum(qg, 1e-30))
    ai, aj = tl.load(AM + oi, mask=mi, other=0.0), tl.load(AM + oj, mask=mj, other=0.0)
    pair = (ai[:, None] * aj[None, :]) * (oi[:, None] != oj[None, :]).to(tl.float32)
    near = pair * (qg < cutoff * cutoff).to(tl.float32)                            # the cutoff on the squared distance (an approximate root could flip a pair)
    same = pair * (tl.load(CF + oi, mask=mi, other=-1)[:, None] == tl.load(CF + oj, mask=mj, other=-2)[None, :]).to(tl.float32)
    r = d - dg
    delta = tl.abs(r)
    z = tl.exp(-tl.minimum(delta, 80.0))                                            # sigmoid(delta - c) = 1 / (1 + e^c exp(-delta)): one exp for the four
    s1 = 1.0 / (1.0 + 1.6487212707001282 * z)
    s2 = 1.0 / (1.0 + 2.718281828459045 * z)
    s3 = 1.0 / (1.0 + 7.38905609893065 * z)
    s4 = 1.0 / (1.0 + 54.598150033144236 * z)
    if GRAD:
        sgn = tl.where(r > 0, 1.0, tl.where(r < 0, -1.0, 0.0))
        eps = 0.25 * (s1 * (1 - s1) + s2 * (1 - s2) + s3 * (1 - s3) + s4 * (1 - s4)) * sgn
    else:
        eps = 0.25 * (s1 + s2 + s3 + s4)
    return near, same, eps, tl.where(q > 0, rq, 0.0), e0, e1, e2


@triton.jit
def _lddt_fwd(X, XG, AM, CF, TL, OUT, N, cutoff, NPROG, NT, BI: tl.constexpr, BJ: tl.constexpr):
    """OUT [S, NPROG, 4]: the sums of near eps, same eps, near, same of the rows of the program; TL [NPROG, 1 + NT]: the number of column tiles that can hold a
    pair of the terms, then their indices (_tiles)"""
    s, pid = tl.program_id(0), tl.program_id(1)
    s64 = s.to(tl.int64)
    oi = pid * BI + tl.arange(0, BI)
    a_ne = tl.zeros([BI], tl.float32)
    a_se = tl.zeros([BI], tl.float32)
    a_n = tl.zeros([BI], tl.float32)
    a_s = tl.zeros([BI], tl.float32)
    tl_row = TL + pid.to(tl.int64) * (1 + NT)
    for it in tl.range(0, tl.load(tl_row)):
        oj = tl.load(tl_row + 1 + it) * BJ + tl.arange(0, BJ)
        near, same, eps, _, _, _, _ = _pair_terms(X, XG, AM, CF, s64, oi, oj, N, cutoff, False)
        a_ne += tl.sum(near * eps, 1)
        a_se += tl.sum(same * eps, 1)
        a_n += tl.sum(near, 1)
        a_s += tl.sum(same, 1)
    base = OUT + (s64 * NPROG + pid) * 4
    tl.store(base, tl.sum(a_ne, 0))
    tl.store(base + 1, tl.sum(a_se, 0))
    tl.store(base + 2, tl.sum(a_n, 0))
    tl.store(base + 3, tl.sum(a_s, 0))


@triton.jit
def _lddt_bwd(X, XG, AM, CF, TL, CO, DX, N, cutoff, NT, BI: tl.constexpr, BJ: tl.constexpr):
    """CO [S, 2]: d loss / d (sum near eps), d loss / d (sum same eps) of every sample -> DX [S, N, 3]"""
    s, pid = tl.program_id(0), tl.program_id(1)
    s64 = s.to(tl.int64)
    oi = pid * BI + tl.arange(0, BI)
    ca, cw = tl.load(CO + s64 * 2), tl.load(CO + s64 * 2 + 1)
    g0 = tl.zeros([BI], tl.float32)
    g1 = tl.zeros([BI], tl.float32)
    g2 = tl.zeros([BI], tl.float32)
    tl_row = TL + pid.to(tl.int64) * (1 + NT)
    for it in tl.range(0, tl.load(tl_row)):
        oj = tl.load(tl_row + 1 + it) * BJ + tl.arange(0, BJ)
        near, same, deps, inv_d, e0, e1, e2 = _pair_terms(X, XG, AM, CF, s64, oi, oj, N, cutoff, True)
        c = (ca * near + cw * same) * deps * inv_d
        g0 += tl.sum(c * e0, 1)
        g1 += tl.sum(c * e1, 1)
        g2 += tl.sum(c * e2, 1)
    mi = oi < N
    db = DX + s64 * N * 3
    tl.store(db + oi * 3, 2 * g0, mask=mi)
    tl.store(db + oi * 3 + 1, 2 * g1, mask=mi)
    tl.store(db + oi * 3 + 2, 2 * g2, mask=mi)


def _boxes(x_gt: torch.Tensor, real: torch.Tensor, conformer: torch.Tensor, tile: int):
    """per tile of `tile` rows: the bounding box of the real atoms (lo, hi [T, 3]), the range of their conformer ids, whether there is one"""
    n = x_gt.shape[0]
    t = triton.cdiv(n, tile)
    pad = t * tile - n
    r = torch.nn.functional.pad(real, (0, pad)).view(t, tile)
    x = torch.nn.functional.pad(x_gt, (0, 0, 0, pad)).view(t, tile, 3)
    cf = torch.nn.functional.pad(conformer, (0, pad)).view(t, tile)
    big = 1e30
    return (torch.where(r[..., None], x, big).amin(1), torch.where(r[..., None], x, -big).amax(1), torch.where(r, cf, 2 ** 30).amin(1),
            torch.where(r, cf, -2 ** 30).amax(1), r.any(1))


def _tiles(x_gt: torch.Tensor, atom_mask: torch.Tensor, conformer: torch.Tensor, cutoff: float) -> torch.Tensor:
    """[T_i, 1 + T_j] int32: for every row tile (BLOCK_I rows), the number of column tiles (BLOCK_J) that can hold a pair closer than the cutoff in the ground
    truth (the distance of the bounding boxes of the real atoms of the two tiles, plus a margin of 1e-3 A) or of one conformer (the ranges of the conformer
    ids of the tiles overlap), then their indices. The ground truth is the same for every sample: computed once (torch ops, no synchronisation)"""
    real = atom_mask > 0
    lo_i, hi_i, cl_i, ch_i, has_i = _boxes(x_gt, real, conformer, BLOCK_I)
    lo_j, hi_j, cl_j, ch_j, has_j = _boxes(x_gt, real, conformer, BLOCK_J)
    gap = torch.maximum(lo_i[:, None] - hi_j[None], lo_j[None] - hi_i[:, None]).clamp(min=0)         # [T_i, T_j, 3]
    near = gap.square().sum(-1) < (cutoff + 1e-3) ** 2
    same = (cl_i[:, None] <= ch_j[None]) & (cl_j[None] <= ch_i[:, None])
    act = (near | same) & has_i[:, None] & has_j[None]
    order = torch.sort((~act).to(torch.int8), dim=1, stable=True).indices.to(torch.int32)
    return torch.cat([act.sum(1, keepdim=True).to(torch.int32), order], 1).contiguous()


@torch.no_grad()
def smooth_lddt_per_sample(x: torch.Tensor, x_gt: torch.Tensor, atom_mask: torch.Tensor, atom_to_conformer: torch.Tensor, max_clamp_distance: float = 15.):
    """the two smooth lDDT terms of every sample, no gradient: x [S, N, 3] -> (all-pair loss [S], within-conformer loss [S]) (best-of-K selection)"""
    x = x.float().contiguous()
    x_gt, atom_mask = x_gt.float().contiguous(), atom_mask.float().contiguous()
    conformer = atom_to_conformer.to(torch.int32).contiguous()
    S, N = x.shape[:2]
    nprog = triton.cdiv(N, BLOCK_I)
    out = torch.empty(S, nprog, 4, device=x.device, dtype=torch.float32)
    tiles = _tiles(x_gt, atom_mask, conformer, float(max_clamp_distance))
    _lddt_fwd[(S, nprog)](x, x_gt, atom_mask, conformer, tiles, out, N, float(max_clamp_distance), nprog, tiles.shape[1] - 1, BI=BLOCK_I, BJ=BLOCK_J, num_warps=WARPS)
    sums = out.sum(1)
    per = sums[:, :2] / (1e-9 + sums[0, 2:])
    return per[:, 0], per[:, 1]


@torch.library.custom_op("pomelo::smooth_lddt_fwd", mutates_args=())
def _fwd_op(x: torch.Tensor, x_gt: torch.Tensor, atom_mask: torch.Tensor, conformer: torch.Tensor, cutoff: float) -> List[torch.Tensor]:
    """-> [all, within] (scalars), the counts [2]"""
    S, N = x.shape[:2]
    nprog = triton.cdiv(N, BLOCK_I)
    out = torch.empty(S, nprog, 4, device=x.device, dtype=torch.float32)
    tiles = _tiles(x_gt, atom_mask, conformer, cutoff)
    _lddt_fwd[(S, nprog)](x, x_gt, atom_mask, conformer, tiles, out, N, cutoff, nprog, tiles.shape[1] - 1, BI=BLOCK_I, BJ=BLOCK_J, num_warps=WARPS)
    sums = out.sum(1)                                                               # [S, 4]
    cnt = sums[0, 2:]
    per = sums[:, :2] / (1e-9 + cnt)
    return [per[:, 0].mean(), per[:, 1].mean(), cnt]


@_fwd_op.register_fake
def _(x, x_gt, atom_mask, conformer, cutoff):
    return [x.new_empty((), dtype=torch.float32), x.new_empty((), dtype=torch.float32), x.new_empty(2, dtype=torch.float32)]


@torch.library.custom_op("pomelo::smooth_lddt_bwd", mutates_args=())
def _bwd_op(co: torch.Tensor, x: torch.Tensor, x_gt: torch.Tensor, atom_mask: torch.Tensor, conformer: torch.Tensor, cutoff: float) -> torch.Tensor:
    S, N = x.shape[:2]
    dx = torch.empty_like(x)
    nprog = triton.cdiv(N, BLOCK_I)
    tiles = _tiles(x_gt, atom_mask, conformer, cutoff)
    _lddt_bwd[(S, nprog)](x, x_gt, atom_mask, conformer, tiles, co.contiguous(), dx, N, cutoff, tiles.shape[1] - 1, BI=BLOCK_I, BJ=BLOCK_J, num_warps=WARPS)
    return dx


@_bwd_op.register_fake
def _(co, x, x_gt, atom_mask, conformer, cutoff):
    return torch.empty_like(x)


def _setup(ctx, inputs, output):
    x, x_gt, atom_mask, conformer, cutoff = inputs
    ctx.save_for_backward(x, x_gt, atom_mask, conformer, output[2])
    ctx.cutoff = cutoff


def _backward(ctx, grads):
    g_all, g_within = grads[0], grads[1]
    x, x_gt, atom_mask, conformer, cnt = ctx.saved_tensors
    S = x.shape[0]
    zero = torch.zeros((), device=x.device, dtype=torch.float32)
    g_all = g_all if g_all is not None else zero
    g_within = g_within if g_within is not None else zero
    co = torch.stack([g_all / (1e-9 + cnt[0]), g_within / (1e-9 + cnt[1])]).expand(S, 2) / S          # d loss / d (the sums of every sample)
    return _bwd_op(co, x, x_gt, atom_mask, conformer, ctx.cutoff), None, None, None, None


_fwd_op.register_autograd(_backward, setup_context=_setup)


@torch.library.custom_op("pomelo::smooth_lddt_per_sample_fwd", mutates_args=())
def _fwd_ps_op(x: torch.Tensor, x_gt: torch.Tensor, atom_mask: torch.Tensor, conformer: torch.Tensor, cutoff: float) -> List[torch.Tensor]:
    """-> the two terms of every sample [S, 2], the counts [2]"""
    S, N = x.shape[:2]
    nprog = triton.cdiv(N, BLOCK_I)
    out = torch.empty(S, nprog, 4, device=x.device, dtype=torch.float32)
    tiles = _tiles(x_gt, atom_mask, conformer, cutoff)
    _lddt_fwd[(S, nprog)](x, x_gt, atom_mask, conformer, tiles, out, N, cutoff, nprog, tiles.shape[1] - 1, BI=BLOCK_I, BJ=BLOCK_J, num_warps=WARPS)
    sums = out.sum(1)
    cnt = sums[0, 2:]
    return [sums[:, :2] / (1e-9 + cnt), cnt]


@_fwd_ps_op.register_fake
def _(x, x_gt, atom_mask, conformer, cutoff):
    return [x.new_empty(x.shape[0], 2, dtype=torch.float32), x.new_empty(2, dtype=torch.float32)]


def _ps_backward(ctx, grads):
    g = grads[0]                                                                         # [S, 2]: d loss / d (the terms of every sample)
    x, x_gt, atom_mask, conformer, cnt = ctx.saved_tensors
    co = (g / (1e-9 + cnt)).contiguous()
    return _bwd_op(co, x, x_gt, atom_mask, conformer, ctx.cutoff), None, None, None, None


def _ps_setup(ctx, inputs, output):
    x, x_gt, atom_mask, conformer, cutoff = inputs
    ctx.save_for_backward(x, x_gt, atom_mask, conformer, output[1])
    ctx.cutoff = cutoff


_fwd_ps_op.register_autograd(_ps_backward, setup_context=_ps_setup)


def smooth_lddt_samples(x_denoised: torch.Tensor, x_gt: torch.Tensor, atom_mask: torch.Tensor, atom_to_conformer: torch.Tensor, max_clamp_distance: float = 15.):
    """the two smooth lDDT terms of every sample, with gradient: x [S, N, 3] -> (all-pair [S], within-conformer [S]); their means are smooth_lddt"""
    x = x_denoised.float().contiguous()
    per = _fwd_ps_op(x, x_gt.detach().float().contiguous(), atom_mask.detach().float().contiguous(), atom_to_conformer.to(torch.int32).contiguous(),
                     float(max_clamp_distance))[0]
    return per[:, 0], per[:, 1]


def smooth_lddt(x_denoised: torch.Tensor, x_gt: torch.Tensor, atom_mask: torch.Tensor, atom_to_conformer: torch.Tensor, max_clamp_distance: float = 15.):
    """PhysDock.models.loss.smooth_lddt (the same arguments and values; x_denoised gets the gradient): (all-pair loss, within-conformer loss)"""
    x = x_denoised.float().contiguous()
    out = _fwd_op(x, x_gt.detach().float().contiguous(), atom_mask.detach().float().contiguous(), atom_to_conformer.to(torch.int32).contiguous(),
                  float(max_clamp_distance))
    return out[0], out[1]
