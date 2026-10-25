"""Triton kernels around Pomelo's attention (PhysDock.pomelo.primitives.attentions, the head_mult layout of mini_aligned: power-of-two channels per head), forward and
backward:

  qkv_pack     the outputs of the qkv projection {kind: [M, (3,) W_k]} (q | k | v of the kind, component-major for the vectors) -> q, k, v [B, H, N, D] in one pass: the
               split into q / k / v and into heads, the head norms (the RMS of the scalars of a head and of its vector components, apart, times the learned scales),
               the RoPE of the 0e channels, the positions as the last 1o value channel, the flattening of every head and the transpose
  out_unpack   the output of the attention o [B, H, N, D] and the gates [M, G] -> the gated inputs of the out projection {kind: [M, (3,) H d_k]} in one pass: the split
               into kinds, the direction message (squash(sum_j alpha_ij x_j - x_i)) in place of the positions, the merge of the heads, times the gates

What torch (compiled) runs as ~100 small kernels per attention (chunks, views, the norm reductions, the RoPE stack, the concatenations and their backward), here is
one kernel per direction. The math is that of the torch path (the backward the exact gradient of the same expressions), in float32 between the loads and the
stores; the outputs are in the dtype of the inputs (float16 under autocast, as the projections).

A head of q / k / v (D = d0 + d1 + 3 d2 + 3 d3): [0e (d0) | 0o (d1) | 1o x (d2) y (d2) z (d2) | 1e x y z (d3 each)]; the projection of a kind [M, (3,) 2 H d_k + Cv_k]:
q the first H d_k channels (head h: h d_k ..), k the next, v the last Cv_k (1o with the positions in the value: H (d2 - 1)). The widths need not be powers of two (padded in registers, masked).
"""
from typing import List

import torch
import triton
import triton.language as tl

KINDS = ("0e", "0o", "1o", "1e")
BLOCK = 64                  # rows (b, n) per program
WARPS = 4


# ------------------------------------------------------------------------------------------------------------------------------------------- helpers
@triton.jit
def _ld(P, r64, comp: tl.constexpr, R: tl.constexpr, W: tl.constexpr, base, cols, mask):
    """[BLOCK, len(cols)] float32 of P [M, R, W] at component comp, columns base + cols"""
    return tl.load(P + (r64 * R + comp)[:, None] * W + base + cols[None, :], mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _st(P, r64, comp: tl.constexpr, R: tl.constexpr, W: tl.constexpr, base, cols, mask, x):
    tl.store(P + (r64 * R + comp)[:, None] * W + base + cols[None, :], x.to(P.dtype.element_ty), mask=mask)


@triton.jit
def _ldh(X, out, start: tl.constexpr, cols, mask):
    """[BLOCK, len(cols)] float32 of a head row of X [B, H, N, D] at the columns start + cols"""
    return tl.load(X + out[:, None] + start + cols[None, :], mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _sth(X, out, start: tl.constexpr, cols, mask, x):
    tl.store(X + out[:, None] + start + cols[None, :], x.to(X.dtype.element_ty), mask=mask)


@triton.jit
def _rope(x, xp, c, s, o0, F: tl.constexpr, SIGN: tl.constexpr):
    """out[i] = x[i] c + sgn_i x[i^1] s for i < 2 F (sgn_i = -1 for even i, +1 for odd: the RoPE; SIGN = -1: its transpose, the backward); xp = x[i^1]"""
    sign = tl.where((o0 % 2) == 0, -1.0, 1.0) * SIGN
    return tl.where((o0 < 2 * F)[None, :], x * c + sign[None, :] * xp * s, x)


# ------------------------------------------------------------------------------------------------------------------------------------------- qkv pack
@triton.jit
def _pack_fwd(P0, P1, P2, P3, POS, ANG, QW, KW, Q, K, V, M, N, eps, H: tl.constexpr,
              D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
              PD0: tl.constexpr, PD1: tl.constexpr, PD2: tl.constexpr, PD3: tl.constexpr, F: tl.constexpr, VPOS: tl.constexpr, BLOCK: tl.constexpr):
    """one program: BLOCK rows x one head. QW / KW: the q / k norm scales of the kinds concatenated [d0 + d1 + d2 + d3]"""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    rm = rows < M
    b, n = rows // N, rows % N
    r64 = rows.to(tl.int64)
    D: tl.constexpr = D0 + D1 + 3 * D2 + 3 * D3
    W0: tl.constexpr = 3 * H * D0
    W1: tl.constexpr = 3 * H * D1
    W2: tl.constexpr = 3 * H * D2 - (H if VPOS else 0)
    W3: tl.constexpr = 3 * H * D3
    DV2: tl.constexpr = D2 - 1 if VPOS else D2
    out = ((b * H + h).to(tl.int64) * N + n) * D
    o0, o1, o2, o3 = tl.arange(0, PD0), tl.arange(0, PD1), tl.arange(0, PD2), tl.arange(0, PD3)
    k0, k1, k2, k3 = (o0 < D0)[None, :], (o1 < D1)[None, :], (o2 < D2)[None, :], (o3 < D3)[None, :]     # the padded columns (widths not a power of two)
    full = rm[:, None]
    for t in tl.static_range(3):                                                                    # q, k, v
        if t < 2:
            b2 = t * H * D2 + h * D2
            m2 = full & (o2 < D2)[None, :]
        else:
            b2 = 2 * H * D2 + h * DV2
            m2 = full & (o2 < DV2)[None, :]
        b0 = t * H * D0 + h * D0
        x0 = _ld(P0, r64, 0, 1, W0, b0, o0, full & k0)
        x1 = _ld(P1, r64, 0, 1, W1, t * H * D1 + h * D1, o1, full & k1)
        xa, xb, xc = _ld(P2, r64, 0, 3, W2, b2, o2, m2), _ld(P2, r64, 1, 3, W2, b2, o2, m2), _ld(P2, r64, 2, 3, W2, b2, o2, m2)
        b3 = t * H * D3 + h * D3
        ya, yb, yc = _ld(P3, r64, 0, 3, W3, b3, o3, full & k3), _ld(P3, r64, 1, 3, W3, b3, o3, full & k3), _ld(P3, r64, 2, 3, W3, b3, o3, full & k3)
        if t < 2:
            NW = QW if t == 0 else KW
            rs = tl.math.rsqrt((tl.sum(x0 * x0, 1) + tl.sum(x1 * x1, 1)) / (D0 + D1) + eps)
            rv = tl.math.rsqrt((tl.sum(xa * xa + xb * xb + xc * xc, 1) + tl.sum(ya * ya + yb * yb + yc * yc, 1)) / (3 * (D2 + D3)) + eps)
            g0, g1 = tl.load(NW + o0, mask=o0 < D0, other=0.0), tl.load(NW + D0 + o1, mask=o1 < D1, other=0.0)
            g2, g3 = tl.load(NW + D0 + D1 + o2, mask=o2 < D2, other=0.0), tl.load(NW + D0 + D1 + D2 + o3, mask=o3 < D3, other=0.0)
            if F > 0:
                xp = _ld(P0, r64, 0, 1, W0, b0, o0 ^ 1, full & k0) * rs[:, None] * tl.load(NW + (o0 ^ 1), mask=(o0 ^ 1) < D0, other=0.0)[None, :]
            x0 = x0 * rs[:, None] * g0[None, :]
            x1 = x1 * rs[:, None] * g1[None, :]
            s2, s3 = rv[:, None] * g2[None, :], rv[:, None] * g3[None, :]
            xa, xb, xc = xa * s2, xb * s2, xc * s2
            ya, yb, yc = ya * s3, yb * s3, yc * s3
            if F > 0:
                ang = tl.load(ANG + n[:, None] * F + (o0 // 2)[None, :], mask=full & (o0 < 2 * F)[None, :], other=0.0)
                x0 = _rope(x0, xp, tl.cos(ang), tl.sin(ang), o0, F, 1.0)
        elif VPOS:                                                                                    # the positions: the last 1o value channel
            last = (o2 == D2 - 1)[None, :]
            pb = POS + (b.to(tl.int64) * N + n) * 3
            xa = tl.where(last, tl.load(pb, mask=rm, other=0.0)[:, None], xa)
            xb = tl.where(last, tl.load(pb + 1, mask=rm, other=0.0)[:, None], xb)
            xc = tl.where(last, tl.load(pb + 2, mask=rm, other=0.0)[:, None], xc)
        dst = Q if t == 0 else (K if t == 1 else V)
        _sth(dst, out, 0, o0, full & k0, x0)
        _sth(dst, out, D0, o1, full & k1, x1)
        _sth(dst, out, D0 + D1, o2, full & k2, xa)
        _sth(dst, out, D0 + D1 + D2, o2, full & k2, xb)
        _sth(dst, out, D0 + D1 + 2 * D2, o2, full & k2, xc)
        _sth(dst, out, D0 + D1 + 3 * D2, o3, full & k3, ya)
        _sth(dst, out, D0 + D1 + 3 * D2 + D3, o3, full & k3, yb)
        _sth(dst, out, D0 + D1 + 3 * D2 + 2 * D3, o3, full & k3, yc)


@triton.jit
def _norm_bwd(x, dxh, r, nn):
    """x [BLOCK, d] of the group, dxh the gradient of x * r (r = rsqrt(sum_group x^2 / nn + eps)); returns (the part of dx, sum dxh x) -- the group sum is added by the caller"""
    return r[:, None] * dxh, tl.sum(dxh * x, 1)


@triton.jit
def _pack_bwd(P0, P1, P2, P3, ANG, QW, KW, DQ, DK, DV, DP0, DP1, DP2, DP3, DQW, DKW, M, N, eps, H: tl.constexpr,
              D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
              PD0: tl.constexpr, PD1: tl.constexpr, PD2: tl.constexpr, PD3: tl.constexpr, F: tl.constexpr, VPOS: tl.constexpr, BLOCK: tl.constexpr):
    """dq, dk, dv [B, H, N, D] -> d(projections) DP_k (the layout of P_k) and the partial gradients of the norm scales DQW / DKW [programs, d0 + d1 + d2 + d3]"""
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    rm = rows < M
    b, n = rows // N, rows % N
    r64 = rows.to(tl.int64)
    D: tl.constexpr = D0 + D1 + 3 * D2 + 3 * D3
    W0: tl.constexpr = 3 * H * D0
    W1: tl.constexpr = 3 * H * D1
    W2: tl.constexpr = 3 * H * D2 - (H if VPOS else 0)
    W3: tl.constexpr = 3 * H * D3
    DV2: tl.constexpr = D2 - 1 if VPOS else D2
    GW: tl.constexpr = D0 + D1 + D2 + D3
    out = ((b * H + h).to(tl.int64) * N + n) * D
    o0, o1, o2, o3 = tl.arange(0, PD0), tl.arange(0, PD1), tl.arange(0, PD2), tl.arange(0, PD3)
    k0, k1, k2, k3 = (o0 < D0)[None, :], (o1 < D1)[None, :], (o2 < D2)[None, :], (o3 < D3)[None, :]     # the padded columns (widths not a power of two)
    full = rm[:, None]
    prog = (pid * H + h).to(tl.int64) * GW
    for t in tl.static_range(3):
        src = DQ if t == 0 else (DK if t == 1 else DV)
        g0_ = _ldh(src, out, 0, o0, full & k0)
        g1_ = _ldh(src, out, D0, o1, full & k1)
        ga, gb, gc = _ldh(src, out, D0 + D1, o2, full & k2), _ldh(src, out, D0 + D1 + D2, o2, full & k2), _ldh(src, out, D0 + D1 + 2 * D2, o2, full & k2)
        ha, hb, hc = _ldh(src, out, D0 + D1 + 3 * D2, o3, full & k3), _ldh(src, out, D0 + D1 + 3 * D2 + D3, o3, full & k3), _ldh(src, out, D0 + D1 + 3 * D2 + 2 * D3, o3, full & k3)
        b0, b1, b3 = t * H * D0 + h * D0, t * H * D1 + h * D1, t * H * D3 + h * D3
        if t < 2:
            b2 = t * H * D2 + h * D2
            NW = QW if t == 0 else KW
            DW = DQW if t == 0 else DKW
            x0 = _ld(P0, r64, 0, 1, W0, b0, o0, full & k0)
            x1 = _ld(P1, r64, 0, 1, W1, b1, o1, full & k1)
            xa, xb, xc = _ld(P2, r64, 0, 3, W2, b2, o2, full & k2), _ld(P2, r64, 1, 3, W2, b2, o2, full & k2), _ld(P2, r64, 2, 3, W2, b2, o2, full & k2)
            ya, yb, yc = _ld(P3, r64, 0, 3, W3, b3, o3, full & k3), _ld(P3, r64, 1, 3, W3, b3, o3, full & k3), _ld(P3, r64, 2, 3, W3, b3, o3, full & k3)
            rs = tl.math.rsqrt((tl.sum(x0 * x0, 1) + tl.sum(x1 * x1, 1)) / (D0 + D1) + eps)
            rv = tl.math.rsqrt((tl.sum(xa * xa + xb * xb + xc * xc, 1) + tl.sum(ya * ya + yb * yb + yc * yc, 1)) / (3 * (D2 + D3)) + eps)
            w0, w1 = tl.load(NW + o0, mask=o0 < D0, other=0.0), tl.load(NW + D0 + o1, mask=o1 < D1, other=0.0)
            w2, w3 = tl.load(NW + D0 + D1 + o2, mask=o2 < D2, other=0.0), tl.load(NW + D0 + D1 + D2 + o3, mask=o3 < D3, other=0.0)
            if F > 0:                                                   # the transpose of the RoPE: the gradient of the normalised 0e channels
                ang = tl.load(ANG + n[:, None] * F + (o0 // 2)[None, :], mask=full & (o0 < 2 * F)[None, :], other=0.0)
                gp = _ldh(src, out, 0, o0 ^ 1, full & k0)
                g0_ = _rope(g0_, gp, tl.cos(ang), tl.sin(ang), o0, F, -1.0)
            # the scales: d w = sum_rows g * x * r ;  the gradient of x * r: g * w
            tl.store(DW + prog + o0, tl.sum(tl.where(full, g0_ * x0 * rs[:, None], 0.0), 0), mask=o0 < D0)
            tl.store(DW + prog + D0 + o1, tl.sum(tl.where(full, g1_ * x1 * rs[:, None], 0.0), 0), mask=o1 < D1)
            tl.store(DW + prog + D0 + D1 + o2, tl.sum(tl.where(full, (ga * xa + gb * xb + gc * xc) * rv[:, None], 0.0), 0), mask=o2 < D2)
            tl.store(DW + prog + D0 + D1 + D2 + o3, tl.sum(tl.where(full, (ha * ya + hb * yb + hc * yc) * rv[:, None], 0.0), 0), mask=o3 < D3)
            g0_, g1_ = g0_ * w0[None, :], g1_ * w1[None, :]
            ga, gb, gc = ga * w2[None, :], gb * w2[None, :], gc * w2[None, :]
            ha, hb, hc = ha * w3[None, :], hb * w3[None, :], hc * w3[None, :]
            # x * r with r = rsqrt(sum x^2 / nn + eps): dx = r g - x r^3 sum(g x) / nn, over every group
            ss = (tl.sum(g0_ * x0, 1) + tl.sum(g1_ * x1, 1)) * rs * rs * rs / (D0 + D1)
            sv = (tl.sum(ga * xa + gb * xb + gc * xc, 1) + tl.sum(ha * ya + hb * yb + hc * yc, 1)) * rv * rv * rv / (3 * (D2 + D3))
            g0_ = g0_ * rs[:, None] - x0 * ss[:, None]
            g1_ = g1_ * rs[:, None] - x1 * ss[:, None]
            ga, gb, gc = ga * rv[:, None] - xa * sv[:, None], gb * rv[:, None] - xb * sv[:, None], gc * rv[:, None] - xc * sv[:, None]
            ha, hb, hc = ha * rv[:, None] - ya * sv[:, None], hb * rv[:, None] - yb * sv[:, None], hc * rv[:, None] - yc * sv[:, None]
            m2 = full & (o2 < D2)[None, :]
        else:
            b2 = 2 * H * D2 + h * DV2
            m2 = full & (o2 < DV2)[None, :]                             # the position channel of v gets no gradient
        _st(DP0, r64, 0, 1, W0, b0, o0, full & k0, g0_)
        _st(DP1, r64, 0, 1, W1, b1, o1, full & k1, g1_)
        _st(DP2, r64, 0, 3, W2, b2, o2, m2, ga)
        _st(DP2, r64, 1, 3, W2, b2, o2, m2, gb)
        _st(DP2, r64, 2, 3, W2, b2, o2, m2, gc)
        _st(DP3, r64, 0, 3, W3, b3, o3, full & k3, ha)
        _st(DP3, r64, 1, 3, W3, b3, o3, full & k3, hb)
        _st(DP3, r64, 2, 3, W3, b3, o3, full & k3, hc)


# ------------------------------------------------------------------------------------------------------------------------------------------- out unpack
@triton.jit
def _unpack_fwd(O, G, POS, Y0, Y1, Y2, Y3, M, N, length, H: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
              PD0: tl.constexpr, PD1: tl.constexpr, PD2: tl.constexpr, PD3: tl.constexpr,
                VPOS: tl.constexpr, BLOCK: tl.constexpr):
    """o [B, H, N, D], gates G [M, H (d0 + d1 + d2 + d3)] (the kinds in order, head h: h d_k ..) -> Y_k [M, (3,) H d_k]"""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    rm = rows < M
    b, n = rows // N, rows % N
    r64 = rows.to(tl.int64)
    D: tl.constexpr = D0 + D1 + 3 * D2 + 3 * D3
    GW: tl.constexpr = H * (D0 + D1 + D2 + D3)
    out = ((b * H + h).to(tl.int64) * N + n) * D
    o0, o1, o2, o3 = tl.arange(0, PD0), tl.arange(0, PD1), tl.arange(0, PD2), tl.arange(0, PD3)
    k0, k1, k2, k3 = (o0 < D0)[None, :], (o1 < D1)[None, :], (o2 < D2)[None, :], (o3 < D3)[None, :]     # the padded columns (widths not a power of two)
    full = rm[:, None]
    ga0, ga1 = _ld(G, r64, 0, 1, GW, h * D0, o0, full & k0), _ld(G, r64, 0, 1, GW, H * D0 + h * D1, o1, full & k1)
    ga2, ga3 = _ld(G, r64, 0, 1, GW, H * (D0 + D1) + h * D2, o2, full & k2), _ld(G, r64, 0, 1, GW, H * (D0 + D1 + D2) + h * D3, o3, full & k3)
    _st(Y0, r64, 0, 1, H * D0, h * D0, o0, full & k0, _ldh(O, out, 0, o0, full & k0) * ga0)
    _st(Y1, r64, 0, 1, H * D1, h * D1, o1, full & k1, _ldh(O, out, D0, o1, full & k1) * ga1)
    xa, xb, xc = _ldh(O, out, D0 + D1, o2, full & k2), _ldh(O, out, D0 + D1 + D2, o2, full & k2), _ldh(O, out, D0 + D1 + 2 * D2, o2, full & k2)
    if VPOS:                                                            # the direction message squash(sum_j alpha_ij x_j - x_i) in place of the positions
        pb = POS + (b.to(tl.int64) * N + n) * 3
        last = (o2 == D2 - 1)[None, :]
        ua = tl.sum(tl.where(last, xa, 0.0), 1) - tl.load(pb, mask=rm, other=0.0)
        ub = tl.sum(tl.where(last, xb, 0.0), 1) - tl.load(pb + 1, mask=rm, other=0.0)
        uc = tl.sum(tl.where(last, xc, 0.0), 1) - tl.load(pb + 2, mask=rm, other=0.0)
        f = length / tl.sqrt(length * length + ua * ua + ub * ub + uc * uc)
        xa, xb, xc = tl.where(last, (ua * f)[:, None], xa), tl.where(last, (ub * f)[:, None], xb), tl.where(last, (uc * f)[:, None], xc)
    _st(Y2, r64, 0, 3, H * D2, h * D2, o2, full & k2, xa * ga2)
    _st(Y2, r64, 1, 3, H * D2, h * D2, o2, full & k2, xb * ga2)
    _st(Y2, r64, 2, 3, H * D2, h * D2, o2, full & k2, xc * ga2)
    ya, yb, yc = _ldh(O, out, D0 + D1 + 3 * D2, o3, full & k3), _ldh(O, out, D0 + D1 + 3 * D2 + D3, o3, full & k3), _ldh(O, out, D0 + D1 + 3 * D2 + 2 * D3, o3, full & k3)
    _st(Y3, r64, 0, 3, H * D3, h * D3, o3, full & k3, ya * ga3)
    _st(Y3, r64, 1, 3, H * D3, h * D3, o3, full & k3, yb * ga3)
    _st(Y3, r64, 2, 3, H * D3, h * D3, o3, full & k3, yc * ga3)


@triton.jit
def _unpack_bwd(O, G, POS, DY0, DY1, DY2, DY3, DO, DG, M, N, length, H: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr,
                D3: tl.constexpr, PD0: tl.constexpr, PD1: tl.constexpr, PD2: tl.constexpr, PD3: tl.constexpr, VPOS: tl.constexpr, BLOCK: tl.constexpr):
    """dY_k -> do [B, H, N, D] (the layout of o), dgates [M, GW]"""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    rm = rows < M
    b, n = rows // N, rows % N
    r64 = rows.to(tl.int64)
    D: tl.constexpr = D0 + D1 + 3 * D2 + 3 * D3
    GW: tl.constexpr = H * (D0 + D1 + D2 + D3)
    out = ((b * H + h).to(tl.int64) * N + n) * D
    o0, o1, o2, o3 = tl.arange(0, PD0), tl.arange(0, PD1), tl.arange(0, PD2), tl.arange(0, PD3)
    k0, k1, k2, k3 = (o0 < D0)[None, :], (o1 < D1)[None, :], (o2 < D2)[None, :], (o3 < D3)[None, :]     # the padded columns (widths not a power of two)
    full = rm[:, None]
    ga0, ga1 = _ld(G, r64, 0, 1, GW, h * D0, o0, full & k0), _ld(G, r64, 0, 1, GW, H * D0 + h * D1, o1, full & k1)
    ga2, ga3 = _ld(G, r64, 0, 1, GW, H * (D0 + D1) + h * D2, o2, full & k2), _ld(G, r64, 0, 1, GW, H * (D0 + D1 + D2) + h * D3, o3, full & k3)
    # scalars
    dy0, x0 = _ld(DY0, r64, 0, 1, H * D0, h * D0, o0, full & k0), _ldh(O, out, 0, o0, full & k0)
    _sth(DO, out, 0, o0, full & k0, dy0 * ga0)
    _st(DG, r64, 0, 1, GW, h * D0, o0, full & k0, dy0 * x0)
    dy1, x1 = _ld(DY1, r64, 0, 1, H * D1, h * D1, o1, full & k1), _ldh(O, out, D0, o1, full & k1)
    _sth(DO, out, D0, o1, full & k1, dy1 * ga1)
    _st(DG, r64, 0, 1, GW, H * D0 + h * D1, o1, full & k1, dy1 * x1)
    # 1o
    da, db, dc = _ld(DY2, r64, 0, 3, H * D2, h * D2, o2, full & k2), _ld(DY2, r64, 1, 3, H * D2, h * D2, o2, full & k2), _ld(DY2, r64, 2, 3, H * D2, h * D2, o2, full & k2)
    xa, xb, xc = _ldh(O, out, D0 + D1, o2, full & k2), _ldh(O, out, D0 + D1 + D2, o2, full & k2), _ldh(O, out, D0 + D1 + 2 * D2, o2, full & k2)
    ea, eb, ec = da * ga2, db * ga2, dc * ga2                          # the gradient of the (direction-replaced) values
    if VPOS:
        pb = POS + (b.to(tl.int64) * N + n) * 3
        last = (o2 == D2 - 1)[None, :]
        ua = tl.sum(tl.where(last, xa, 0.0), 1) - tl.load(pb, mask=rm, other=0.0)
        ub = tl.sum(tl.where(last, xb, 0.0), 1) - tl.load(pb + 1, mask=rm, other=0.0)
        uc = tl.sum(tl.where(last, xc, 0.0), 1) - tl.load(pb + 2, mask=rm, other=0.0)
        s2 = length * length + ua * ua + ub * ub + uc * uc
        f = length / tl.sqrt(s2)
        va, vb, vc = tl.sum(tl.where(last, ea, 0.0), 1), tl.sum(tl.where(last, eb, 0.0), 1), tl.sum(tl.where(last, ec, 0.0), 1)
        dot = (ua * va + ub * vb + uc * vc) / s2
        # d squash(u) = f (v - u (u . v) / s2)
        ea = tl.where(last, (f * (va - ua * dot))[:, None], ea)
        eb = tl.where(last, (f * (vb - ub * dot))[:, None], eb)
        ec = tl.where(last, (f * (vc - uc * dot))[:, None], ec)
        xa, xb, xc = tl.where(last, (ua * f)[:, None], xa), tl.where(last, (ub * f)[:, None], xb), tl.where(last, (uc * f)[:, None], xc)
    _sth(DO, out, D0 + D1, o2, full & k2, ea)
    _sth(DO, out, D0 + D1 + D2, o2, full & k2, eb)
    _sth(DO, out, D0 + D1 + 2 * D2, o2, full & k2, ec)
    _st(DG, r64, 0, 1, GW, H * (D0 + D1) + h * D2, o2, full & k2, da * xa + db * xb + dc * xc)
    # 1e
    da, db, dc = _ld(DY3, r64, 0, 3, H * D3, h * D3, o3, full & k3), _ld(DY3, r64, 1, 3, H * D3, h * D3, o3, full & k3), _ld(DY3, r64, 2, 3, H * D3, h * D3, o3, full & k3)
    ya, yb, yc = _ldh(O, out, D0 + D1 + 3 * D2, o3, full & k3), _ldh(O, out, D0 + D1 + 3 * D2 + D3, o3, full & k3), _ldh(O, out, D0 + D1 + 3 * D2 + 2 * D3, o3, full & k3)
    _sth(DO, out, D0 + D1 + 3 * D2, o3, full & k3, da * ga3)
    _sth(DO, out, D0 + D1 + 3 * D2 + D3, o3, full & k3, db * ga3)
    _sth(DO, out, D0 + D1 + 3 * D2 + 2 * D3, o3, full & k3, dc * ga3)
    _st(DG, r64, 0, 1, GW, H * (D0 + D1 + D2) + h * D3, o3, full & k3, da * ya + db * yb + dc * yc)


# ------------------------------------------------------------------------------------------------------------------------------------------- torch ops
def _padded(dims):
    """the power-of-two register widths of the kinds (the columns beyond the true width are masked)"""
    return {f"PD{i}": max(2, triton.next_power_of_2(d)) for i, d in enumerate(dims)}


def _grid(M: int, H: int):
    return (triton.cdiv(M, BLOCK), H)


@torch.library.custom_op("pomelo::qkv_pack_fwd", mutates_args=())
def _pack_fwd_op(p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor, pos: torch.Tensor, angles: torch.Tensor, qw: torch.Tensor,
                 kw: torch.Tensor, B: int, N: int, H: int, dims: List[int], eps: float, vpos: bool) -> List[torch.Tensor]:
    d0, d1, d2, d3 = dims
    D = d0 + d1 + 3 * d2 + 3 * d3
    q, k, v = (torch.empty(B, H, N, D, device=p0.device, dtype=p0.dtype) for _ in range(3))
    M = B * N
    _pack_fwd[_grid(M, H)](p0, p1, p2, p3, pos, angles, qw, kw, q, k, v, M, N, eps, H=H, D0=d0, D1=d1, D2=d2, D3=d3, **_padded(dims), F=angles.shape[-1], VPOS=vpos,
                           BLOCK=BLOCK, num_warps=WARPS)
    return [q, k, v]


@_pack_fwd_op.register_fake
def _(p0, p1, p2, p3, pos, angles, qw, kw, B, N, H, dims, eps, vpos):
    D = dims[0] + dims[1] + 3 * dims[2] + 3 * dims[3]
    return [p0.new_empty(B, H, N, D) for _ in range(3)]


@torch.library.custom_op("pomelo::qkv_pack_bwd", mutates_args=())
def _pack_bwd_op(dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor,
                 angles: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, N: int, H: int, dims: List[int], eps: float, vpos: bool) -> List[torch.Tensor]:
    d0, d1, d2, d3 = dims
    M = p0.shape[0]
    dq, dk, dv = (x.contiguous() for x in (dq, dk, dv))
    dps = [torch.zeros_like(p) if (i == 2 and vpos) else torch.empty_like(p) for i, p in enumerate((p0, p1, p2, p3))]
    progs = triton.cdiv(M, BLOCK)
    dqw = torch.empty(progs * H, d0 + d1 + d2 + d3, device=p0.device, dtype=torch.float32)
    dkw = torch.empty_like(dqw)
    _pack_bwd[_grid(M, H)](p0, p1, p2, p3, angles, qw, kw, dq, dk, dv, *dps, dqw, dkw, M, N, eps, H=H, D0=d0, D1=d1, D2=d2, D3=d3, **_padded(dims), F=angles.shape[-1],
                           VPOS=vpos, BLOCK=BLOCK, num_warps=WARPS)
    return dps + [dqw.sum(0), dkw.sum(0)]


@_pack_bwd_op.register_fake
def _(dq, dk, dv, p0, p1, p2, p3, angles, qw, kw, N, H, dims, eps, vpos):
    w = sum(dims)
    return [torch.empty_like(p) for p in (p0, p1, p2, p3)] + [qw.new_empty(w, dtype=torch.float32), kw.new_empty(w, dtype=torch.float32)]


def _pack_setup(ctx, inputs, output):
    p0, p1, p2, p3, pos, angles, qw, kw, B, N, H, dims, eps, vpos = inputs
    ctx.save_for_backward(p0, p1, p2, p3, angles, qw, kw)
    ctx.conf = (N, H, dims, eps, vpos)


def _pack_backward(ctx, grads):
    p0, p1, p2, p3, angles, qw, kw = ctx.saved_tensors
    dq, dk, dv = (g if g is not None else torch.zeros(1) for g in grads)
    g = _pack_bwd_op(dq, dk, dv, p0, p1, p2, p3, angles, qw, kw, *ctx.conf)
    return g[0], g[1], g[2], g[3], None, None, g[4].to(qw.dtype), g[5].to(kw.dtype), None, None, None, None, None, None


_pack_fwd_op.register_autograd(_pack_backward, setup_context=_pack_setup)


@torch.library.custom_op("pomelo::out_unpack_fwd", mutates_args=())
def _unpack_fwd_op(o: torch.Tensor, gates: torch.Tensor, pos: torch.Tensor, N: int, H: int, dims: List[int], length: float, vpos: bool) -> List[torch.Tensor]:
    d0, d1, d2, d3 = dims
    B = o.shape[0]
    M = B * N
    ys = [torch.empty(M, *((3,) if i >= 2 else ()), H * d, device=o.device, dtype=o.dtype) for i, d in enumerate(dims)]
    _unpack_fwd[_grid(M, H)](o.contiguous(), gates.contiguous(), pos, *ys, M, N, length, H=H, D0=d0, D1=d1, D2=d2, D3=d3, **_padded(dims), VPOS=vpos, BLOCK=BLOCK, num_warps=WARPS)
    return ys


@_unpack_fwd_op.register_fake
def _(o, gates, pos, N, H, dims, length, vpos):
    M = o.shape[0] * N
    return [o.new_empty(M, *((3,) if i >= 2 else ()), H * d) for i, d in enumerate(dims)]


@torch.library.custom_op("pomelo::out_unpack_bwd", mutates_args=())
def _unpack_bwd_op(dy0: torch.Tensor, dy1: torch.Tensor, dy2: torch.Tensor, dy3: torch.Tensor, o: torch.Tensor, gates: torch.Tensor, pos: torch.Tensor,
                   N: int, H: int, dims: List[int], length: float, vpos: bool) -> List[torch.Tensor]:
    d0, d1, d2, d3 = dims
    M = o.shape[0] * N
    do = torch.empty_like(o)
    dg = torch.empty_like(gates)
    _unpack_bwd[_grid(M, H)](o, gates, pos, dy0.contiguous(), dy1.contiguous(), dy2.contiguous(), dy3.contiguous(), do, dg, M, N, length,
                             H=H, D0=d0, D1=d1, D2=d2, D3=d3, **_padded(dims), VPOS=vpos, BLOCK=BLOCK, num_warps=WARPS)
    return [do, dg]


@_unpack_bwd_op.register_fake
def _(dy0, dy1, dy2, dy3, o, gates, pos, N, H, dims, length, vpos):
    return [torch.empty_like(o), torch.empty_like(gates)]


def _unpack_setup(ctx, inputs, output):
    o, gates, pos, N, H, dims, length, vpos = inputs
    ctx.save_for_backward(o.contiguous(), gates.contiguous(), pos)
    ctx.conf = (N, H, dims, length, vpos)


def _unpack_backward(ctx, grads):
    o, gates, pos = ctx.saved_tensors
    dys = [g if g is not None else torch.zeros(1, device=o.device, dtype=o.dtype) for g in grads]
    do, dg = _unpack_bwd_op(*dys, o, gates, pos, *ctx.conf)
    return do, dg, None, None, None, None, None, None


_unpack_fwd_op.register_autograd(_unpack_backward, setup_context=_unpack_setup)


def qkv_pack(qkv: dict, pos: torch.Tensor, angles: torch.Tensor, q_norm, k_norm, heads: int, hmult: dict, eps: float = 1e-5, value_position: bool = True):
    """qkv {kind: [B, N, (3,) W]} (TypedLinear outputs), pos [B, N, 3], angles [N, F] -> q, k, v [B, H, N, D] (the dtype of the projections)"""
    B, N = pos.shape[:2]
    dims = [hmult[k] for k in KINDS]
    if dims[0] % 2:
        raise ValueError(f"qkv_pack needs an even number of 0e channels per head (the RoPE pairs), got {dims}")
    dev = qkv["0e"].device.type
    dt = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else qkv["0e"].dtype     # the matmul dtype (the 0e bias promotes to float32)
    ps = [qkv[k].reshape(B * N, *((3,) if k in ("1o", "1e") else ()), -1).to(dt).contiguous() for k in KINDS]
    qw = torch.cat([q_norm[k].float() for k in KINDS])
    kw = torch.cat([k_norm[k].float() for k in KINDS])
    q, k, v = _pack_fwd_op(*ps, pos.detach().float().contiguous(), angles.detach().float().contiguous(), qw, kw, B, N, heads, dims, eps, value_position)
    return q, k, v


def out_unpack(o: torch.Tensor, gates: torch.Tensor, pos: torch.Tensor, heads: int, hmult: dict, length: float, value_position: bool = True) -> dict:
    """o [B, H, N, D], gates [B, N, G] (sigmoid, the kinds in order), pos [B, N, 3] -> {kind: [B, N, (3,) H d_k]}"""
    B, N = pos.shape[:2]
    dims = [hmult[k] for k in KINDS]
    ys = _unpack_fwd_op(o, gates.reshape(B * N, -1).to(o.dtype), pos.detach().float().contiguous(), N, heads, dims, float(length), value_position)
    return {k: y.reshape(B, N, *y.shape[1:]) for k, y in zip(KINDS, ys)}
