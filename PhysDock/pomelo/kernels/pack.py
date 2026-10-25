"""Triton kernels around Pomelo's attention (PhysDock.pomelo.primitives.attentions, the head_mult layout), forward and backward:

  qkv_pack     the outputs of the qkv projection {kind: [M, (3,) W_k]} (q | k | v of the kind, component-major for the vectors) -> q, k, v [B, H, N, D] in one pass: the
               split into q / k / v and into heads, the head norms (the RMS of the scalars of a head and of its vector components, apart, times the learned scales),
               the RoPE of the 0e channels, the positions as the last 1o value channel, the flattening of every head and the transpose
  out_unpack   the output of the attention o [B, H, N, D] and the gates [M, G] -> the gated inputs of the out projection {kind: [M, (3,) H d_k]} in one pass: the split
               into kinds, the direction message (squash(sum_j alpha_ij x_j - x_i)) in place of the positions, the merge of the heads, times the gates

What torch (compiled) runs as ~100 small kernels per attention (chunks, views, the norm reductions, the RoPE stack, the concatenations and their backward), here is
one kernel per direction. The math is that of the torch path (the backward the exact gradient of the same expressions), in float32 between the loads and the
stores; the outputs are in the dtype of the inputs (float16 under autocast, as the projections).

Every program takes a block of rows and all heads ([BLOCK, H, d] tensors): the columns of a kind of the projection (h d_k .. for head h) are read as one contiguous
range per row, the rows of q / k / v [B, H, N, D] written whole; the widths need not be powers of two (padded in registers, masked). The number of heads must be
a power of two.

A head of q / k / v (D = d0 + d1 + 3 d2 + 3 d3): [0e (d0) | 0o (d1) | 1o x (d2) y (d2) z (d2) | 1e x y z (d3 each)]; the projection of a kind [M, (3,) 2 H d_k + Cv_k]:
q the first H d_k channels (head h: h d_k ..), k the next, v the last Cv_k (1o with the positions in the value: H (d2 - 1)).
"""
from typing import List

import torch
import triton
import triton.language as tl

KINDS = ("0e", "0o", "1o", "1e")
ROWS = 1024                 # BLOCK x H x (widest padded kind) per program (the block of rows a power of two, at least 1)
WARPS = 4


# ------------------------------------------------------------------------------------------------------------------------------------------- helpers
@triton.jit
def _cols(H: tl.constexpr, PD: tl.constexpr, D: tl.constexpr):
    """the [H, PD] column offsets h D + c of the heads in a row of width H D, and their mask c < D"""
    oh, oc = tl.arange(0, H), tl.arange(0, PD)
    return oh[:, None] * D + oc[None, :], (oc < D)[None, :] & (oh >= 0)[:, None]


@triton.jit
def _ld3(P, r64, comp: tl.constexpr, R: tl.constexpr, W: tl.constexpr, base, cols, cmask, rm):
    """[BLOCK, H, PD] float32 of P [M, R, W] at component comp, columns base + cols"""
    return tl.load(P + ((r64 * R + comp) * W + base)[:, None, None] + cols[None], mask=rm[:, None, None] & cmask[None], other=0.0).to(tl.float32)


@triton.jit
def _st3(P, r64, comp: tl.constexpr, R: tl.constexpr, W: tl.constexpr, base, cols, cmask, rm, x):
    tl.store(P + ((r64 * R + comp) * W + base)[:, None, None] + cols[None], x.to(P.dtype.element_ty), mask=rm[:, None, None] & cmask[None])


@triton.jit
def _hoff(b, n, N, H: tl.constexpr, D: tl.constexpr):
    """[BLOCK, H] offsets of the rows of q / k / v [B, H, N, D]"""
    oh = tl.arange(0, H)
    return ((b.to(tl.int64)[:, None] * H + oh[None, :]) * N + n[:, None]) * D


@triton.jit
def _ldh3(X, hoff, start: tl.constexpr, PD: tl.constexpr, DK: tl.constexpr, rm):
    oc = tl.arange(0, PD)
    return tl.load(X + hoff[:, :, None] + start + oc[None, None, :], mask=rm[:, None, None] & (oc < DK)[None, None, :], other=0.0).to(tl.float32)


@triton.jit
def _sth3(X, hoff, start: tl.constexpr, PD: tl.constexpr, DK: tl.constexpr, rm, x):
    oc = tl.arange(0, PD)
    tl.store(X + hoff[:, :, None] + start + oc[None, None, :], x.to(X.dtype.element_ty), mask=rm[:, None, None] & (oc < DK)[None, None, :])


@triton.jit
def _gate(G, r64, GW: tl.constexpr, base: tl.constexpr, H: tl.constexpr, PD: tl.constexpr, D: tl.constexpr, rm):
    cols, cm = _cols(H, PD, D)
    return tl.load(G + (r64 * GW + base)[:, None, None] + cols[None], mask=rm[:, None, None] & cm[None], other=0.0).to(tl.float32)


@triton.jit
def _rope(x, xp, c, s, oc, F: tl.constexpr, SIGN: tl.constexpr):
    """[BLOCK, H, PD]: out[i] = x[i] c + sgn_i x[i^1] s for i < 2 F (sgn_i = -1 for even i, +1 for odd: the RoPE; SIGN = -1: its transpose, the backward); xp = x[i^1]"""
    sign = tl.where((oc % 2) == 0, -1.0, 1.0) * SIGN
    return tl.where((oc < 2 * F)[None, None, :], x * c + sign[None, None, :] * xp * s, x)


@triton.jit
def _scale(W, off: tl.constexpr, PD: tl.constexpr, D: tl.constexpr):
    oc = tl.arange(0, PD)
    return tl.load(W + off + oc, mask=oc < D, other=0.0)[None, None, :]


# ------------------------------------------------------------------------------------------------------------------------------------------- qkv pack
@triton.jit
def _pack_fwd(P0, P1, P2, P3, POS, ANG, QW, KW, Q, K, V, M, N, eps, H: tl.constexpr,
              D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
              PD0: tl.constexpr, PD1: tl.constexpr, PD2: tl.constexpr, PD3: tl.constexpr, F: tl.constexpr, VPOS: tl.constexpr, BLOCK: tl.constexpr):
    """QW / KW: the q / k norm scales of the kinds concatenated [d0 + d1 + d2 + d3]"""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rm = rows < M
    b, n = rows // N, rows % N
    r64 = rows.to(tl.int64)
    D: tl.constexpr = D0 + D1 + 3 * D2 + 3 * D3
    W0: tl.constexpr = 3 * H * D0
    W1: tl.constexpr = 3 * H * D1
    W2: tl.constexpr = 3 * H * D2 - (H if VPOS else 0)
    W3: tl.constexpr = 3 * H * D3
    DV2: tl.constexpr = D2 - 1 if VPOS else D2
    hoff = _hoff(b, n, N, H, D)
    c0, k0 = _cols(H, PD0, D0)
    c1, k1 = _cols(H, PD1, D1)
    c2, k2 = _cols(H, PD2, D2)
    c3, k3 = _cols(H, PD3, D3)
    cv2, kv2 = _cols(H, PD2, DV2)
    oc0, oc2 = tl.arange(0, PD0), tl.arange(0, PD2)
    for t in tl.static_range(3):                                                                    # q, k, v
        x0 = _ld3(P0, r64, 0, 1, W0, t * H * D0, c0, k0, rm)
        x1 = _ld3(P1, r64, 0, 1, W1, t * H * D1, c1, k1, rm)
        if t < 2:
            xa, xb, xc = _ld3(P2, r64, 0, 3, W2, t * H * D2, c2, k2, rm), _ld3(P2, r64, 1, 3, W2, t * H * D2, c2, k2, rm), _ld3(P2, r64, 2, 3, W2, t * H * D2, c2, k2, rm)
        else:
            xa, xb, xc = _ld3(P2, r64, 0, 3, W2, 2 * H * D2, cv2, kv2, rm), _ld3(P2, r64, 1, 3, W2, 2 * H * D2, cv2, kv2, rm), _ld3(P2, r64, 2, 3, W2, 2 * H * D2, cv2, kv2, rm)
        ya, yb, yc = _ld3(P3, r64, 0, 3, W3, t * H * D3, c3, k3, rm), _ld3(P3, r64, 1, 3, W3, t * H * D3, c3, k3, rm), _ld3(P3, r64, 2, 3, W3, t * H * D3, c3, k3, rm)
        if t < 2:
            NW = QW if t == 0 else KW
            rs = tl.math.rsqrt((tl.sum(x0 * x0, 2) + tl.sum(x1 * x1, 2)) / (D0 + D1) + eps)                                # [BLOCK, H]
            rv = tl.math.rsqrt((tl.sum(xa * xa + xb * xb + xc * xc, 2) + tl.sum(ya * ya + yb * yb + yc * yc, 2)) / (3 * (D2 + D3)) + eps)
            if F > 0:
                xp = _ld3(P0, r64, 0, 1, W0, t * H * D0, c0 ^ 1, k0, rm) * rs[:, :, None] * tl.load(NW + (oc0 ^ 1), mask=(oc0 ^ 1) < D0, other=0.0)[None, None, :]
            x0 = x0 * rs[:, :, None] * _scale(NW, 0, PD0, D0)
            x1 = x1 * rs[:, :, None] * _scale(NW, D0, PD1, D1)
            s2, s3 = rv[:, :, None] * _scale(NW, D0 + D1, PD2, D2), rv[:, :, None] * _scale(NW, D0 + D1 + D2, PD3, D3)
            xa, xb, xc = xa * s2, xb * s2, xc * s2
            ya, yb, yc = ya * s3, yb * s3, yc * s3
            if F > 0:
                ang = tl.load(ANG + n[:, None, None] * F + (oc0 // 2)[None, None, :], mask=rm[:, None, None] & (oc0 < 2 * F)[None, None, :], other=0.0)
                x0 = _rope(x0, xp, tl.cos(ang), tl.sin(ang), oc0, F, 1.0)
        elif VPOS:                                                                                    # the positions: the last 1o value channel of every head
            last = (oc2 == D2 - 1)[None, None, :]
            pb = POS + (b.to(tl.int64) * N + n) * 3
            xa = tl.where(last, tl.load(pb, mask=rm, other=0.0)[:, None, None], xa)
            xb = tl.where(last, tl.load(pb + 1, mask=rm, other=0.0)[:, None, None], xb)
            xc = tl.where(last, tl.load(pb + 2, mask=rm, other=0.0)[:, None, None], xc)
        dst = Q if t == 0 else (K if t == 1 else V)
        _sth3(dst, hoff, 0, PD0, D0, rm, x0)
        _sth3(dst, hoff, D0, PD1, D1, rm, x1)
        _sth3(dst, hoff, D0 + D1, PD2, D2, rm, xa)
        _sth3(dst, hoff, D0 + D1 + D2, PD2, D2, rm, xb)
        _sth3(dst, hoff, D0 + D1 + 2 * D2, PD2, D2, rm, xc)
        _sth3(dst, hoff, D0 + D1 + 3 * D2, PD3, D3, rm, ya)
        _sth3(dst, hoff, D0 + D1 + 3 * D2 + D3, PD3, D3, rm, yb)
        _sth3(dst, hoff, D0 + D1 + 3 * D2 + 2 * D3, PD3, D3, rm, yc)


@triton.jit
def _pack_bwd(P0, P1, P2, P3, ANG, QW, KW, DQ, DK, DV, DP0, DP1, DP2, DP3, DQW, DKW, M, N, eps, H: tl.constexpr,
              D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
              PD0: tl.constexpr, PD1: tl.constexpr, PD2: tl.constexpr, PD3: tl.constexpr, F: tl.constexpr, VPOS: tl.constexpr, BLOCK: tl.constexpr):
    """dq, dk, dv [B, H, N, D] -> d(projections) DP_k (the layout of P_k) and the partial gradients of the norm scales DQW / DKW [programs, d0 + d1 + d2 + d3]"""
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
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
    hoff = _hoff(b, n, N, H, D)
    c0, k0 = _cols(H, PD0, D0)
    c1, k1 = _cols(H, PD1, D1)
    c2, k2 = _cols(H, PD2, D2)
    c3, k3 = _cols(H, PD3, D3)
    cv2, kv2 = _cols(H, PD2, DV2)
    oc0, oc1, oc2, oc3 = tl.arange(0, PD0), tl.arange(0, PD1), tl.arange(0, PD2), tl.arange(0, PD3)
    prog = pid.to(tl.int64) * GW
    rmk = rm[:, None, None]
    for t in tl.static_range(3):
        src = DQ if t == 0 else (DK if t == 1 else DV)
        g0_ = _ldh3(src, hoff, 0, PD0, D0, rm)
        g1_ = _ldh3(src, hoff, D0, PD1, D1, rm)
        ga, gb, gc = _ldh3(src, hoff, D0 + D1, PD2, D2, rm), _ldh3(src, hoff, D0 + D1 + D2, PD2, D2, rm), _ldh3(src, hoff, D0 + D1 + 2 * D2, PD2, D2, rm)
        ha, hb, hc = _ldh3(src, hoff, D0 + D1 + 3 * D2, PD3, D3, rm), _ldh3(src, hoff, D0 + D1 + 3 * D2 + D3, PD3, D3, rm), _ldh3(src, hoff, D0 + D1 + 3 * D2 + 2 * D3, PD3, D3, rm)
        if t < 2:
            NW = QW if t == 0 else KW
            DW = DQW if t == 0 else DKW
            x0 = _ld3(P0, r64, 0, 1, W0, t * H * D0, c0, k0, rm)
            x1 = _ld3(P1, r64, 0, 1, W1, t * H * D1, c1, k1, rm)
            xa, xb, xc = _ld3(P2, r64, 0, 3, W2, t * H * D2, c2, k2, rm), _ld3(P2, r64, 1, 3, W2, t * H * D2, c2, k2, rm), _ld3(P2, r64, 2, 3, W2, t * H * D2, c2, k2, rm)
            ya, yb, yc = _ld3(P3, r64, 0, 3, W3, t * H * D3, c3, k3, rm), _ld3(P3, r64, 1, 3, W3, t * H * D3, c3, k3, rm), _ld3(P3, r64, 2, 3, W3, t * H * D3, c3, k3, rm)
            rs = tl.math.rsqrt((tl.sum(x0 * x0, 2) + tl.sum(x1 * x1, 2)) / (D0 + D1) + eps)[:, :, None]
            rv = tl.math.rsqrt((tl.sum(xa * xa + xb * xb + xc * xc, 2) + tl.sum(ya * ya + yb * yb + yc * yc, 2)) / (3 * (D2 + D3)) + eps)[:, :, None]
            if F > 0:                                                   # the transpose of the RoPE: the gradient of the normalised 0e channels
                ang = tl.load(ANG + n[:, None, None] * F + (oc0 // 2)[None, None, :], mask=rmk & (oc0 < 2 * F)[None, None, :], other=0.0)
                gp = tl.load(src + hoff[:, :, None] + (oc0 ^ 1)[None, None, :], mask=rmk & ((oc0 ^ 1) < D0)[None, None, :], other=0.0).to(tl.float32)
                g0_ = _rope(g0_, gp, tl.cos(ang), tl.sin(ang), oc0, F, -1.0)
            # the scales: d w = sum over the rows and heads of g * x * r
            # (one reduction of the [BLOCK H, PD] reshape: nested sums over two axes of a 3D tensor collapsed the channel axis too, Triton 3.2)
            tl.store(DW + prog + oc0, tl.sum(tl.reshape(tl.where(rmk, g0_ * x0 * rs, 0.0), (BLOCK * H, PD0)), 0), mask=oc0 < D0)
            tl.store(DW + prog + D0 + oc1, tl.sum(tl.reshape(tl.where(rmk, g1_ * x1 * rs, 0.0), (BLOCK * H, PD1)), 0), mask=oc1 < D1)
            tl.store(DW + prog + D0 + D1 + oc2, tl.sum(tl.reshape(tl.where(rmk, (ga * xa + gb * xb + gc * xc) * rv, 0.0), (BLOCK * H, PD2)), 0), mask=oc2 < D2)
            tl.store(DW + prog + D0 + D1 + D2 + oc3, tl.sum(tl.reshape(tl.where(rmk, (ha * ya + hb * yb + hc * yc) * rv, 0.0), (BLOCK * H, PD3)), 0), mask=oc3 < D3)
            g0_, g1_ = g0_ * _scale(NW, 0, PD0, D0), g1_ * _scale(NW, D0, PD1, D1)
            w2, w3 = _scale(NW, D0 + D1, PD2, D2), _scale(NW, D0 + D1 + D2, PD3, D3)
            ga, gb, gc = ga * w2, gb * w2, gc * w2
            ha, hb, hc = ha * w3, hb * w3, hc * w3
            # x * r with r = rsqrt(sum x^2 / nn + eps): dx = r g - x r^3 sum(g x) / nn, over every group
            ss = (tl.sum(g0_ * x0, 2) + tl.sum(g1_ * x1, 2))[:, :, None] * rs * rs * rs / (D0 + D1)
            sv = (tl.sum(ga * xa + gb * xb + gc * xc, 2) + tl.sum(ha * ya + hb * yb + hc * yc, 2))[:, :, None] * rv * rv * rv / (3 * (D2 + D3))
            g0_, g1_ = g0_ * rs - x0 * ss, g1_ * rs - x1 * ss
            ga, gb, gc = ga * rv - xa * sv, gb * rv - xb * sv, gc * rv - xc * sv
            ha, hb, hc = ha * rv - ya * sv, hb * rv - yb * sv, hc * rv - yc * sv
            _st3(DP2, r64, 0, 3, W2, t * H * D2, c2, k2, rm, ga)
            _st3(DP2, r64, 1, 3, W2, t * H * D2, c2, k2, rm, gb)
            _st3(DP2, r64, 2, 3, W2, t * H * D2, c2, k2, rm, gc)
        else:                                                           # v: the position channel gets no gradient (the 1o columns of v: H (d2 - 1))
            _st3(DP2, r64, 0, 3, W2, 2 * H * D2, cv2, kv2, rm, ga)
            _st3(DP2, r64, 1, 3, W2, 2 * H * D2, cv2, kv2, rm, gb)
            _st3(DP2, r64, 2, 3, W2, 2 * H * D2, cv2, kv2, rm, gc)
        _st3(DP0, r64, 0, 1, W0, t * H * D0, c0, k0, rm, g0_)
        _st3(DP1, r64, 0, 1, W1, t * H * D1, c1, k1, rm, g1_)
        _st3(DP3, r64, 0, 3, W3, t * H * D3, c3, k3, rm, ha)
        _st3(DP3, r64, 1, 3, W3, t * H * D3, c3, k3, rm, hb)
        _st3(DP3, r64, 2, 3, W3, t * H * D3, c3, k3, rm, hc)


# ------------------------------------------------------------------------------------------------------------------------------------------- out unpack
@triton.jit
def _unpack_fwd(O, G, POS, Y0, Y1, Y2, Y3, M, N, length, H: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
                PD0: tl.constexpr, PD1: tl.constexpr, PD2: tl.constexpr, PD3: tl.constexpr, VPOS: tl.constexpr, BLOCK: tl.constexpr):
    """o [B, H, N, D], gates G [M, H (d0 + d1 + d2 + d3)] (the kinds in order, head h: h d_k ..) -> Y_k [M, (3,) H d_k]"""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rm = rows < M
    b, n = rows // N, rows % N
    r64 = rows.to(tl.int64)
    D: tl.constexpr = D0 + D1 + 3 * D2 + 3 * D3
    GW: tl.constexpr = H * (D0 + D1 + D2 + D3)
    hoff = _hoff(b, n, N, H, D)
    c0, k0 = _cols(H, PD0, D0)
    c1, k1 = _cols(H, PD1, D1)
    c2, k2 = _cols(H, PD2, D2)
    c3, k3 = _cols(H, PD3, D3)
    oc2 = tl.arange(0, PD2)
    ga0, ga1 = _gate(G, r64, GW, 0, H, PD0, D0, rm), _gate(G, r64, GW, H * D0, H, PD1, D1, rm)
    ga2, ga3 = _gate(G, r64, GW, H * (D0 + D1), H, PD2, D2, rm), _gate(G, r64, GW, H * (D0 + D1 + D2), H, PD3, D3, rm)
    _st3(Y0, r64, 0, 1, H * D0, 0, c0, k0, rm, _ldh3(O, hoff, 0, PD0, D0, rm) * ga0)
    _st3(Y1, r64, 0, 1, H * D1, 0, c1, k1, rm, _ldh3(O, hoff, D0, PD1, D1, rm) * ga1)
    xa, xb, xc = _ldh3(O, hoff, D0 + D1, PD2, D2, rm), _ldh3(O, hoff, D0 + D1 + D2, PD2, D2, rm), _ldh3(O, hoff, D0 + D1 + 2 * D2, PD2, D2, rm)
    if VPOS:                                                            # the direction message squash(sum_j alpha_ij x_j - x_i) in place of the positions
        pb = POS + (b.to(tl.int64) * N + n) * 3
        last = (oc2 == D2 - 1)[None, None, :]
        ua = tl.sum(tl.where(last, xa, 0.0), 2) - tl.load(pb, mask=rm, other=0.0)[:, None]
        ub = tl.sum(tl.where(last, xb, 0.0), 2) - tl.load(pb + 1, mask=rm, other=0.0)[:, None]
        uc = tl.sum(tl.where(last, xc, 0.0), 2) - tl.load(pb + 2, mask=rm, other=0.0)[:, None]
        f = length / tl.sqrt(length * length + ua * ua + ub * ub + uc * uc)
        xa, xb, xc = tl.where(last, (ua * f)[:, :, None], xa), tl.where(last, (ub * f)[:, :, None], xb), tl.where(last, (uc * f)[:, :, None], xc)
    _st3(Y2, r64, 0, 3, H * D2, 0, c2, k2, rm, xa * ga2)
    _st3(Y2, r64, 1, 3, H * D2, 0, c2, k2, rm, xb * ga2)
    _st3(Y2, r64, 2, 3, H * D2, 0, c2, k2, rm, xc * ga2)
    ya, yb, yc = _ldh3(O, hoff, D0 + D1 + 3 * D2, PD3, D3, rm), _ldh3(O, hoff, D0 + D1 + 3 * D2 + D3, PD3, D3, rm), _ldh3(O, hoff, D0 + D1 + 3 * D2 + 2 * D3, PD3, D3, rm)
    _st3(Y3, r64, 0, 3, H * D3, 0, c3, k3, rm, ya * ga3)
    _st3(Y3, r64, 1, 3, H * D3, 0, c3, k3, rm, yb * ga3)
    _st3(Y3, r64, 2, 3, H * D3, 0, c3, k3, rm, yc * ga3)


@triton.jit
def _unpack_bwd(O, G, POS, DY0, DY1, DY2, DY3, DO, DG, M, N, length, H: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr,
                D3: tl.constexpr, PD0: tl.constexpr, PD1: tl.constexpr, PD2: tl.constexpr, PD3: tl.constexpr, VPOS: tl.constexpr, BLOCK: tl.constexpr):
    """dY_k -> do [B, H, N, D] (the layout of o), dgates [M, GW]"""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rm = rows < M
    b, n = rows // N, rows % N
    r64 = rows.to(tl.int64)
    D: tl.constexpr = D0 + D1 + 3 * D2 + 3 * D3
    GW: tl.constexpr = H * (D0 + D1 + D2 + D3)
    hoff = _hoff(b, n, N, H, D)
    c0, k0 = _cols(H, PD0, D0)
    c1, k1 = _cols(H, PD1, D1)
    c2, k2 = _cols(H, PD2, D2)
    c3, k3 = _cols(H, PD3, D3)
    oc2 = tl.arange(0, PD2)
    ga0, ga1 = _gate(G, r64, GW, 0, H, PD0, D0, rm), _gate(G, r64, GW, H * D0, H, PD1, D1, rm)
    ga2, ga3 = _gate(G, r64, GW, H * (D0 + D1), H, PD2, D2, rm), _gate(G, r64, GW, H * (D0 + D1 + D2), H, PD3, D3, rm)
    # scalars
    dy0, x0 = _ld3(DY0, r64, 0, 1, H * D0, 0, c0, k0, rm), _ldh3(O, hoff, 0, PD0, D0, rm)
    _sth3(DO, hoff, 0, PD0, D0, rm, dy0 * ga0)
    _st3(DG, r64, 0, 1, GW, 0, c0, k0, rm, dy0 * x0)
    dy1, x1 = _ld3(DY1, r64, 0, 1, H * D1, 0, c1, k1, rm), _ldh3(O, hoff, D0, PD1, D1, rm)
    _sth3(DO, hoff, D0, PD1, D1, rm, dy1 * ga1)
    _st3(DG, r64, 0, 1, GW, H * D0, c1, k1, rm, dy1 * x1)
    # 1o
    da, db, dc = _ld3(DY2, r64, 0, 3, H * D2, 0, c2, k2, rm), _ld3(DY2, r64, 1, 3, H * D2, 0, c2, k2, rm), _ld3(DY2, r64, 2, 3, H * D2, 0, c2, k2, rm)
    xa, xb, xc = _ldh3(O, hoff, D0 + D1, PD2, D2, rm), _ldh3(O, hoff, D0 + D1 + D2, PD2, D2, rm), _ldh3(O, hoff, D0 + D1 + 2 * D2, PD2, D2, rm)
    ea, eb, ec = da * ga2, db * ga2, dc * ga2                          # the gradient of the (direction-replaced) values
    if VPOS:
        pb = POS + (b.to(tl.int64) * N + n) * 3
        last = (oc2 == D2 - 1)[None, None, :]
        ua = tl.sum(tl.where(last, xa, 0.0), 2) - tl.load(pb, mask=rm, other=0.0)[:, None]
        ub = tl.sum(tl.where(last, xb, 0.0), 2) - tl.load(pb + 1, mask=rm, other=0.0)[:, None]
        uc = tl.sum(tl.where(last, xc, 0.0), 2) - tl.load(pb + 2, mask=rm, other=0.0)[:, None]
        s2 = length * length + ua * ua + ub * ub + uc * uc
        f = length / tl.sqrt(s2)
        va, vb, vc = tl.sum(tl.where(last, ea, 0.0), 2), tl.sum(tl.where(last, eb, 0.0), 2), tl.sum(tl.where(last, ec, 0.0), 2)
        dot = (ua * va + ub * vb + uc * vc) / s2
        # d squash(u) = f (v - u (u . v) / s2)
        ea = tl.where(last, (f * (va - ua * dot))[:, :, None], ea)
        eb = tl.where(last, (f * (vb - ub * dot))[:, :, None], eb)
        ec = tl.where(last, (f * (vc - uc * dot))[:, :, None], ec)
        xa, xb, xc = tl.where(last, (ua * f)[:, :, None], xa), tl.where(last, (ub * f)[:, :, None], xb), tl.where(last, (uc * f)[:, :, None], xc)
    _sth3(DO, hoff, D0 + D1, PD2, D2, rm, ea)
    _sth3(DO, hoff, D0 + D1 + D2, PD2, D2, rm, eb)
    _sth3(DO, hoff, D0 + D1 + 2 * D2, PD2, D2, rm, ec)
    _st3(DG, r64, 0, 1, GW, H * (D0 + D1), c2, k2, rm, da * xa + db * xb + dc * xc)
    # 1e
    da, db, dc = _ld3(DY3, r64, 0, 3, H * D3, 0, c3, k3, rm), _ld3(DY3, r64, 1, 3, H * D3, 0, c3, k3, rm), _ld3(DY3, r64, 2, 3, H * D3, 0, c3, k3, rm)
    ya, yb, yc = _ldh3(O, hoff, D0 + D1 + 3 * D2, PD3, D3, rm), _ldh3(O, hoff, D0 + D1 + 3 * D2 + D3, PD3, D3, rm), _ldh3(O, hoff, D0 + D1 + 3 * D2 + 2 * D3, PD3, D3, rm)
    _sth3(DO, hoff, D0 + D1 + 3 * D2, PD3, D3, rm, da * ga3)
    _sth3(DO, hoff, D0 + D1 + 3 * D2 + D3, PD3, D3, rm, db * ga3)
    _sth3(DO, hoff, D0 + D1 + 3 * D2 + 2 * D3, PD3, D3, rm, dc * ga3)
    _st3(DG, r64, 0, 1, GW, H * (D0 + D1 + D2), c3, k3, rm, da * ya + db * yb + dc * yc)


# ------------------------------------------------------------------------------------------------------------------------------------------- torch ops
def _padded(dims):
    """the power-of-two register widths of the kinds (the columns beyond the true width are masked)"""
    return {f"PD{i}": max(2, triton.next_power_of_2(d)) for i, d in enumerate(dims)}


def _launch(M: int, H: int, dims):
    """(grid, BLOCK): BLOCK rows per program, BLOCK x H x the widest padded kind <= ROWS"""
    widest = max(_padded(dims).values())
    bl = 1
    while 2 * bl * H * widest <= ROWS:
        bl *= 2
    return (triton.cdiv(M, bl),), bl


@torch.library.custom_op("pomelo::qkv_pack_fwd", mutates_args=())
def _pack_fwd_op(p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor, pos: torch.Tensor, angles: torch.Tensor, qw: torch.Tensor,
                 kw: torch.Tensor, B: int, N: int, H: int, dims: List[int], eps: float, vpos: bool) -> List[torch.Tensor]:
    d0, d1, d2, d3 = dims
    D = d0 + d1 + 3 * d2 + 3 * d3
    q, k, v = (torch.empty(B, H, N, D, device=p0.device, dtype=p0.dtype) for _ in range(3))
    M = B * N
    grid, bl = _launch(M, H, dims)
    _pack_fwd[grid](p0, p1, p2, p3, pos, angles, qw, kw, q, k, v, M, N, eps, H=H, D0=d0, D1=d1, D2=d2, D3=d3, **_padded(dims), F=angles.shape[-1],
                    VPOS=vpos, BLOCK=bl, num_warps=WARPS)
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
    dps = [torch.empty_like(p) for p in (p0, p1, p2, p3)]
    grid, bl = _launch(M, H, dims)
    dqw = torch.empty(grid[0], d0 + d1 + d2 + d3, device=p0.device, dtype=torch.float32)
    dkw = torch.empty_like(dqw)
    _pack_bwd[grid](p0, p1, p2, p3, angles, qw, kw, dq, dk, dv, *dps, dqw, dkw, M, N, eps, H=H, D0=d0, D1=d1, D2=d2, D3=d3, **_padded(dims), F=angles.shape[-1],
                    VPOS=vpos, BLOCK=bl, num_warps=WARPS)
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
    N, H, dims = ctx.conf[:3]
    shape = (p0.shape[0] // N, H, N, dims[0] + dims[1] + 3 * (dims[2] + dims[3]))
    dq, dk, dv = (g if g is not None else p0.new_zeros(shape) for g in grads)
    g = _pack_bwd_op(dq, dk, dv, p0, p1, p2, p3, angles, qw, kw, *ctx.conf)
    return g[0], g[1], g[2], g[3], None, None, g[4].to(qw.dtype), g[5].to(kw.dtype), None, None, None, None, None, None


_pack_fwd_op.register_autograd(_pack_backward, setup_context=_pack_setup)


@torch.library.custom_op("pomelo::out_unpack_fwd", mutates_args=())
def _unpack_fwd_op(o: torch.Tensor, gates: torch.Tensor, pos: torch.Tensor, N: int, H: int, dims: List[int], length: float, vpos: bool) -> List[torch.Tensor]:
    M = o.shape[0] * N
    ys = [torch.empty(M, *((3,) if i >= 2 else ()), H * d, device=o.device, dtype=o.dtype) for i, d in enumerate(dims)]
    grid, bl = _launch(M, H, dims)
    _unpack_fwd[grid](o.contiguous(), gates.contiguous(), pos, *ys, M, N, length, H=H, D0=dims[0], D1=dims[1], D2=dims[2], D3=dims[3], **_padded(dims),
                      VPOS=vpos, BLOCK=bl, num_warps=WARPS)
    return ys


@_unpack_fwd_op.register_fake
def _(o, gates, pos, N, H, dims, length, vpos):
    M = o.shape[0] * N
    return [o.new_empty(M, *((3,) if i >= 2 else ()), H * d) for i, d in enumerate(dims)]


@torch.library.custom_op("pomelo::out_unpack_bwd", mutates_args=())
def _unpack_bwd_op(dy0: torch.Tensor, dy1: torch.Tensor, dy2: torch.Tensor, dy3: torch.Tensor, o: torch.Tensor, gates: torch.Tensor, pos: torch.Tensor,
                   N: int, H: int, dims: List[int], length: float, vpos: bool) -> List[torch.Tensor]:
    M = o.shape[0] * N
    do = torch.empty_like(o)
    dg = torch.empty_like(gates)
    grid, bl = _launch(M, H, dims)
    _unpack_bwd[grid](o, gates, pos, dy0.contiguous(), dy1.contiguous(), dy2.contiguous(), dy3.contiguous(), do, dg, M, N, length,
                      H=H, D0=dims[0], D1=dims[1], D2=dims[2], D3=dims[3], **_padded(dims), VPOS=vpos, BLOCK=bl, num_warps=WARPS)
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
    N, H, dims = ctx.conf[:3]
    M = o.shape[0] * N
    dys = [g if g is not None else o.new_zeros(M, *((3,) if i >= 2 else ()), H * d) for i, (g, d) in enumerate(zip(grads, dims))]
    do, dg = _unpack_bwd_op(*dys, o, gates, pos, *ctx.conf)
    return do, dg, None, None, None, None, None, None


_unpack_fwd_op.register_autograd(_unpack_backward, setup_context=_unpack_setup)


def qkv_pack(qkv: dict, pos: torch.Tensor, angles: torch.Tensor, q_norm, k_norm, heads: int, hmult: dict, eps: float = 1e-5, value_position: bool = True):
    """qkv {kind: [B, N, (3,) W]} (TypedLinear outputs), pos [B, N, 3], angles [N, F] -> q, k, v [B, H, N, D] (the matmul dtype)"""
    B, N = pos.shape[:2]
    dims = [hmult[k] for k in KINDS]
    if dims[0] % 2:
        raise ValueError(f"qkv_pack needs an even number of 0e channels per head (the RoPE pairs), got {dims}")
    if heads & (heads - 1):
        raise ValueError(f"qkv_pack needs a power-of-two number of heads, got {heads}")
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
