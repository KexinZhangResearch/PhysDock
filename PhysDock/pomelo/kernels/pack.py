"""Triton kernels around Pomelo's attention (PhysDock.pomelo.primitives.attentions, the head_mult layout), forward and backward:

  qkv_pack     the outputs of the qkv projection {kind: [M, (3,) W_k]} (q | k | v of the kind, component-major for the vectors) -> q, k, v [B, H, N, D] in one pass: the
               split into q / k / v and into heads, the head norms (the RMS of the scalars of a head and of its vector components, apart, times the learned scales),
               the RoPE of the 0e channels, the positions as the last 1o value channel, the flattening of every head and the transpose
  out_unpack   the output of the attention o [B, H, N, D] and the gates [M, G] -> the gated inputs of the out projection {kind: [M, (3,) H d_k]} in one pass: the split
               into kinds, the direction message (squash(sum_j alpha_ij x_j - x_i)) in place of the positions, the merge of the heads, times the gates

What torch (compiled) runs as ~100 small kernels per attention (chunks, views, the norm reductions, the RoPE stack, the concatenations and their backward), here is
one kernel per direction. The math is that of the torch path (the backward the exact gradient of the same expressions), in float32 between the loads and the
stores; the outputs are in the dtype of the inputs (float16 under autocast, as the projections).

Every program takes a block of rows and all heads. qkv_pack: every head of a row is one [PD] vector (its width padded to a power of two, masked; _colmap: the
kind, component and channel of every column), gathered from the projections and written as one contiguous row of q / k / v (the RoPE partner of a column re-read
from the cache, not permuted in registers: 2x faster). out_unpack: [BLOCK, H, PD_k] tensors per kind, every kind read and written as one range per row and head.
The number of heads must be a power of two.

A head of q / k / v (D = d0 + d1 + 3 d2 + 3 d3): [0e (d0) | 0o (d1) | 1o x (d2) y (d2) z (d2) | 1e x y z (d3 each)]; the projection of a kind [M, (3,) 2 H d_k + Cv_k]:
q the first H d_k channels (head h: h d_k ..), k the next, v the last Cv_k (1o with the positions in the value: H (d2 - 1)).
"""
from typing import List

import torch
import triton
import triton.language as tl

KINDS = ("0e", "0o", "1o", "1e")
ROWS, WARPS = 512, 2                # qkv pack: BLOCK x H x (padded head width) per program (the block of rows a power of two, at least 1); swept on an H20
UNPACK_ROWS, UNPACK_WARPS = 1024, 4  # out unpack: BLOCK x H x (widest padded kind)


# ------------------------------------------------------------------------------------------------------------------------------------------- helpers
@triton.jit
def _colmap(D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr, PD: tl.constexpr):
    """the columns c of a head [0e (D0) | 0o (D1) | 1o x y z (D2 each) | 1e x y z (D3 each)] padded to PD: which kind (is0 .. is3, all False beyond the width),
    the component and the channel of the kind"""
    c = tl.arange(0, PD)
    O1: tl.constexpr = D0
    O2: tl.constexpr = D0 + D1
    O3: tl.constexpr = D0 + D1 + 3 * D2
    D: tl.constexpr = D0 + D1 + 3 * D2 + 3 * D3
    is0, is1 = c < O1, (c >= O1) & (c < O2)
    is2, is3 = (c >= O2) & (c < O3), (c >= O3) & (c < D)
    r2, r3 = tl.where(is2, c - O2, 0), tl.where(is3, c - O3, 0)
    comp = tl.where(is2, r2 // D2, tl.where(is3, r3 // D3, 0))
    ch = tl.where(is0, c, tl.where(is1, c - O1, tl.where(is2, r2 % D2, tl.where(is3, r3 % D3, 0))))
    return c, is0, is1, is2, is3, comp, ch


@triton.jit
def _koff(is1, is2, is3, D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr):
    """the offset of the kind of every column in a concatenation of the kinds [d0 | d1 | d2 | d3]"""
    return tl.where(is1, D0, 0) + tl.where(is2, D0 + D1, 0) + tl.where(is3, D0 + D1 + D2, 0)


@triton.jit
def _kind_offsets(r64, comp, ch, H: tl.constexpr, R: tl.constexpr, W: tl.constexpr, base, DK: tl.constexpr):
    """[BLOCK, H, PD] offsets of the columns in P [M, R, W] (columns base + h DK + ch of component comp)"""
    oh = tl.arange(0, H)
    return ((r64[:, None] * R + comp[None, :]) * W + base)[:, None, :] + (oh * DK)[None, :, None] + ch[None, None, :]


@triton.jit
def _gather(P0, P1, P2, P3, r64, rm, comp, ch, is0, is1, is2, is3, H: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
            t: tl.constexpr, VPOS: tl.constexpr, S0: tl.constexpr):
    """[BLOCK, H, PD] float32: the columns of q (t 0), k (1) or v (2) of every head from the projections P_k [M, (3,) 3 H d_k (- H)] (0 at the positions of v);
    P0 rows S0 wide (the q | k | v of the 0e first, then the gates of the attention: one projection)"""
    W0: tl.constexpr = S0
    W1: tl.constexpr = 3 * H * D1
    W2: tl.constexpr = 3 * H * D2 - (H if VPOS else 0)
    W3: tl.constexpr = 3 * H * D3
    m = rm[:, None, None]
    x = tl.load(P0 + _kind_offsets(r64, comp, ch, H, 1, W0, t * H * D0, D0), mask=m & is0[None, None, :], other=0.0).to(tl.float32)
    x += tl.load(P1 + _kind_offsets(r64, comp, ch, H, 1, W1, t * H * D1, D1), mask=m & is1[None, None, :], other=0.0).to(tl.float32)
    if t == 2 and VPOS:
        x += tl.load(P2 + _kind_offsets(r64, comp, ch, H, 3, W2, 2 * H * D2, D2 - 1), mask=m & (is2 & (ch < D2 - 1))[None, None, :], other=0.0).to(tl.float32)
    else:
        x += tl.load(P2 + _kind_offsets(r64, comp, ch, H, 3, W2, t * H * D2, D2), mask=m & is2[None, None, :], other=0.0).to(tl.float32)
    x += tl.load(P3 + _kind_offsets(r64, comp, ch, H, 3, W3, t * H * D3, D3), mask=m & is3[None, None, :], other=0.0).to(tl.float32)
    return x


@triton.jit
def _scatter(P0, P1, P2, P3, r64, rm, comp, ch, is0, is1, is2, is3, x, H: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
             t: tl.constexpr, VPOS: tl.constexpr, S0: tl.constexpr):
    """the transpose of _gather: x [BLOCK, H, PD] into the columns of q / k / v of the projections (not the positions of v)"""
    W0: tl.constexpr = S0
    W1: tl.constexpr = 3 * H * D1
    W2: tl.constexpr = 3 * H * D2 - (H if VPOS else 0)
    W3: tl.constexpr = 3 * H * D3
    m = rm[:, None, None]
    tl.store(P0 + _kind_offsets(r64, comp, ch, H, 1, W0, t * H * D0, D0), x.to(P0.dtype.element_ty), mask=m & is0[None, None, :])
    tl.store(P1 + _kind_offsets(r64, comp, ch, H, 1, W1, t * H * D1, D1), x.to(P1.dtype.element_ty), mask=m & is1[None, None, :])
    if t == 2 and VPOS:
        tl.store(P2 + _kind_offsets(r64, comp, ch, H, 3, W2, 2 * H * D2, D2 - 1), x.to(P2.dtype.element_ty), mask=m & (is2 & (ch < D2 - 1))[None, None, :])
    else:
        tl.store(P2 + _kind_offsets(r64, comp, ch, H, 3, W2, t * H * D2, D2), x.to(P2.dtype.element_ty), mask=m & is2[None, None, :])
    tl.store(P3 + _kind_offsets(r64, comp, ch, H, 3, W3, t * H * D3, D3), x.to(P3.dtype.element_ty), mask=m & is3[None, None, :])


@triton.jit
def _hrows(b, n, N, H: tl.constexpr, D: tl.constexpr, PD: tl.constexpr):
    """[BLOCK, H, PD] offsets of the rows of q / k / v / o [B, H, N, D] (the heads of the rows, the columns)"""
    oh, oc = tl.arange(0, H), tl.arange(0, PD)
    return (((b.to(tl.int64)[:, None] * H + oh[None, :]) * N + n[:, None]) * D)[:, :, None] + oc[None, None, :]


@triton.jit
def _angles(ANG, n, rm, c, F: tl.constexpr):
    """cos, sin of the RoPE angle of every column [BLOCK, PD] (column c: frequency c // 2; cos 1, sin 0 beyond 2 F) and the sign of the partner (-1 at the even
    columns of a pair, +1 at the odd ones, 0 beyond 2 F)"""
    rot = c < 2 * F
    a = tl.load(ANG + n[:, None] * F + (c // 2)[None, :], mask=rm[:, None] & rot[None, :], other=0.0)
    return tl.cos(a), tl.sin(a), tl.where(rot, tl.where((c % 2) == 0, -1.0, 1.0), 0.0)


@triton.jit
def _norms(x, isS, isV, eps, D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr):
    """[BLOCK, H, PD] -> the per-column factor of the head norm (the RMS of the scalars of a head, of its vector components, apart), and the two rsqrt [BLOCK, H]"""
    xx = x * x
    rs = tl.math.rsqrt(tl.sum(tl.where(isS[None, None, :], xx, 0.0), 2) / (D0 + D1) + eps)
    rv = tl.math.rsqrt(tl.sum(tl.where(isV[None, None, :], xx, 0.0), 2) / (3 * (D2 + D3)) + eps)
    return tl.where(isS[None, None, :], rs[:, :, None], rv[:, :, None]), rs, rv


# ------------------------------------------------------------------------------------------------------------------------------------------- qkv pack
@triton.jit
def _pack_fwd(P0, P1, P2, P3, POS, ANG, QW, KW, Q, K, V, M, N, eps, GS, H: tl.constexpr,
              D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr, PD: tl.constexpr, F: tl.constexpr, VPOS: tl.constexpr, BLOCK: tl.constexpr,
              S0: tl.constexpr):
    """QW / KW: the q / k norm scales of the kinds concatenated [d0 + d1 + d2 + d3]. Every head of a row is one [PD] vector: gathered from the projections,
    normalised, rotated (RoPE) and written as one contiguous row of q / k / v"""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rm = rows < M
    b, n = rows // N, rows % N
    r64 = rows.to(tl.int64)
    D: tl.constexpr = D0 + D1 + 3 * D2 + 3 * D3
    c, is0, is1, is2, is3, comp, ch = _colmap(D0, D1, D2, D3, PD)
    isS, isV = is0 | is1, is2 | is3
    hrow = _hrows(b, n, N, H, D, PD)
    sm = rm[:, None, None] & (c < D)[None, None, :]
    widx = _koff(is1, is2, is3, D0, D1, D2) + ch
    W0: tl.constexpr = S0
    if F > 0:
        ac, asn, sgn = _angles(ANG, b * GS * N + n, rm, c, F)                         # (GS 1: the angles of the structure of every sample)
        rot = (c < 2 * F)[None, None, :]
    for t in tl.static_range(3):
        x = _gather(P0, P1, P2, P3, r64, rm, comp, ch, is0, is1, is2, is3, H, D0, D1, D2, D3, t, VPOS, S0)
        if t < 2:
            NW = QW if t == 0 else KW
            r, _, _ = _norms(x, isS, isV, eps, D0, D1, D2, D3)
            x = x * r * tl.load(NW + widx, mask=c < D, other=0.0)[None, None, :]
            if F > 0:                                                                     # the partner of the pair (c ^ 1), normalised: a second load of the 0e
                xp = tl.load(P0 + _kind_offsets(r64, comp, ch ^ 1, H, 1, W0, t * H * D0, D0), mask=rm[:, None, None] & rot, other=0.0).to(tl.float32)
                xp = xp * r * tl.load(NW + (ch ^ 1), mask=c < 2 * F, other=0.0)[None, None, :]
                x = x * tl.where(rot, ac[:, None, :], 1.0) + sgn[None, None, :] * xp * asn[:, None, :]
        elif VPOS:                                                                        # the positions: the last 1o value channel of every head
            pv = tl.load(POS + r64[:, None] * 3 + comp[None, :], mask=rm[:, None] & (is2 & (ch == D2 - 1))[None, :], other=0.0)
            x += pv[:, None, :]
        dst = Q if t == 0 else (K if t == 1 else V)
        tl.store(dst + hrow, x.to(dst.dtype.element_ty), mask=sm)


@triton.jit
def _pack_bwd(P0, P1, P2, P3, ANG, QW, KW, DQ, DK, DV, DP0, DP1, DP2, DP3, DQW, DKW, M, N, eps, GS, H: tl.constexpr,
              D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr, PD: tl.constexpr, F: tl.constexpr, VPOS: tl.constexpr, BLOCK: tl.constexpr,
              S0: tl.constexpr):
    """dq, dk, dv [B, H, N, D] -> d(projections) DP_k (the layout of P_k) and the partial gradients of the norm scales per column DQW / DKW [programs, PD]"""
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    rm = rows < M
    b, n = rows // N, rows % N
    r64 = rows.to(tl.int64)
    D: tl.constexpr = D0 + D1 + 3 * D2 + 3 * D3
    c, is0, is1, is2, is3, comp, ch = _colmap(D0, D1, D2, D3, PD)
    isS, isV = is0 | is1, is2 | is3
    hrow = _hrows(b, n, N, H, D, PD)
    sm = rm[:, None, None] & (c < D)[None, None, :]
    widx = _koff(is1, is2, is3, D0, D1, D2) + ch
    if F > 0:
        ac, asn, sgn = _angles(ANG, b * GS * N + n, rm, c, F)
        rot = (c < 2 * F)[None, None, :]
        hpart = _hrows(b, n, N, H, D, PD) ^ 1                                            # the partner columns c ^ 1 of the rows
    for t in tl.static_range(3):
        src = DQ if t == 0 else (DK if t == 1 else DV)
        g = tl.load(src + hrow, mask=sm, other=0.0).to(tl.float32)
        if t < 2:
            NW = QW if t == 0 else KW
            DW = DQW if t == 0 else DKW
            x = _gather(P0, P1, P2, P3, r64, rm, comp, ch, is0, is1, is2, is3, H, D0, D1, D2, D3, t, VPOS, S0)
            r, rs, rv = _norms(x, isS, isV, eps, D0, D1, D2, D3)
            if F > 0:                                                                     # the transpose of the RoPE: the gradient of the normalised channels
                gp = tl.load(src + hpart, mask=rm[:, None, None] & rot, other=0.0).to(tl.float32)
                g = g * tl.where(rot, ac[:, None, :], 1.0) - sgn[None, None, :] * gp * asn[:, None, :]
            xr = x * r
            tl.store(DW + pid.to(tl.int64) * PD + c, tl.sum(tl.reshape(g * xr, (BLOCK * H, PD)), 0))     # the scales: sum over the rows and heads of g x r
            g = g * tl.load(NW + widx, mask=c < D, other=0.0)[None, None, :]
            # x r with r = rsqrt(sum x^2 / nn + eps): dx = r g - x r^3 sum(g x) / nn, over every group
            gx = g * x
            ss = tl.sum(tl.where(isS[None, None, :], gx, 0.0), 2) * rs * rs * rs / (D0 + D1)
            sv = tl.sum(tl.where(isV[None, None, :], gx, 0.0), 2) * rv * rv * rv / (3 * (D2 + D3))
            g = g * r - x * tl.where(isS[None, None, :], ss[:, :, None], sv[:, :, None])
        _scatter(DP0, DP1, DP2, DP3, r64, rm, comp, ch, is0, is1, is2, is3, g, H, D0, D1, D2, D3, t, VPOS, S0)


# ------------------------------------------------------------------------------------------------------------------------------------------- out unpack
# (per kind: [BLOCK, H, PD_k] tensors, every kind read and written as one range per row and head; at the memory bound already, unlike the pack, whose norms, RoPE
# and scale gradients work on whole heads)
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
    return tl.sigmoid(tl.load(G + (r64 * GW + base)[:, None, None] + cols[None], mask=rm[:, None, None] & cm[None], other=0.0).to(tl.float32))


@triton.jit
def _unpack_fwd(O, G, POS, Y0, Y1, Y2, Y3, M, N, length, H: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
                PD0: tl.constexpr, PD1: tl.constexpr, PD2: tl.constexpr, PD3: tl.constexpr, VPOS: tl.constexpr, BLOCK: tl.constexpr, GR: tl.constexpr):
    """o [B, H, N, D], gate logits G [M, H (d0 + d1 + d2 + d3)] (the kinds in order, head h: h d_k ..; the sigmoid taken here) -> Y_k [M, (3,) H d_k]"""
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
    ga0, ga1 = _gate(G, r64, GR, 0, H, PD0, D0, rm), _gate(G, r64, GR, H * D0, H, PD1, D1, rm)               # (G: rows GR wide)
    ga2, ga3 = _gate(G, r64, GR, H * (D0 + D1), H, PD2, D2, rm), _gate(G, r64, GR, H * (D0 + D1 + D2), H, PD3, D3, rm)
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
                D3: tl.constexpr, PD0: tl.constexpr, PD1: tl.constexpr, PD2: tl.constexpr, PD3: tl.constexpr, VPOS: tl.constexpr, BLOCK: tl.constexpr,
                GR: tl.constexpr):
    """dY_k -> do [B, H, N, D] (the layout of o), d(gate logits) [M, GW]"""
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
    ga0, ga1 = _gate(G, r64, GR, 0, H, PD0, D0, rm), _gate(G, r64, GR, H * D0, H, PD1, D1, rm)               # (G: rows GR wide)
    ga2, ga3 = _gate(G, r64, GR, H * (D0 + D1), H, PD2, D2, rm), _gate(G, r64, GR, H * (D0 + D1 + D2), H, PD3, D3, rm)
    # scalars
    dy0, x0 = _ld3(DY0, r64, 0, 1, H * D0, 0, c0, k0, rm), _ldh3(O, hoff, 0, PD0, D0, rm)
    _sth3(DO, hoff, 0, PD0, D0, rm, dy0 * ga0)
    _st3(DG, r64, 0, 1, GW, 0, c0, k0, rm, dy0 * x0 * ga0 * (1.0 - ga0))
    dy1, x1 = _ld3(DY1, r64, 0, 1, H * D1, 0, c1, k1, rm), _ldh3(O, hoff, D0, PD1, D1, rm)
    _sth3(DO, hoff, D0, PD1, D1, rm, dy1 * ga1)
    _st3(DG, r64, 0, 1, GW, H * D0, c1, k1, rm, dy1 * x1 * ga1 * (1.0 - ga1))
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
    _st3(DG, r64, 0, 1, GW, H * (D0 + D1), c2, k2, rm, (da * xa + db * xb + dc * xc) * ga2 * (1.0 - ga2))
    # 1e
    da, db, dc = _ld3(DY3, r64, 0, 3, H * D3, 0, c3, k3, rm), _ld3(DY3, r64, 1, 3, H * D3, 0, c3, k3, rm), _ld3(DY3, r64, 2, 3, H * D3, 0, c3, k3, rm)
    ya, yb, yc = _ldh3(O, hoff, D0 + D1 + 3 * D2, PD3, D3, rm), _ldh3(O, hoff, D0 + D1 + 3 * D2 + D3, PD3, D3, rm), _ldh3(O, hoff, D0 + D1 + 3 * D2 + 2 * D3, PD3, D3, rm)
    _sth3(DO, hoff, D0 + D1 + 3 * D2, PD3, D3, rm, da * ga3)
    _sth3(DO, hoff, D0 + D1 + 3 * D2 + D3, PD3, D3, rm, db * ga3)
    _sth3(DO, hoff, D0 + D1 + 3 * D2 + 2 * D3, PD3, D3, rm, dc * ga3)
    _st3(DG, r64, 0, 1, GW, H * (D0 + D1 + D2), c3, k3, rm, (da * ya + db * yb + dc * yc) * ga3 * (1.0 - ga3))


# ------------------------------------------------------------------------------------------------------------------------------------------- torch ops
def _padded(dims):
    """the power-of-two register width of a head (the columns beyond its true width are masked)"""
    d0, d1, d2, d3 = dims
    return {"PD": max(2, triton.next_power_of_2(d0 + d1 + 3 * d2 + 3 * d3))}


def _launch(M: int, H: int, dims):
    """(grid, BLOCK): BLOCK rows per program, BLOCK x H x the padded head <= ROWS"""
    pd = _padded(dims)["PD"]
    bl = 1
    while 2 * bl * H * pd <= ROWS:
        bl *= 2
    return (triton.cdiv(M, bl),), bl


def _padded_kinds(dims):
    """the power-of-two register widths of the kinds (the unpack kernels)"""
    return {f"PD{i}": max(2, triton.next_power_of_2(d)) for i, d in enumerate(dims)}


def _launch_kinds(M: int, H: int, dims):
    """(grid, BLOCK) of the unpack kernels: BLOCK x H x the widest padded kind <= UNPACK_ROWS"""
    widest = max(_padded_kinds(dims).values())
    bl = 1
    while 2 * bl * H * widest <= UNPACK_ROWS:
        bl *= 2
    return (triton.cdiv(M, bl),), bl


def _scale_columns(dims, device):
    """the index of the norm scale (the kinds concatenated, d0 + d1 + d2 + d3) of every column of a head: device arithmetic (no host-to-device copy, nothing
    cached: safe inside a CUDA graph)"""
    d0, d1, d2, d3 = dims
    c = torch.arange(d0 + d1 + 3 * d2 + 3 * d3, device=device)
    o2, o3 = d0 + d1, d0 + d1 + 3 * d2
    return torch.where(c < o2, c, torch.where(c < o3, o2 + (c - o2) % d2, o2 + d2 + (c - o3) % d3))


@torch.library.custom_op("pomelo::qkv_pack_fwd", mutates_args=())
def _pack_fwd_op(p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor, pos: torch.Tensor, angles: torch.Tensor, qw: torch.Tensor,
                 kw: torch.Tensor, B: int, N: int, H: int, dims: List[int], eps: float, vpos: bool) -> List[torch.Tensor]:
    d0, d1, d2, d3 = dims
    D = d0 + d1 + 3 * d2 + 3 * d3
    q, k, v = (torch.empty(B, H, N, D, device=p0.device, dtype=p1.dtype) for _ in range(3))     # the matmul dtype (p0: float32 with the bias)
    M = B * N
    grid, bl = _launch(M, H, dims)
    _pack_fwd[grid](p0, p1, p2, p3, pos, angles, qw, kw, q, k, v, M, N, eps, int(angles.shape[0] > 1), H=H, D0=d0, D1=d1, D2=d2, D3=d3, **_padded(dims),
                    F=angles.shape[-1], VPOS=vpos, BLOCK=bl, S0=p0.stride(0), num_warps=WARPS)
    return [q, k, v]


@_pack_fwd_op.register_fake
def _(p0, p1, p2, p3, pos, angles, qw, kw, B, N, H, dims, eps, vpos):
    D = dims[0] + dims[1] + 3 * dims[2] + 3 * dims[3]
    return [p1.new_empty(B, H, N, D) for _ in range(3)]


@torch.library.custom_op("pomelo::qkv_pack_bwd", mutates_args=())
def _pack_bwd_op(dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor,
                 angles: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, N: int, H: int, dims: List[int], eps: float, vpos: bool) -> List[torch.Tensor]:
    d0, d1, d2, d3 = dims
    M = p0.shape[0]
    dq, dk, dv = (x.contiguous() for x in (dq, dk, dv))
    dps = [torch.empty_like(p) for p in (p0, p1, p2, p3)]
    if p0.shape[1] > 3 * H * d0:                                                                 # the gate columns of a fused projection: no gradient from here
        dps[0][:, 3 * H * d0:] = 0
    grid, bl = _launch(M, H, dims)
    pd = _padded(dims)["PD"]
    dqw = torch.empty(grid[0], pd, device=p0.device, dtype=torch.float32)                      # per program and column
    dkw = torch.empty_like(dqw)
    _pack_bwd[grid](p0, p1, p2, p3, angles, qw, kw, dq, dk, dv, *dps, dqw, dkw, M, N, eps, int(angles.shape[0] > 1), H=H, D0=d0, D1=d1, D2=d2, D3=d3,
                    **_padded(dims), F=angles.shape[-1], VPOS=vpos, BLOCK=bl, S0=p0.stride(0), num_warps=WARPS)
    idx = _scale_columns(dims, p0.device)
    w = d0 + d1 + d2 + d3
    return dps + [torch.zeros(w, device=p0.device).index_add(0, idx, dqw.sum(0)[:idx.shape[0]]),
                  torch.zeros(w, device=p0.device).index_add(0, idx, dkw.sum(0)[:idx.shape[0]])]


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
    grid, bl = _launch_kinds(M, H, dims)
    _unpack_fwd[grid](o.contiguous(), gates, pos, *ys, M, N, length, H=H, D0=dims[0], D1=dims[1], D2=dims[2], D3=dims[3], **_padded_kinds(dims),
                      VPOS=vpos, BLOCK=bl, GR=gates.stride(0), num_warps=UNPACK_WARPS)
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
    dg = torch.empty(gates.shape, device=gates.device, dtype=gates.dtype)              # contiguous (the gates may be a view of a wider projection)
    grid, bl = _launch_kinds(M, H, dims)
    _unpack_bwd[grid](o, gates, pos, dy0.contiguous(), dy1.contiguous(), dy2.contiguous(), dy3.contiguous(), do, dg, M, N, length,
                      H=H, D0=dims[0], D1=dims[1], D2=dims[2], D3=dims[3], **_padded_kinds(dims), VPOS=vpos, BLOCK=bl, GR=gates.stride(0), num_warps=UNPACK_WARPS)
    return [do, dg]


@_unpack_bwd_op.register_fake
def _(dy0, dy1, dy2, dy3, o, gates, pos, N, H, dims, length, vpos):
    return [torch.empty_like(o), gates.new_empty(gates.shape)]


def _unpack_setup(ctx, inputs, output):
    o, gates, pos, N, H, dims, length, vpos = inputs
    ctx.save_for_backward(o.contiguous(), gates, pos)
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
    """qkv {kind: [B, N, (3,) W]} (TypedLinear outputs; the 0e may be wider: q | k | v first, then the gates of the attention, one projection), pos [B, N, 3],
    angles [G, N, F] (G = 1: the structure of every sample, or B: one per sample) or [N, F] -> q, k, v [B, H, N, D] (the matmul dtype)"""
    B, N = pos.shape[:2]
    dims = [hmult[k] for k in KINDS]
    if dims[0] % 2:
        raise ValueError(f"qkv_pack needs an even number of 0e channels per head (the RoPE pairs), got {dims}")
    if heads & (heads - 1):
        raise ValueError(f"qkv_pack needs a power-of-two number of heads, got {heads}")
    dev = qkv["0e"].device.type
    dt = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else qkv["0e"].dtype     # the matmul dtype (the 0e bias promotes to float32)
    ps = [qkv[k].reshape(B * N, *((3,) if k in ("1o", "1e") else ()), -1) for k in KINDS]
    ps = [p.to(dt).contiguous() if i or not p.is_contiguous() or p.dtype not in (dt, torch.float32) else p for i, p in enumerate(ps)]   # the 0e read as it is
    qw = torch.cat([q_norm[k].float() for k in KINDS])
    kw = torch.cat([k_norm[k].float() for k in KINDS])
    angles = angles.reshape(-1, N, angles.shape[-1])
    if angles.shape[0] not in (1, B):
        raise ValueError(f"angles of {angles.shape[0]} structures for {B} samples")
    q, k, v = _pack_fwd_op(*ps, pos.detach().float().contiguous(), angles.detach().float().contiguous(), qw, kw, B, N, heads, dims, eps, value_position)
    return q, k, v


def out_unpack(o: torch.Tensor, gates: torch.Tensor, pos: torch.Tensor, heads: int, hmult: dict, length: float, value_position: bool = True) -> dict:
    """o [B, H, N, D], gate logits [B, N, G] (before the sigmoid, the kinds in order; may be a column range of a wider projection), pos [B, N, 3] ->
    {kind: [B, N, (3,) H d_k]}"""
    B, N = pos.shape[:2]
    dims = [hmult[k] for k in KINDS]
    g = gates.reshape(B * N, gates.shape[-1])
    if g.stride(-1) != 1:
        g = g.contiguous()
    ys = _unpack_fwd_op(o, g, pos.detach().float().contiguous(), N, heads, dims, float(length), value_position)
    return {k: y.reshape(B, N, *y.shape[1:]) for k, y in zip(KINDS, ys)}
