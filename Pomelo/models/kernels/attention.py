"""The attention of Pomelo's DiT blocks as Triton kernels (forward and backward), for a batch of noisy samples of one structure each, or of one structure:

    s[b, h, i, j] = scale * q_i . k_j  -  w[b, h] |p_i - p_j|^2  +  wc[h] [chain_i == chain_j]  +  we[h] [entity_i == entity_j]      (keys j < n_valid)
    o[b, h, i]    = sum_j softmax_j(s) v_j

    q, k: [B, H, N, Dqk], v: [B, H, N, Dv] (any widths up to 256; Pomelo: the typed channels of a head flattened, v with the positions appended: the direction
    messages come out of the same sum), p: [B, N, 3] (the positions of the attention: noisy atoms / token centres), w: [B, H] >= 0, ids: [G, N, 2] (chain, entity),
    wc / we: [H, 2] (code_weight); the structures: G = 1 (every sample of one structure) or G = B (every sample of its own structure: its n_valid, ids)

What the torch path (Pomelo.models.primitives.attention) builds as extra columns of q and k (4 for the distance, 2 x code_dim for the chain / entity codes) is
computed here from the positions and the ids, in float32: the softmax sees -w |p_i - p_j|^2 where the torch path has 2 w p_i . p_j - w |p_j|^2 (the term of the
query is a constant the softmax drops: the same probabilities and gradients), and the exact [same chain] / [same entity] where the torch path has the dot product of
random orthonormal codes (exact up to code_dim chains; the kernel has no such limit). The head widths are not padded to a power of two: a width is split into two
blocks of power-of-two sizes (76 = 64 + 16, the atoms of Pomelo mini; the extra columns of the torch path took the q / k width to 112, computed at 128).

Gradients: q, k, v, w (per sample and head) and the code weights (per head); the positions and the ids get none (they are inputs of the network). Backward in one
pass over the scores: one program per key block (dk, dv and the gradients of the weights accumulated in registers, one atomic add per program for the weights; dq by
float32 atomic adds); FUSED_DQ = False: as FlashAttention-2, a second kernel per query block for dq.

Padding: n_valid (an int32 device tensor, no host synchronisation): the leading positions that are real (the crop is padded at the end); the keys from n_valid on are
masked, the query rows from n_valid on are not computed (output 0, no gradient: the model never reads them; the torch path lets them attend to themselves).

Precision (the matmuls; the scores, the softmax, the bias terms and the accumulators are float32 in every mode), following the dtype of q, k, v and torch's float32
matmul precision: float16 / bfloat16 inputs (autocast): half matmuls; float32 inputs: 3xTF32 (the accuracy
of float32) under torch.set_float32_matmul_precision("highest"), TF32 with the inputs rounded to nearest under "high". The launch configurations are fixed (no
autotuning), swept on an H20 at the shapes of Pomelo mini (scripts/diagnose/pomelo_kernel_speed.py).

Launch cost: one attention is two or three Triton launches plus a handful of small torch calls, and the python around them (the dispatcher of a torch.library custom op, the
Metadata of the function register_autograd generates, the redispatch, the keyword normalisation) costs ~0.9 ms whatever the shape: at the fragments and the
conformers of Pomelo mini that is twice the kernels. The kernels therefore run behind the custom ops (opaque for torch.compile, with fake implementations) only
when the call is compiled, and behind the plain _Attention node otherwise (see pomelo_attention); no gradient and no inference node at all when nothing requires grad.
"""
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
import torch.nn.functional as F

LOG2E = 1.4426950408889634
MODES = {"tf32x3": 0, "tf32": 1, "bf16": 2, "fp16": 3}


# ---------------------------------------------------------------------------------------------------------------------------------------- the layouts
# (the key tensors, what) -> the derived tensors: the layouts and the tile orders of the blocks of one scale (see _memo)
_MEMO = {}
_MEMO_MAX = 64


def _memo(tensors: Tuple[torch.Tensor, ...], what: str, make):
    """`make()` once per value of the key tensors: every block of one scale, and the forward and the backward of it, receive the same positions, ids and
    n_valid, so the [B, 3, N] / [G, 2, N] copies and the tile order (a dozen small kernels each) are made once instead of at every attention. Keyed on the
    tensors themselves and their version counters (an in-place update makes a new entry); an entry is dropped when its tensor dies, so the ids `id()` cannot
    be mistaken for another tensor's"""
    if torch.compiler.is_compiling():                     # (a traced graph must not keep the tensors of its example)
        return make()
    key = (tuple((id(t), t._version) for t in tensors), what)
    hit = _MEMO.get(key)
    if hit is not None and all(a is b for a, b in zip(hit[0], tensors)):
        return hit[1]
    out = make()
    if len(_MEMO) >= _MEMO_MAX:
        _MEMO.clear()
    _MEMO[key] = (tensors, out)
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------- helpers
def split_width(d: int) -> Tuple[int, int]:
    """a head width as two power-of-two blocks (a, b), a + b >= d, b = 0 or >= 16: 76 -> (64, 16), 79 -> (64, 16), 54 -> (32, 32), 32 -> (32, 0)"""
    if d <= 16:
        return 16, 0
    a = 1 << (d.bit_length() - 1)
    if a == d:
        return a, 0
    rest = d - a
    b = max(16, 1 << (rest - 1).bit_length())
    return (2 * a, 0) if b >= a else (a, b)


@triton.jit
def _rnd(x):
    """float32 rounded to the nearest TF32 value (the Triton TF32 path truncates)"""
    return ((x.to(tl.int32, bitcast=True) + 0x1000) & -8192).to(tl.float32, bitcast=True)


@triton.jit
def _dot(a, b, MODE: tl.constexpr):
    """a @ b with float32 accumulation: 3xTF32 / TF32 (inputs rounded to nearest) for float32 operands, the plain half product otherwise"""
    if MODE == 0:
        return tl.dot(a, b, input_precision="tf32x3")
    elif MODE == 1:
        return tl.dot(_rnd(a), _rnd(b), input_precision="tf32")
    else:
        return tl.dot(a, b)


@triton.jit
def _load_rows(base, offs, stride, row_mask, D: tl.constexpr, START: tl.constexpr, WIDTH: tl.constexpr):
    """the columns START .. START + WIDTH of rows offs: [len(offs), WIDTH], 0 beyond D or outside row_mask"""
    cols = START + tl.arange(0, WIDTH)
    return tl.load(base + offs[:, None] * stride + cols[None, :], mask=row_mask[:, None] & (cols < D)[None, :], other=0.0)


@triton.jit
def _load_cols(base, offs, stride, row_mask, D: tl.constexpr, START: tl.constexpr, WIDTH: tl.constexpr):
    """the transposed block: [WIDTH, len(offs)]"""
    cols = START + tl.arange(0, WIDTH)
    return tl.load(base + offs[None, :] * stride + cols[:, None], mask=row_mask[None, :] & (cols < D)[:, None], other=0.0)


@triton.jit
def _store_rows(base, offs, stride, row_mask, x, D: tl.constexpr, START: tl.constexpr, WIDTH: tl.constexpr):
    cols = START + tl.arange(0, WIDTH)
    tl.store(base + offs[:, None] * stride + cols[None, :],
             x, mask=row_mask[:, None] & (cols < D)[None, :])


@triton.jit
def _side(POS, IDS, spb, b64, offs, msk, N, w, DIST: tl.constexpr, CODES: tl.constexpr):
    """the per-row quantities of one side of a tile (0 / -1 outside msk): the positions x, y, z, n = -w |p|^2 (w in log2 units), the chain and entity ids, and
    whether the chain and the entity are the same over the real rows of the side (most tiles: the atoms and tokens of a chain are contiguous)"""
    zero = offs.to(tl.float32) * 0.0
    x, y, z, n = zero, zero, zero, zero
    if DIST:
        pb = POS + b64 * spb + offs
        x = tl.load(pb, mask=msk, other=0.0)
        y = tl.load(pb + N, mask=msk, other=0.0)
        z = tl.load(pb + 2 * N, mask=msk, other=0.0)
        n = -w * (x * x + y * y + z * z)
    c = offs * 0
    e = c
    uni = True
    if CODES:
        c = tl.load(IDS + offs, mask=msk, other=-1)
        e = tl.load(IDS + N + offs, mask=msk, other=-1)
        big = 2147483647
        uni = (tl.min(tl.where(msk, c, big), 0) >= tl.max(tl.where(msk, c, -big), 0)
               ) & (tl.min(tl.where(msk, e, big), 0) >= tl.max(tl.where(msk, e, -big), 0))
    return x, y, z, n, c, e, uni


@triton.jit
def _first(c, msk):
    """the id of the first real row (any value if there is none)"""
    return tl.max(tl.where(msk, c, -2147483647), 0)


@triton.jit
def _dist(ax, ay, az, bx, by, bz, n, KEY_ROWS: tl.constexpr):
    """t[r, c] = 2 w p_r . p_c - w |p_key|^2 (a: 2 w p of the rows, b: p of the columns, n: -w |p|^2 of the key side): the distance term -w |p_r - p_c|^2 of the
    logits up to -w |p_query|^2, a constant of the query that the softmax drops (the probabilities and every gradient are those of the full term)"""
    nn = n[:, None] if KEY_ROWS else n[None, :]
    return nn + ax[:, None] * bx[None, :] + ay[:, None] * by[None, :] + az[:, None] * bz[None, :]


@triton.jit
def _codes(s, cr, er, ur, mr, cc, ec, uc, mc, cwa, cwe):
    """s + cwa [same chain] + cwe [same entity]: one number for the tile when the chain and the entity are the same over the real rows and over the real columns,
    else per element"""
    if ur & uc:
        same_c = _first(cr, mr) == _first(cc, mc)
        same_e = _first(er, mr) == _first(ec, mc)
        s = s + (tl.where(same_c, cwa, 0.0) + tl.where(same_e, cwe, 0.0))
    else:
        s = s + tl.where(cr[:, None] == cc[None, :], cwa, 0.0) + \
            tl.where(er[:, None] == ec[None, :], cwe, 0.0)
    return s


# ------------------------------------------------------------------------------------------------------------------------------------------- forward
@triton.jit
def _fwd_step(start_n, q_a, q_b, kb, vb, skn, svn, nv, m_i, l_i, acc_a, acc_b, qk_scale, qx, qy, qz, qc, qe, POS, IDS, spb, b64, N, w, cwa, cwe, bias,
              DQK: tl.constexpr, QA: tl.constexpr, QB: tl.constexpr, DV: tl.constexpr, VA: tl.constexpr, VB: tl.constexpr, DIST: tl.constexpr,
              CODES_ELEM: tl.constexpr, MODE: tl.constexpr, BLOCK_N: tl.constexpr, CODES_TILE: tl.constexpr = False, qu=False, m_in=None):
    """one key tile of the online softmax. The chain / entity term: per element (CODES_ELEM), the number `bias` for the whole tile (a uniform pair of tiles; 0
    without the term), or (CODES_TILE) decided in the tile (_codes: a branch)"""
    offs_n = start_n + tl.arange(0, BLOCK_N)
    n_in = offs_n < nv
    s = _dot(q_a, _load_cols(kb, offs_n, skn, n_in, DQK, 0, QA), MODE)
    if QB > 0:
        s += _dot(q_b, _load_cols(kb, offs_n, skn, n_in, DQK, QA, QB), MODE)
    s = s * qk_scale
    kx, ky, kz, kn, kc, ke, ku = _side(
        POS, IDS, spb, b64, offs_n, n_in, N, w, DIST, CODES_ELEM or CODES_TILE)
    if DIST:
        s += _dist(qx, qy, qz, kx, ky, kz, kn, False)
    if CODES_TILE:
        s = _codes(s, qc, qe, qu, m_in, kc, ke, ku, n_in, cwa, cwe)
    elif CODES_ELEM:
        s = s + tl.where(qc[:, None] == kc[None, :], cwa, 0.0) + \
            tl.where(qe[:, None] == ke[None, :], cwe, 0.0)
    else:
        s = s + bias
    s = tl.where(n_in[None, :], s, -float("inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    alpha = tl.math.exp2(m_i - m_new)
    p = tl.math.exp2(s - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    v_a = _load_rows(vb, offs_n, svn, n_in, DV, 0, VA)
    acc_a = acc_a * alpha[:, None] + _dot(p.to(v_a.dtype), v_a, MODE)
    if VB > 0:
        v_b = _load_rows(vb, offs_n, svn, n_in, DV, VA, VB)
        acc_b = acc_b * alpha[:, None] + _dot(p.to(v_b.dtype), v_b, MODE)
    return m_new, l_i, acc_a, acc_b


@triton.jit
def _fwd(Q, K, V, POS, W, IDS, CW, NV, TILES, O, LSE, qk_scale, H, N, spb, GS,
         sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sob, soh, son,
         DQK: tl.constexpr, QA: tl.constexpr, QB: tl.constexpr, DV: tl.constexpr, VA: tl.constexpr, VB: tl.constexpr,
         DIST: tl.constexpr, CODES: tl.constexpr, MODE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, ORDERED: tl.constexpr):
    """ORDERED: TILES (CODES; _tile_order): the key tiles in the order uniform (one chain and one entity over their real rows) first, then the others; the number of
    uniform tiles and of all tiles with real rows; the chain and entity of every tile. A uniform query tile adds one number per uniform key tile (the online
    softmax does not depend on the order of the key tiles): two loops without a branch inside (a branch in the loop stops the software pipelining)"""
    pid_m, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    b64, h64 = b.to(tl.int64), h.to(tl.int64)
    # the structure of the sample (GS 0: one structure for every sample)
    g64 = b64 * GS
    NV, IDS, TILES = NV + g64, IDS + g64 * 2 * N, TILES + g64 * (2 + 3 * N)
    nv = tl.load(NV)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_in = offs_m < nv
    qb, kb, vb = Q + b64 * sqb + h64 * sqh, K + b64 * \
        skb + h64 * skh, V + b64 * svb + h64 * svh
    q_a = _load_rows(qb, offs_m, sqn, m_in, DQK, 0, QA)
    q_b = q_a
    if QB > 0:
        q_b = _load_rows(qb, offs_m, sqn, m_in, DQK, QA, QB)
    w = 0.0
    cwa = 0.0
    cwe = 0.0
    if DIST:
        w = tl.load(W + b64 * H + h64) * 1.4426950408889634
    if CODES:
        cwa = tl.load(CW + 2 * h64) * 1.4426950408889634
        cwe = tl.load(CW + 2 * h64 + 1) * 1.4426950408889634
    qx, qy, qz, _, qc, qe, qu = _side(
        POS, IDS, spb, b64, offs_m, m_in, N, w, DIST, CODES)        # the query side, once
    qx, qy, qz = 2 * w * qx, 2 * w * qy, 2 * w * qz
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc_a = tl.zeros([BLOCK_M, VA], tl.float32)
    acc_b = acc_a
    if VB > 0:
        acc_b = tl.zeros([BLOCK_M, VB], tl.float32)
    # a query tile of padding attends to nothing
    live = pid_m * BLOCK_M < nv
    if CODES and ORDERED:
        n_uni = tl.where(live & qu, tl.load(TILES), 0)
        n_all = tl.where(live, tl.load(TILES + 1), 0)
        order, tchain, tent = TILES + 2, TILES + 2 + N, TILES + 2 + 2 * N
        qc0, qe0 = _first(qc, m_in), _first(qe, m_in)
        for it in tl.range(0, n_uni):
            kt = tl.load(order + it)
            bias = tl.where(tl.load(tchain + kt) == qc0, cwa, 0.0) + \
                tl.where(tl.load(tent + kt) == qe0, cwe, 0.0)
            m_i, l_i, acc_a, acc_b = _fwd_step(kt * BLOCK_N, q_a, q_b, kb, vb, skn, svn, nv, m_i, l_i, acc_a, acc_b, qk_scale, qx, qy, qz, qc, qe, POS, IDS, spb,
                                               b64, N, w, cwa, cwe, bias, DQK, QA, QB, DV, VA, VB, DIST, False, MODE, BLOCK_N)
        for it in tl.range(n_uni, n_all):
            kt = tl.load(order + it)
            m_i, l_i, acc_a, acc_b = _fwd_step(kt * BLOCK_N, q_a, q_b, kb, vb, skn, svn, nv, m_i, l_i, acc_a, acc_b, qk_scale, qx, qy, qz, qc, qe, POS, IDS, spb,
                                               b64, N, w, cwa, cwe, 0.0, DQK, QA, QB, DV, VA, VB, DIST, True, MODE, BLOCK_N)
    else:
        hi = tl.where(live, nv, 0)
        for start_n in tl.range(0, hi, BLOCK_N):
            m_i, l_i, acc_a, acc_b = _fwd_step(start_n, q_a, q_b, kb, vb, skn, svn, nv, m_i, l_i, acc_a, acc_b, qk_scale, qx, qy, qz, qc, qe, POS, IDS, spb,
                                               b64, N, w, cwa, cwe, 0.0, DQK, QA, QB, DV, VA, VB, DIST, False, MODE, BLOCK_N, CODES, qu, m_in)
    live = m_in & (l_i > 0.0)
    inv = tl.where(live, 1.0 / tl.where(live, l_i, 1.0), 0.0)
    ob = O + b64 * sob + h64 * soh
    m_all = offs_m < N
    _store_rows(ob, offs_m, son, m_all,
                (acc_a * inv[:, None]).to(O.dtype.element_ty), DV, 0, VA)
    if VB > 0:
        _store_rows(ob, offs_m, son, m_all,
                    (acc_b * inv[:, None]).to(O.dtype.element_ty), DV, VA, VB)
    tl.store(LSE + (b64 * H + h64) * N + offs_m, tl.where(live, m_i +
             tl.math.log2(tl.where(live, l_i, 1.0)), 0.0), mask=m_all)


# ------------------------------------------------------------------------------------------------------------------------------------------- backward
@triton.jit
def _bwd_delta(O, DO, DELTA, R, DV: tl.constexpr, PD: tl.constexpr, BLOCK: tl.constexpr):
    """delta = rowsum(o * do) in float32 over the rows of o, do [R, DV] (contiguous): one pass, the inputs read once in their dtype"""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cols = tl.arange(0, PD)
    m = (rows < R)[:, None] & (cols < DV)[None, :]
    off = rows.to(tl.int64)[:, None] * DV + cols[None, :]
    o = tl.load(O + off, mask=m, other=0.0).to(tl.float32)
    do = tl.load(DO + off, mask=m, other=0.0).to(tl.float32)
    tl.store(DELTA + rows, tl.sum(o * do, 1), mask=rows < R)


@triton.jit
def _bwd_step(start_m, k_a, k_b, v_a, v_b, dk_a, dk_b, dv_a, dv_b, gw, ga, ge, qb, dob, sqn, sdon, nv, n_in, LSE, DELTA, DQ32, bh64, qk_scale, scale,
              kx, ky, kz, kn, kc, ke, POS, IDS, spb, b64, N, w, inv_w, cwa, cwe, same_c, same_e,
              DQK: tl.constexpr, QA: tl.constexpr, QB: tl.constexpr, DV: tl.constexpr, VA: tl.constexpr, VB: tl.constexpr, DIST: tl.constexpr,
              CODES: tl.constexpr, CODES_ELEM: tl.constexpr, GRAD_W: tl.constexpr, GRAD_CW: tl.constexpr, MODE: tl.constexpr, BLOCK_M: tl.constexpr,
              FUSED_DQ: tl.constexpr, CODES_TILE: tl.constexpr = False, ku=False, sg=1.0, inv=1.0):
    """one query tile of the backward of a key tile (scores in the [key, query] orientation). The chain / entity term: per element (CODES_ELEM) or, for a uniform
    pair of tiles, the indicators same_c, same_e (0 / 1) for the whole tile. sg: the power of two do is read with (and the gradients are divided by)"""
    offs_m = start_m + tl.arange(0, BLOCK_M)
    m_in = offs_m < nv
    qt_a = _load_cols(qb, offs_m, sqn, m_in, DQK, 0,
                      QA)                          # [QA, BM]
    # [BN, BM]
    st = _dot(k_a, qt_a, MODE)
    qt_b = qt_a
    if QB > 0:
        qt_b = _load_cols(qb, offs_m, sqn, m_in, DQK, QA, QB)
        st += _dot(k_b, qt_b, MODE)
    st = st * qk_scale
    qx, qy, qz, qn, qc, qe, qu = _side(
        POS, IDS, spb, b64, offs_m, m_in, N, w, DIST, CODES_ELEM or CODES_TILE)
    t = st
    if DIST:
        t = _dist(kx, ky, kz, qx, qy, qz, kn, True)
        st += t
    if CODES_TILE:
        st = _codes(st, kc, ke, ku, n_in, qc, qe, qu, m_in, cwa, cwe)
    elif CODES_ELEM:
        eq_c, eq_e = kc[:, None] == qc[None, :], ke[:, None] == qe[None, :]
        st = st + tl.where(eq_c, cwa, 0.0) + tl.where(eq_e, cwe, 0.0)
    elif CODES:
        st = st + (same_c * cwa + same_e * cwe)
    lse = tl.load(LSE + bh64 * N + offs_m, mask=m_in, other=0.0)
    delta = tl.load(DELTA + bh64 * N + offs_m, mask=m_in, other=0.0) * sg
    # p <= 1 exactly (the forward and this kernel may round the scores differently)
    pt = tl.where(n_in[:, None] & m_in[None, :], tl.math.exp2(
        tl.minimum(st - lse[None, :], 0.0)), 0.0)
    # [BM, VA] (in the do scale)
    do_a = _load_rows(dob, offs_m, sdon, m_in, DV, 0, VA)
    do_a = (do_a * sg).to(do_a.dtype)
    dv_a += _dot(pt.to(do_a.dtype), do_a, MODE)
    # [BN, BM]
    dpt = _dot(v_a, tl.trans(do_a), MODE)
    if VB > 0:
        do_b = _load_rows(dob, offs_m, sdon, m_in, DV, VA, VB)
        do_b = (do_b * sg).to(do_b.dtype)
        dv_b += _dot(pt.to(do_b.dtype), do_b, MODE)
        dpt += _dot(v_b, tl.trans(do_b), MODE)
    # d loss / d s (natural units)
    dst = pt * (dpt - delta[None, :])
    dk_a += _dot(dst.to(qt_a.dtype), tl.trans(qt_a), MODE)
    if QB > 0:
        dk_b += _dot(dst.to(qt_b.dtype), tl.trans(qt_b), MODE)
    if FUSED_DQ:
        dqp = DQ32 + bh64 * N * DQK
        cols = tl.arange(0, QA)
        dq_a = _dot(tl.trans(dst).to(k_a.dtype), k_a, MODE) * \
            (scale * inv)         # [BM, QA]
        tl.atomic_add(dqp + offs_m[:, None] * DQK + cols[None, :], dq_a,
                      mask=m_in[:, None] & (cols < DQK)[None, :], sem="relaxed")
        if QB > 0:
            cols_b = QA + tl.arange(0, QB)
            dq_b = _dot(tl.trans(dst).to(k_b.dtype), k_b, MODE) * (scale * inv)
            tl.atomic_add(dqp + offs_m[:, None] * DQK + cols_b[None, :], dq_b,
                          mask=m_in[:, None] & (cols_b < DQK)[None, :], sem="relaxed")
    # -|p_i - p_j|^2 = t / w - |p_i|^2 (qn = -w |p_i|^2)
    if GRAD_W:
        gw += tl.sum(dst * (t + qn[None, :]), 1) * (inv_w * inv)
    if GRAD_CW and CODES_TILE:
        if ku & qu:
            rs = tl.sum(dst, 1) * inv
            ga += tl.where(_first(kc, n_in) == _first(qc, m_in), rs, 0.0)
            ge += tl.where(_first(ke, n_in) == _first(qe, m_in), rs, 0.0)
        else:
            ga += tl.sum(tl.where(kc[:, None] ==
                         qc[None, :], dst, 0.0), 1) * inv
            ge += tl.sum(tl.where(ke[:, None] ==
                         qe[None, :], dst, 0.0), 1) * inv
    elif GRAD_CW:
        if CODES_ELEM:
            ga += tl.sum(tl.where(eq_c, dst, 0.0), 1) * inv
            ge += tl.sum(tl.where(eq_e, dst, 0.0), 1) * inv
        else:
            rs = tl.sum(dst, 1) * inv
            ga += rs * same_c
            ge += rs * same_e
    return dk_a, dk_b, dv_a, dv_b, gw, ga, ge


@triton.jit
def _bwd_dkdv(Q, K, V, POS, W, IDS, CW, NV, TILES, DO, LSE, DELTA, DOSC, DK, DV_, DW, DCW, DQ32, qk_scale, scale, H, N, spb, GS,
              sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sdob, sdoh, sdon, sdkb, sdkh, sdkn, sdvb, sdvh, sdvn,
              DQK: tl.constexpr, QA: tl.constexpr, QB: tl.constexpr, DV: tl.constexpr, VA: tl.constexpr, VB: tl.constexpr,
              DIST: tl.constexpr, CODES: tl.constexpr, GRAD_W: tl.constexpr, GRAD_CW: tl.constexpr, MODE: tl.constexpr,
              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, FUSED_DQ: tl.constexpr, ORDERED: tl.constexpr):
    """one key block: loops over the query blocks; dk, dv and the weight gradients of the block. FUSED_DQ: also dq, accumulated with atomic adds into the float32
    DQ32 [B, H, N, DQK] (one pass over the scores instead of two). ORDERED: TILES (CODES): the query tiles in the order uniform first (as _fwd: two loops, a uniform key
    tile against the uniform query tiles with one number per tile). DOSC * do is the scale of the half precision backward (see _backward): do is read with it,
    every gradient is written divided by it"""
    pid_n, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    b64, h64 = b.to(tl.int64), h.to(tl.int64)
    bh64 = b64 * H + h64
    g64 = b64 * GS
    sg = tl.load(DOSC)
    inv = 1.0 / sg
    NV, IDS, TILES = NV + g64, IDS + g64 * 2 * N, TILES + g64 * (2 + 3 * N)
    nv = tl.load(NV)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_in = offs_n < nv
    qb, kb, vb, dob = Q + b64 * sqb + h64 * sqh, K + b64 * skb + h64 * \
        skh, V + b64 * svb + h64 * svh, DO + b64 * sdob + h64 * sdoh
    k_a = _load_rows(kb, offs_n, skn, n_in, DQK, 0, QA)
    v_a = _load_rows(vb, offs_n, svn, n_in, DV, 0, VA)
    k_b, v_b = k_a, v_a
    if QB > 0:
        k_b = _load_rows(kb, offs_n, skn, n_in, DQK, QA, QB)
    if VB > 0:
        v_b = _load_rows(vb, offs_n, svn, n_in, DV, VA, VB)
    w = 0.0
    cwa = 0.0
    cwe = 0.0
    if DIST:
        w = tl.load(W + b64 * H + h64) * 1.4426950408889634
    if CODES:
        cwa = tl.load(CW + 2 * h64) * 1.4426950408889634
        cwe = tl.load(CW + 2 * h64 + 1) * 1.4426950408889634
    dk_a = tl.zeros([BLOCK_N, QA], tl.float32)
    dv_a = tl.zeros([BLOCK_N, VA], tl.float32)
    dk_b, dv_b = dk_a, dv_a
    if QB > 0:
        dk_b = tl.zeros([BLOCK_N, QB], tl.float32)
    if VB > 0:
        dv_b = tl.zeros([BLOCK_N, VB], tl.float32)
    gw = tl.zeros([BLOCK_N], tl.float32)
    ga = tl.zeros([BLOCK_N], tl.float32)
    ge = tl.zeros([BLOCK_N], tl.float32)
    kx, ky, kz, kn, kc, ke, ku = _side(
        POS, IDS, spb, b64, offs_n, n_in, N, w, DIST, CODES)        # the key side, once
    kx, ky, kz = 2 * w * kx, 2 * w * ky, 2 * w * kz
    inv_w = 1.0 / w
    live = pid_n * BLOCK_N < nv
    if CODES and ORDERED:
        n_uni = tl.where(live & ku, tl.load(TILES), 0)
        n_all = tl.where(live, tl.load(TILES + 1), 0)
        order, tchain, tent = TILES + 2, TILES + 2 + N, TILES + 2 + 2 * N
        kc0, ke0 = _first(kc, n_in), _first(ke, n_in)
        for it in tl.range(0, n_uni):
            qt = tl.load(order + it)
            same_c = (tl.load(tchain + qt) == kc0).to(tl.float32)
            same_e = (tl.load(tent + qt) == ke0).to(tl.float32)
            dk_a, dk_b, dv_a, dv_b, gw, ga, ge = _bwd_step(qt * BLOCK_M, k_a, k_b, v_a, v_b, dk_a, dk_b, dv_a, dv_b, gw, ga, ge, qb, dob, sqn, sdon, nv, n_in,
                                                           LSE, DELTA, DQ32, bh64, qk_scale, scale, kx, ky, kz, kn, kc, ke, POS, IDS, spb, b64, N, w, inv_w,
                                                           cwa, cwe, same_c, same_e, DQK, QA, QB, DV, VA, VB, DIST, CODES, False, GRAD_W, GRAD_CW, MODE,
                                                           BLOCK_M, FUSED_DQ, sg=sg, inv=inv)
        for it in tl.range(n_uni, n_all):
            qt = tl.load(order + it)
            dk_a, dk_b, dv_a, dv_b, gw, ga, ge = _bwd_step(qt * BLOCK_M, k_a, k_b, v_a, v_b, dk_a, dk_b, dv_a, dv_b, gw, ga, ge, qb, dob, sqn, sdon, nv, n_in,
                                                           LSE, DELTA, DQ32, bh64, qk_scale, scale, kx, ky, kz, kn, kc, ke, POS, IDS, spb, b64, N, w, inv_w,
                                                           cwa, cwe, 0.0, 0.0, DQK, QA, QB, DV, VA, VB, DIST, CODES, True, GRAD_W, GRAD_CW, MODE,
                                                           BLOCK_M, FUSED_DQ, sg=sg, inv=inv)
    else:
        hi = tl.where(live, nv, 0)
        for start_m in tl.range(0, hi, BLOCK_M):
            dk_a, dk_b, dv_a, dv_b, gw, ga, ge = _bwd_step(start_m, k_a, k_b, v_a, v_b, dk_a, dk_b, dv_a, dv_b, gw, ga, ge, qb, dob, sqn, sdon, nv, n_in,
                                                           LSE, DELTA, DQ32, bh64, qk_scale, scale, kx, ky, kz, kn, kc, ke, POS, IDS, spb, b64, N, w, inv_w,
                                                           cwa, cwe, 0.0, 0.0, DQK, QA, QB, DV, VA, VB, DIST, False, False, GRAD_W, GRAD_CW, MODE,
                                                           BLOCK_M, FUSED_DQ, CODES, ku, sg=sg, inv=inv)
    n_all = offs_n < N
    dkb, dvb = DK + b64 * sdkb + h64 * sdkh, DV_ + b64 * sdvb + h64 * sdvh
    _store_rows(dkb, offs_n, sdkn, n_all, (dk_a * (scale * inv)
                                           ).to(DK.dtype.element_ty), DQK, 0, QA)
    if QB > 0:
        _store_rows(dkb, offs_n, sdkn, n_all, (dk_b * (scale * inv)
                                               ).to(DK.dtype.element_ty), DQK, QA, QB)
    _store_rows(dvb, offs_n, sdvn, n_all,
                (dv_a * inv).to(DV_.dtype.element_ty), DV, 0, VA)
    if VB > 0:
        _store_rows(dvb, offs_n, sdvn, n_all,
                    (dv_b * inv).to(DV_.dtype.element_ty), DV, VA, VB)
    if GRAD_W:
        tl.atomic_add(DW + b64 * H + h64, tl.sum(gw, 0), sem="relaxed")
    if GRAD_CW:
        tl.atomic_add(DCW + 2 * h64, tl.sum(ga, 0), sem="relaxed")
        tl.atomic_add(DCW + 2 * h64 + 1, tl.sum(ge, 0), sem="relaxed")


@triton.jit
def _bwd_dq(Q, K, V, POS, W, IDS, CW, NV, DO, LSE, DELTA, DOSC, DQ, qk_scale, scale, H, N, spb, GS,
            sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sdob, sdoh, sdon, sdqb, sdqh, sdqn,
            DQK: tl.constexpr, QA: tl.constexpr, QB: tl.constexpr, DV: tl.constexpr, VA: tl.constexpr, VB: tl.constexpr,
            DIST: tl.constexpr, CODES: tl.constexpr, MODE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """one query block: loops over the key blocks; dq"""
    pid_m, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    b64, h64 = b.to(tl.int64), h.to(tl.int64)
    g64 = b64 * GS
    sg = tl.load(DOSC)
    inv = 1.0 / sg
    NV, IDS = NV + g64, IDS + g64 * 2 * N
    nv = tl.load(NV)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_in = offs_m < nv
    qb, kb, vb, dob = Q + b64 * sqb + h64 * sqh, K + b64 * skb + h64 * \
        skh, V + b64 * svb + h64 * svh, DO + b64 * sdob + h64 * sdoh
    q_a = _load_rows(qb, offs_m, sqn, m_in, DQK, 0, QA)
    do_a = _load_rows(dob, offs_m, sdon, m_in, DV, 0, VA)
    do_a = (do_a * sg).to(do_a.dtype)
    if QB > 0:
        q_b = _load_rows(qb, offs_m, sqn, m_in, DQK, QA, QB)
    if VB > 0:
        do_b = _load_rows(dob, offs_m, sdon, m_in, DV, VA, VB)
        do_b = (do_b * sg).to(do_b.dtype)
    lse = tl.load(LSE + (b64 * H + h64) * N + offs_m, mask=m_in, other=0.0)
    delta = tl.load(DELTA + (b64 * H + h64) * N +
                    offs_m, mask=m_in, other=0.0) * sg
    w = 0.0
    cwa = 0.0
    cwe = 0.0
    if DIST:
        w = tl.load(W + b64 * H + h64) * 1.4426950408889634
    if CODES:
        cwa = tl.load(CW + 2 * h64) * 1.4426950408889634
        cwe = tl.load(CW + 2 * h64 + 1) * 1.4426950408889634
    dq_a = tl.zeros([BLOCK_M, QA], tl.float32)
    if QB > 0:
        dq_b = tl.zeros([BLOCK_M, QB], tl.float32)
    qx, qy, qz, _, qc, qe, qu = _side(
        POS, IDS, spb, b64, offs_m, m_in, N, w, DIST, CODES)        # the query side, once
    qx, qy, qz = 2 * w * qx, 2 * w * qy, 2 * w * qz
    hi = tl.where(pid_m * BLOCK_M < nv, nv, 0)
    for start_n in tl.range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_in = offs_n < nv
        k_a = _load_rows(kb, offs_n, skn, n_in, DQK, 0,
                         QA)                        # [BN, QA]
        s = _dot(q_a, tl.trans(k_a), MODE)
        if QB > 0:
            k_b = _load_rows(kb, offs_n, skn, n_in, DQK, QA, QB)
            s += _dot(q_b, tl.trans(k_b), MODE)
        s = s * qk_scale
        kx, ky, kz, kn, kc, ke, ku = _side(
            POS, IDS, spb, b64, offs_n, n_in, N, w, DIST, CODES)
        if DIST:
            s += _dist(qx, qy, qz, kx, ky, kz, kn, False)
        if CODES:
            s = _codes(s, qc, qe, qu, m_in, kc, ke, ku, n_in, cwa, cwe)
        p = tl.where(m_in[:, None] & n_in[None, :], tl.math.exp2(
            tl.minimum(s - lse[:, None], 0.0)), 0.0)
        dp = _dot(do_a, _load_cols(vb, offs_n, svn, n_in,
                  DV, 0, VA), MODE)        # [BM, BN]
        if VB > 0:
            dp += _dot(do_b, _load_cols(vb, offs_n,
                       svn, n_in, DV, VA, VB), MODE)
        ds = p * (dp - delta[:, None])
        dq_a += _dot(ds.to(k_a.dtype), k_a, MODE)
        if QB > 0:
            dq_b += _dot(ds.to(k_b.dtype), k_b, MODE)
    m_all = offs_m < N
    dqb = DQ + b64 * sdqb + h64 * sdqh
    _store_rows(dqb, offs_m, sdqn, m_all, (dq_a * (scale * inv)
                                           ).to(DQ.dtype.element_ty), DQK, 0, QA)
    if QB > 0:
        _store_rows(dqb, offs_m, sdqn, m_all, (dq_b * (scale * inv)
                                               ).to(DQ.dtype.element_ty), DQK, QA, QB)


# ------------------------------------------------------------------------------------------------------------------------------------------- launch
def _config(half: bool, n: int, width: int, kernel: str):
    """(BLOCK_M, BLOCK_N, num_warps, num_stages) of kernel "fwd", "dkdv" or "dq", fixed (see the module docstring)"""
    if half:                    # swept on an H20 (float16) at the atoms (48 x 4 x 2048, widths 76 / 79) and the tokens (48 x 16 x 256, 54 / 57)
        if kernel in CONFIG_OVERRIDE:
            return CONFIG_OVERRIDE[kernel]
        # one 64-wide block (mini_aligned): atoms 48 x 4 x 2048 forward + backward 11.6 ms (76 wide: 21.9), tokens 48 x 16 x 256 2.3 ms (2.6)
        if width == 64:
            # (re-swept after the two-loop code terms: atoms forward 1.78 ms with at most 168 registers, backward 6.68 ms)
            if n > 1024:
                return {"fwd": (128, 64, 4, 2), "fused": (32, 64, 4, 3)}.get(kernel, (64, 64, 4, 2))
            # the fragments (48 x 8 x 1024): a 128-row query tile (a 64 x 64 tile is 1.2x the forward and 1.14x the backward there: the scores of
            if n > 512:
                # 64 rows leave a fifth of the tensor cores idle)
                return {"fwd": (128, 64, 4, 2), "fused": (32, 64, 4, 2)}.get(kernel, (64, 64, 4, 2))
            # the conformers (48 x 16 x 256): a 64 x 64 tile (a 32-row key block: 1.7x the backward of the fragment attention)
            return (64, 64, 4, 2)
        if kernel == "fused":
            return (64, 64, 4, 2) if n > 1024 else (32, 128, 4, 2)
        return {"fwd": (128, 32, 4, 2), "dkdv": (32, 128, 8, 2), "dq": (128, 32, 4, 2)}[kernel]
    return {"fwd": (64, 32, 4, 2), "dkdv": (32, 64, 4, 2), "dq": (64, 32, 4, 2), "fused": (32, 64, 4, 3)}[kernel]


def _fused(half: bool, n: int) -> bool:
    """the backward in one pass over the scores (dq by float32 atomic adds) instead of two, where it is faster (forward + backward, H20, Pomelo mini): float16 atoms
    24.5 -> 21.9 ms, tokens 3.9 -> 2.6 ms, float32 (3xTF32) tokens 7.1 -> 5.4 ms; the float32 atoms are slower fused (93 -> 106 ms: the 3xTF32 dq of every tile)"""
    return FUSED_DQ and (half or n <= 1024)


FUSED_DQ = True
# more rows: the tiles in the order uniform first, two loops (_tile_order); fewer (the tokens): one loop, the uniform tiles by a branch
ORDERED_ROWS = 1024
# {kernel: (BLOCK_M, BLOCK_N, warps, stages)}: the sweeps (scripts/diagnose)
CONFIG_OVERRIDE = {}
# {"fwd" / "bwd": registers per thread}: a cap (3 programs of 4 warps per SM instead of 2; default: 168 for the 64-wide half-precision
MAXNREG = {}
# forward of more than 1024 rows, 1.96 -> 1.78 ms at the atoms; the fused half-precision backward of more than 1024 rows: 255, at the
# atoms of a 48 x 1 step 7.51 -> 7.08 ms)


def _mode(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return MODES["fp16"]
    if dtype == torch.bfloat16:
        return MODES["bf16"]
    return MODES["tf32x3"] if torch.get_float32_matmul_precision() == "highest" else MODES["tf32"]


def _tile_order(ids: torch.Tensor, n_valid: torch.Tensor, tile: int) -> torch.Tensor:
    """ids [G, 2, N] (chain, entity of every structure; int32), n_valid [G] -> int32 [G, 2 + 3 N]: per structure the number of uniform key tiles of `tile`
    rows (one chain and one entity over their real rows), the number of tiles with real rows, the tiles in the order uniform, the others, the empty ones
    (padded to N entries), the chain and the entity of every tile (its first real row). Torch ops on the device (no synchronisation)"""
    g, _, n = ids.shape
    nt = -(-n // tile)
    big = 2 ** 30
    real = (torch.arange(nt * tile, device=ids.device)
            [None] < n_valid[:, None]).view(g, nt, tile)
    x = F.pad(ids, (0, nt * tile - n)).view(g, 2, nt, tile)
    # [G, 2, nt]
    lo = torch.where(real[:, None], x, big).amin(-1)
    hi = torch.where(real[:, None], x, -big).amax(-1)
    has = real.any(-1)
    uni = (lo == hi).all(1) & has
    key = torch.where(uni, 0, torch.where(has, 1, 2))
    order = torch.sort(key, dim=-1, stable=True).indices.to(torch.int32)
    out = torch.zeros(g, 2 + 3 * n, device=ids.device, dtype=torch.int32)
    out[:, 0], out[:, 1] = uni.sum(-1), has.sum(-1)
    out[:, 2:2 + nt] = order
    out[:, 2 + n:2 + n + nt] = lo[:, 0]
    out[:, 2 + 2 * n:2 + 2 * n + nt] = lo[:, 1]
    return out


def _dummy(device) -> torch.Tensor:
    return torch.zeros(1, device=device, dtype=torch.float32)


def _tile_order_memo(ids: torch.Tensor, n_valid: torch.Tensor, tile: int) -> torch.Tensor:
    """the tile order of `tile` rows, made once per ids / n_valid and tile size (the forward and the backward of every block of one scale share it)"""
    return _memo((ids, n_valid), f"tiles{tile}", lambda: _tile_order(ids, n_valid, tile))


def _widths(q, v):
    return (q.shape[-1], *split_width(q.shape[-1]), v.shape[-1], *split_width(v.shape[-1]))


def _fwd_impl(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n_valid: torch.Tensor, pos: Optional[torch.Tensor], w: Optional[torch.Tensor],
              ids: Optional[torch.Tensor], code_weight: Optional[torch.Tensor], scale: float, mode: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """-> o [B, H, N, Dv] (contiguous), lse [B, H, N] (log2 units)"""
    B, H, N, _ = q.shape
    dqk, qa, qb, dv, va, vb = _widths(q, v)
    o = torch.empty(B, H, N, dv, device=q.device, dtype=q.dtype)
    lse = torch.empty(B, H, N, device=q.device, dtype=torch.float32)
    bm, bn, warps, stages = _config(mode >= MODES["bf16"], N, qa + qb, "fwd")
    z = _dummy(q.device)
    ordered = ids is not None and N > ORDERED_ROWS
    tiles = _tile_order_memo(ids, n_valid, bn) if ordered else z
    cap = MAXNREG.get("fwd", 168 if mode >= MODES["bf16"] and N >
                      1024 and qa + qb == 64 and "fwd" not in CONFIG_OVERRIDE else None)
    extra = {"maxnreg": cap} if cap else {}
    _fwd[(triton.cdiv(N, bm), B * H)](
        q, k, v, pos if pos is not None else z, w if w is not None else z, ids if ids is not None else z, code_weight if code_weight is not None else z,
        n_valid, tiles, o, lse, scale *
        LOG2E, H, N, pos.stride(0) if pos is not None else 0, int(
            n_valid.shape[0] > 1),
        *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *o.stride()[:3],
        DQK=dqk, QA=qa, QB=qb, DV=dv, VA=va, VB=vb, DIST=pos is not None, CODES=ids is not None, MODE=mode,
        BLOCK_M=bm, BLOCK_N=bn, ORDERED=ordered, num_warps=warps, num_stages=stages, **extra)
    return o, lse


_attention_fwd = torch.library.custom_op(
    "pomelo::attention_fwd", mutates_args=())(_fwd_impl)


@_attention_fwd.register_fake
def _(q, k, v, n_valid, pos, w, ids, code_weight, scale, mode):
    B, H, N, _ = q.shape
    return q.new_empty(B, H, N, v.shape[-1]), q.new_empty(B, H, N, dtype=torch.float32)


def _bwd_impl(do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor, n_valid: torch.Tensor,
              pos: Optional[torch.Tensor], w: Optional[torch.Tensor], ids: Optional[torch.Tensor], code_weight: Optional[torch.Tensor],
              scale: float, mode: int, grad_w: bool, grad_cw: bool, do_scale: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> dq, dk, dv (the shapes and dtype of q, k, v), dw [B, H], dcode_weight [H, 2] (float32; zeros when not requested). do_scale: the power of two do
    is read with, every gradient is returned divided by it (see _backward)"""
    B, H, N, _ = q.shape
    dqk, qa, qb, dv, va, vb = _widths(q, v)
    do = do if do.stride(-1) == 1 else do.contiguous()
    delta = torch.empty(B, H, N, device=q.device,
                        dtype=torch.float32)                 # rowsum(o * do)
    pd = triton.next_power_of_2(dv)
    blk = max(1, 4096 // pd)
    _bwd_delta[(triton.cdiv(B * H * N, blk),)](o.contiguous(), do.contiguous(),
                                               delta, B * H * N, DV=dv, PD=pd, BLOCK=blk, num_warps=4)
    dq, dk = torch.empty_like(q), torch.empty_like(k)
    dvv = torch.empty_like(v)
    gw = torch.zeros(B, H, device=q.device, dtype=torch.float32)
    gcw = torch.zeros(H, 2, device=q.device, dtype=torch.float32)
    z = _dummy(q.device)
    common = (pos if pos is not None else z, w if w is not None else z,
              ids if ids is not None else z, code_weight if code_weight is not None else z, n_valid)
    flags = dict(DQK=dqk, QA=qa, QB=qb, DV=dv, VA=va, VB=vb,
                 DIST=pos is not None, CODES=ids is not None, MODE=mode)
    sp = pos.stride(0) if pos is not None else 0
    half = mode >= MODES["bf16"]
    fused = _fused(mode >= MODES["bf16"], N)
    dq32 = torch.zeros(B, H, N, dqk, device=q.device,
                       dtype=torch.float32) if fused else z
    bm, bn, warps, stages = _config(
        half, N, qa + qb, "fused" if fused else "dkdv")
    flags.update(BLOCK_M=bm, BLOCK_N=bn)
    ordered = ids is not None and N > ORDERED_ROWS
    # the query tiles
    tiles = _tile_order_memo(ids, n_valid, bm) if ordered else z
    gs = int(n_valid.shape[0] > 1)
    args = (q, k, v, *common, tiles, do, lse, delta, do_scale, dk, dvv, gw, gcw, dq32, scale * LOG2E, scale, H, N, sp, gs,
            *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *do.stride()[:3], *dk.stride()[:3], *dvv.stride()[:3])
    grads = dict(GRAD_W=grad_w and pos is not None,
                 GRAD_CW=grad_cw and ids is not None, FUSED_DQ=fused, ORDERED=ordered)
    cap = MAXNREG.get("bwd", 255 if half and fused and N >
                      1024 and "fused" not in CONFIG_OVERRIDE else None)
    extra = {"maxnreg": cap} if cap else {}
    _bwd_dkdv[(triton.cdiv(N, bn), B * H)](*args, **grads,
                                           num_warps=warps, num_stages=stages, **flags, **extra)
    if fused:
        return dq32.to(q.dtype), dk, dvv, gw, gcw
    bm, bn, warps, stages = _config(half, N, qa + qb, "dq")
    flags.update(BLOCK_M=bm, BLOCK_N=bn)
    _bwd_dq[(triton.cdiv(N, bm), B * H)](
        q, k, v, *common, do, lse, delta, do_scale, dq, scale * LOG2E, scale, H, N, sp, gs,
        *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *
        do.stride()[:3], *dq.stride()[:3],
        num_warps=warps, num_stages=stages, **flags)
    return dq, dk, dvv, gw, gcw


_attention_bwd = torch.library.custom_op(
    "pomelo::attention_bwd", mutates_args=())(_bwd_impl)


@_attention_bwd.register_fake
def _(do, q, k, v, o, lse, n_valid, pos, w, ids, code_weight, scale, mode, grad_w, grad_cw, do_scale):
    B, H = q.shape[:2]
    return (torch.empty_like(q), torch.empty_like(k), torch.empty_like(v), q.new_empty(B, H, dtype=torch.float32), q.new_empty(H, 2, dtype=torch.float32))


def _setup_context(ctx, inputs, output):
    q, k, v, n_valid, pos, w, ids, code_weight, scale, mode = inputs
    ctx.save_for_backward(
        q, k, v, output[0], output[1], n_valid, pos, w, ids, code_weight)
    ctx.scale, ctx.mode = scale, mode
    ctx.w_dtype = w.dtype if w is not None else None
    ctx.cw_dtype = code_weight.dtype if code_weight is not None else None


# half precision backward: max |do| brought to about this (a power of two) before the kernel
DO_RANGE = 1.0
_ONE = {}


def _one(device) -> torch.Tensor:
    """the float32 1.0 (one tensor per device): the do scale of the backward when it is not rescaled"""
    t = _ONE.get(device)
    if t is None:
        t = _ONE[device] = torch.ones(1, device=device, dtype=torch.float32)
    return t


def _grads(do, scale, mode, grad_w, grad_cw, saved, bwd):
    """the backward of one attention: the gradients of q, k, v, w, code_weight of `bwd` (the op pomelo::attention_bwd, or the plain _bwd_impl of the eager path:
    the same kernels).

    Half precision: do scaled by a power of two s (exact) so that max |do| ~ DO_RANGE, and the kernel divides every gradient by s as it writes it (one multiply
    of the accumulators: no pass over the gradients). The half precision operands of the kernel (do, and ds = p (do v - delta) cast for the dk / dq products: v
    holds the positions, ~20) then neither overflow nor underflow whatever the loss scale of the training (float16: the global scale reached 2^16 and ds
    overflowed)"""
    q, k, v, o, lse, n_valid, pos, w, ids, code_weight = saved
    sg = _one(do.device)
    if mode >= MODES["bf16"]:
        m = do.detach().abs().amax().float()
        sg = torch.exp2(torch.round(torch.log2(
            DO_RANGE / m.clamp(min=1e-30)))).clamp(max=2.0 ** 100)
    return bwd(do, q, k, v, o, lse, n_valid, pos, w, ids, code_weight, scale, mode, grad_w, grad_cw, sg)


def _backward(ctx, do, _dlse):
    grad_w, grad_cw = ctx.needs_input_grad[5], ctx.needs_input_grad[7]
    dq, dk, dv, gw, gcw = _grads(
        do, ctx.scale, ctx.mode, grad_w, grad_cw, ctx.saved_tensors, _attention_bwd)
    return dq, dk, dv, None, None, gw if grad_w else None, None, gcw if grad_cw else None, None, None


class _Attention(torch.autograd.Function):
    """the eager path (see pomelo_attention): one plain autograd node around the kernels, without the torch.library dispatcher, the schema / keyword
    normalisation, the Metadata of the generated Function and the redispatch of register_autograd. Those cost 0.8 ms of python per call whatever the shape, which
    is more than the kernels themselves at the fragments and the conformers (0.8 of the 1.9 ms of the two). The custom ops keep the torch.compile path (opaque,
    with fake implementations)"""

    @staticmethod
    def forward(ctx, q, k, v, n_valid, pos, w, ids, code_weight, scale, mode):
        o, lse = _fwd_impl(q, k, v, n_valid, pos, w,
                           ids, code_weight, scale, mode)
        ctx.save_for_backward(q, k, v, o, lse, n_valid,
                              pos, w, ids, code_weight)
        ctx.scale, ctx.mode = scale, mode
        ctx.grad_w, ctx.grad_cw = ctx.needs_input_grad[5], ctx.needs_input_grad[7]
        return o

    @staticmethod
    def backward(ctx, do):
        grad_w, grad_cw = ctx.grad_w, ctx.grad_cw
        dq, dk, dv, gw, gcw = _grads(
            do, ctx.scale, ctx.mode, grad_w, grad_cw, ctx.saved_tensors, _bwd_impl)
        return dq, dk, dv, None, None, gw if grad_w else None, None, gcw if grad_cw else None, None, None


_attention_fwd.register_autograd(_backward, setup_context=_setup_context)


def pomelo_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n_valid: torch.Tensor, scale: float, pos: Optional[torch.Tensor] = None,
                     w: Optional[torch.Tensor] = None, ids: Optional[torch.Tensor] = None, code_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """the attention of the module docstring.

    Args:
        q, k: [B, H, N, Dqk], v: [B, H, N, Dv]: float32, bfloat16 or float16 of one dtype (the last dimension contiguous)
        n_valid: int32 [G]: the real positions of every structure are 0 .. n_valid - 1; G = 1 (one structure for every sample) or B (one per sample)
        scale: the factor of q . k
        pos: [B, N, 3] positions of the distance term (no gradient) and w [B, H] its weight (>= 0); None: no distance term
        ids: [G, N, 2] (or [N, 2]) integer chain and entity ids of every structure and code_weight [H, 2] the weights of [same chain], [same entity]; None: no
            such terms

    Returns:
        [B, H, N, Dv] (0 at the rows from n_valid on)
    """
    B, H, N, dqk = q.shape
    if k.shape != q.shape or v.shape[:3] != q.shape[:3]:
        raise ValueError(
            f"q, k must be [B, H, N, D] and v [B, H, N, Dv] of the same B, H, N: got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if q.dtype not in (torch.float32, torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(
            f"q, k, v must be float32, bfloat16 or float16 of one dtype, got {q.dtype}, {k.dtype}, {v.dtype}")
    if max(dqk, v.shape[-1]) > 256:
        raise ValueError("head widths up to 256")
    q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
    if pos is not None:
        if pos.shape != (B, N, 3) or w is None or w.shape != (B, H):
            raise ValueError(
                f"the distance term needs pos [B, N, 3] = {(B, N, 3)} (got {tuple(pos.shape)}) and w [B, H]")
        pos = _memo((pos,), "pos", lambda: pos.detach().float().permute(
            0, 2, 1).contiguous())   # [B, 3, N]: one coalesced load per axis
        w = w.float().contiguous()
    n_valid = n_valid.to(device=q.device, dtype=torch.int32).reshape(-1)
    G = n_valid.shape[0]
    if G not in (1, B):
        raise ValueError(
            f"n_valid of {G} structures for {B} samples (one structure for all samples, or one per sample)")
    if ids is not None:
        ids = ids.reshape(-1, N, 2) if ids.dim() == 2 else ids
        if ids.shape != (G, N, 2) or code_weight is None or code_weight.shape != (H, 2):
            raise ValueError(
                f"the chain / entity terms need ids [G, N, 2] = {(G, N, 2)} (got {tuple(ids.shape)}) and code_weight [H, 2]")
        ids = _memo((ids,), "ids", lambda: ids.detach().to(
            torch.int32).transpose(1, 2).contiguous())         # [G, 2, N]
        code_weight = code_weight.float().contiguous()
    args = (q, k, v, n_valid, pos, w, ids,
            code_weight, float(scale), _mode(q.dtype))
    if torch.compiler.is_compiling():                   # (the opaque op of the compiled graph)
        return _attention_fwd(*args)[0]
    if not torch.is_grad_enabled() or not (q.requires_grad or k.requires_grad or v.requires_grad
                                           or (w is not None and w.requires_grad) or (code_weight is not None and code_weight.requires_grad)):
        # (inference: no autograd node, no dispatcher)
        return _fwd_impl(*args)[0]
    return _Attention.apply(*args)
