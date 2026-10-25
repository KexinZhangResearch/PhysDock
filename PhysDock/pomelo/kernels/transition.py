"""Triton kernels of Pomelo's TypedTransition (PhysDock.pomelo.primitives.transformers), forward and backward:

    0e      y = w2( silu(w1 x) * (w3 x) )                    (a SwiGLU of the 0e channels)
    k       y_k = w2_k( (w1_k x_k) * silu(w3_k x_0e) )       (0o, 1o, 1e: a hidden layer of the kind, scaled per channel by a gate of the 0e channels)

x_0e [M, C0], x_k [M, R, C] (R = 1 for 0o, 3 for the vectors: the component-major layout [..., 3, C] of Pomelo), w1_k [H_k, C], w3_k [H_k, C0] (the rows of
TypedTransition.w3 of the kind), w2_k [C, H_k]. The three components of a vector share the weights and the gate (the kind is kept: equivariant by construction).

Why kernels. torch (compiled) runs the layer as one matmul per kind for w1, one for w3, the activations, one matmul per kind for w2, and keeps the hidden layers
[M, R, H_k] for the backward; the backward is three more matmuls per kind and the elementwise passes between them. Here
  forward   one kernel per kind: a tile of rows, the hidden units chunk by chunk in registers (the gate, the R hidden layers, the product), multiplied by w2 and
            accumulated: the hidden activations never exist in memory;
  backward  one kernel per kind recomputes the hidden units from x (only x is saved), forms the gradients of the hidden pre-activations dU [M, R, H], dG [M, H]
            and the hidden layer H [M, R, H] (the operands of the weight gradients) and dx_k, the gate's part of dx_0e; the weight gradients
            dW1 = dU^T x, dW3 = dG^T x_0e, dW2 = dy^T H (contractions over all rows) are cuBLAS matmuls.
Hidden widths that are not multiples of the chunk (341 = round(8/3 128)) are masked.

Precision: as PhysDock's kernels (PhysDock.models.kernels._common): float16 / bfloat16 matmul inputs under autocast, TF32 / 3xTF32 for float32; the activations, the
products and the accumulators in float32 (the hidden layer is rounded once, as the input of the w2 product; torch rounds it to the autocast dtype after the w1 and
w3 products as well). The output is in the matmul dtype (as torch's linear under autocast).

The launch configurations are fixed (no autotuning), swept on an H20 at the shapes of Pomelo mini (scripts/diagnose/pomelo_kernel_speed.py).
"""
from typing import List, Tuple

import torch
import triton
import triton.language as tl

from PhysDock.models.kernels._common import compute_dtype, matmul_mode, mm, prep_weight


# ------------------------------------------------------------------------------------------------------------------------------------------- kernels
@triton.jit
def _load_comp(X, rows, pm, r, R: tl.constexpr, C: tl.constexpr):
    oc = tl.arange(0, C)
    return tl.load(X + (rows[:, None] * R + r) * C + oc[None, :], mask=pm[:, None], other=0.0).to(tl.float32)


@triton.jit
def _store_comp(Y, rows, pm, r, y, R: tl.constexpr, C: tl.constexpr):
    oc = tl.arange(0, C)
    tl.store(Y + (rows[:, None] * R + r) * C + oc[None, :], y.to(Y.dtype.element_ty), mask=pm[:, None])


@triton.jit
def _fwd_kernel(X, X0, W1, W3, W2, Y, M, C: tl.constexpr, C0: tl.constexpr, HID: tl.constexpr, R: tl.constexpr, SILU_U: tl.constexpr,
                HC: tl.constexpr, MODE: tl.constexpr, BLOCK_M: tl.constexpr):
    """SILU_U (the 0e kind): y = w2(silu(w1 x0) * w3 x0), X is X0; else y_r = w2((w1 x_r) * silu(w3 x0)) for the R components"""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    pm = rows < M
    oc, oc0, oh = tl.arange(0, C), tl.arange(0, C0), tl.arange(0, HC)
    x0 = _load_comp(X0, rows, pm, 0, 1, C0)
    if not SILU_U:
        x_0 = _load_comp(X, rows, pm, 0, R, C)
        if R == 3:
            x_1 = _load_comp(X, rows, pm, 1, R, C)
            x_2 = _load_comp(X, rows, pm, 2, R, C)
    acc_0 = tl.zeros([BLOCK_M, C], tl.float32)
    if R == 3:
        acc_1 = tl.zeros([BLOCK_M, C], tl.float32)
        acc_2 = tl.zeros([BLOCK_M, C], tl.float32)
    for h0 in tl.range(0, HID, HC):
        hm = (h0 + oh) < HID
        w1 = tl.load(W1 + (h0 + oh)[None, :] * C + oc[:, None], mask=hm[None, :], other=0.0)          # [C, HC]
        w3 = tl.load(W3 + (h0 + oh)[None, :] * C0 + oc0[:, None], mask=hm[None, :], other=0.0)        # [C0, HC]
        w2 = tl.load(W2 + oc[None, :] * HID + (h0 + oh)[:, None], mask=hm[:, None], other=0.0)        # [HC, C]
        g = mm(x0, w3, MODE)
        if SILU_U:
            u = mm(x0, w1, MODE)
            acc_0 += mm(u * tl.sigmoid(u) * g, w2, MODE)
        else:
            sg = g * tl.sigmoid(g)
            acc_0 += mm(mm(x_0, w1, MODE) * sg, w2, MODE)
            if R == 3:
                acc_1 += mm(mm(x_1, w1, MODE) * sg, w2, MODE)
                acc_2 += mm(mm(x_2, w1, MODE) * sg, w2, MODE)
    _store_comp(Y, rows, pm, 0, acc_0, R, C)
    if R == 3:
        _store_comp(Y, rows, pm, 1, acc_1, R, C)
        _store_comp(Y, rows, pm, 2, acc_2, R, C)


@triton.jit
def _bwd_comp(x_r, dy_r, w1n, w2, sg, MODE: tl.constexpr):
    """one component of a gated kind: (u, h, du, ds * u) with u = w1 x_r, h = u * silu(g), du = ds * silu(g), ds = dy_r w2"""
    u = mm(x_r, tl.trans(w1n), MODE)
    ds = mm(dy_r, w2, MODE)
    return u * sg, ds * sg, ds * u


@triton.jit
def _bwd_kernel(X, X0, DY, W1, W3, W2, DX, DX0, DU, DG, HH, M, C: tl.constexpr, C0: tl.constexpr, HID: tl.constexpr, R: tl.constexpr,
                SILU_U: tl.constexpr, HC: tl.constexpr, MODE: tl.constexpr, BLOCK_M: tl.constexpr):
    """writes dx of the kind (DX; SILU_U: the whole dx of 0e in DX0), the gate's part of dx_0e (DX0), and dU [M, R, HID], dG [M, HID], H [M, R, HID] (the operands of
    the weight gradients, in the matmul dtype)"""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    pm = rows < M
    oc, oc0, oh = tl.arange(0, C), tl.arange(0, C0), tl.arange(0, HC)
    cdt = DU.dtype.element_ty
    x0 = _load_comp(X0, rows, pm, 0, 1, C0)
    dy_0 = _load_comp(DY, rows, pm, 0, R, C)
    if not SILU_U:
        x_0 = _load_comp(X, rows, pm, 0, R, C)
        dx_0 = tl.zeros([BLOCK_M, C], tl.float32)
        if R == 3:
            x_1, x_2 = _load_comp(X, rows, pm, 1, R, C), _load_comp(X, rows, pm, 2, R, C)
            dy_1, dy_2 = _load_comp(DY, rows, pm, 1, R, C), _load_comp(DY, rows, pm, 2, R, C)
            dx_1 = tl.zeros([BLOCK_M, C], tl.float32)
            dx_2 = tl.zeros([BLOCK_M, C], tl.float32)
    dx0 = tl.zeros([BLOCK_M, C0], tl.float32)
    for h0 in tl.range(0, HID, HC):
        hm = (h0 + oh) < HID
        st = pm[:, None] & hm[None, :]
        w1n = tl.load(W1 + (h0 + oh)[:, None] * C + oc[None, :], mask=hm[:, None], other=0.0)         # [HC, C]
        w3n = tl.load(W3 + (h0 + oh)[:, None] * C0 + oc0[None, :], mask=hm[:, None], other=0.0)       # [HC, C0]
        w2 = tl.load(W2 + oc[:, None] * HID + (h0 + oh)[None, :], mask=hm[None, :], other=0.0)        # [C, HC]
        g = mm(x0, tl.trans(w3n), MODE)
        if SILU_U:
            u = mm(x0, tl.trans(w1n), MODE)
            su = tl.sigmoid(u)
            a = u * su
            ds = mm(dy_0, w2, MODE)
            du = ds * g * su * (1.0 + u * (1.0 - su))
            dg = ds * a
            dx0 += mm(du, w1n, MODE)
            tl.store(DU + rows[:, None] * HID + (h0 + oh)[None, :], du.to(cdt), mask=st)
            tl.store(HH + rows[:, None] * HID + (h0 + oh)[None, :], (a * g).to(cdt), mask=st)
        else:
            sgm = tl.sigmoid(g)
            sg = g * sgm
            h_0, du_0, dgu = _bwd_comp(x_0, dy_0, w1n, w2, sg, MODE)
            dx_0 += mm(du_0, w1n, MODE)
            tl.store(DU + (rows[:, None] * R) * HID + (h0 + oh)[None, :], du_0.to(cdt), mask=st)
            tl.store(HH + (rows[:, None] * R) * HID + (h0 + oh)[None, :], h_0.to(cdt), mask=st)
            if R == 3:
                h_1, du_1, dgu_1 = _bwd_comp(x_1, dy_1, w1n, w2, sg, MODE)
                h_2, du_2, dgu_2 = _bwd_comp(x_2, dy_2, w1n, w2, sg, MODE)
                dgu += dgu_1 + dgu_2
                dx_1 += mm(du_1, w1n, MODE)
                dx_2 += mm(du_2, w1n, MODE)
                tl.store(DU + (rows[:, None] * R + 1) * HID + (h0 + oh)[None, :], du_1.to(cdt), mask=st)
                tl.store(DU + (rows[:, None] * R + 2) * HID + (h0 + oh)[None, :], du_2.to(cdt), mask=st)
                tl.store(HH + (rows[:, None] * R + 1) * HID + (h0 + oh)[None, :], h_1.to(cdt), mask=st)
                tl.store(HH + (rows[:, None] * R + 2) * HID + (h0 + oh)[None, :], h_2.to(cdt), mask=st)
            dg = dgu * sgm * (1.0 + g * (1.0 - sgm))
        dx0 += mm(dg, w3n, MODE)
        tl.store(DG + rows[:, None] * HID + (h0 + oh)[None, :], dg.to(cdt), mask=st)
    _store_comp(DX0, rows, pm, 0, dx0, 1, C0)
    if not SILU_U:
        _store_comp(DX, rows, pm, 0, dx_0, R, C)
        if R == 3:
            _store_comp(DX, rows, pm, 1, dx_1, R, C)
            _store_comp(DX, rows, pm, 2, dx_2, R, C)


# ------------------------------------------------------------------------------------------------------------------------------------------- launch
def _config(c: int, c0: int, r: int, half: bool, backward: bool):
    """(BLOCK_M, HC, warps, stages), fixed (see the module docstring)"""
    key = (c, c0, r, half, backward)
    if key in CONFIG_OVERRIDE:
        return CONFIG_OVERRIDE[key]
    if c0 >= 512 or c >= 512:                   # the three weight tiles of a chunk in shared memory: 512 x HC each
        return (16, 32, 4, 1) if half else (16, 16, 4, 1)
    if backward:
        return (32, 32, 4, 2) if r == 3 else (32, 64, 4, 2)
    return (64, 32, 4, 2) if r == 3 else (64, 64, 4, 2)


CONFIG_OVERRIDE = {}        # {(C, C0, R, half, backward): (BLOCK_M, HC, warps, stages)}: the sweeps (scripts/diagnose)


def _rows(x: torch.Tensor, r: int):
    """x [..., C] (r = 1) or [..., 3, C] -> contiguous, M rows"""
    x = x.contiguous()
    return x, x.numel() // (x.shape[-1] * r)


@torch.library.custom_op("pomelo::typed_transition_fwd", mutates_args=())
def _transition_fwd(xs: List[torch.Tensor], rs: List[int], w1s: List[torch.Tensor], w3s: List[torch.Tensor], w2s: List[torch.Tensor], mode: int) -> List[torch.Tensor]:
    """xs: [x_0e, x_k ...], rs: their component counts (1, 1, 3, 3), w1s / w3s / w2s per kind -> the outputs per kind (the matmul dtype)"""
    x0, M = _rows(xs[0], 1)
    cdt = compute_dtype(mode)
    outs = []
    for i, (x, r, w1, w3, w2) in enumerate(zip(xs, rs, w1s, w3s, w2s)):
        x, _ = _rows(x, r)
        c, hid = x.shape[-1], w1.shape[0]
        y = torch.empty(x.shape, device=x.device, dtype=cdt)
        bm, hc, warps, stages = _config(c, x0.shape[-1], r, cdt != torch.float32, False)
        _fwd_kernel[(triton.cdiv(M, bm),)](x, x0, prep_weight(w1, mode), prep_weight(w3, mode), prep_weight(w2, mode), y, M, C=c, C0=x0.shape[-1], HID=hid,
                                           R=r, SILU_U=i == 0, HC=hc, MODE=mode, BLOCK_M=bm, num_warps=warps, num_stages=stages)
        outs.append(y)
    return outs


@_transition_fwd.register_fake
def _(xs, rs, w1s, w3s, w2s, mode):
    cdt = compute_dtype(mode)
    return [x.new_empty(x.shape, dtype=cdt) for x in xs]


@torch.library.custom_op("pomelo::typed_transition_bwd", mutates_args=())
def _transition_bwd(dys: List[torch.Tensor], xs: List[torch.Tensor], rs: List[int], w1s: List[torch.Tensor], w3s: List[torch.Tensor], w2s: List[torch.Tensor],
                    mode: int) -> List[torch.Tensor]:
    """-> [dx per kind] + [dw1 per kind] + [dw3 per kind] + [dw2 per kind] (float32)"""
    x0, M = _rows(xs[0], 1)
    x0 = x0.reshape(M, -1)
    cdt = compute_dtype(mode)
    c0 = x0.shape[-1]
    dxs, dw1s, dw3s, dw2s = [], [], [], []
    dx0_total = None
    for i, (x, dy, r, w1, w3, w2) in enumerate(zip(xs, dys, rs, w1s, w3s, w2s)):
        x, _ = _rows(x, r)
        dy, _ = _rows(dy, r)
        c, hid = x.shape[-1], w1.shape[0]
        dx = torch.empty(x.shape, device=x.device, dtype=torch.float32) if i else None
        dx0 = torch.empty(M, c0, device=x.device, dtype=torch.float32)
        du = torch.empty(M * r, hid, device=x.device, dtype=cdt)
        dg = torch.empty(M, hid, device=x.device, dtype=cdt)
        hh = torch.empty(M * r, hid, device=x.device, dtype=cdt)
        bm, hc, warps, stages = _config(c, c0, r, cdt != torch.float32, True)
        _bwd_kernel[(triton.cdiv(M, bm),)](x, x0, dy, prep_weight(w1, mode), prep_weight(w3, mode), prep_weight(w2, mode), dx if dx is not None else dx0, dx0,
                                           du, dg, hh, M, C=c, C0=c0, HID=hid, R=r, SILU_U=i == 0, HC=hc, MODE=mode, BLOCK_M=bm,
                                           num_warps=warps, num_stages=stages)
        dx0_total = dx0 if dx0_total is None else dx0_total + dx0
        xc = x.reshape(M * r, c).to(cdt)
        dw1s.append((du.t() @ xc).float())                                         # [HID, C]: over all rows and components (cuBLAS)
        dw3s.append((dg.t() @ x0.to(cdt)).float())                                 # [HID, C0]
        dw2s.append((dy.reshape(M * r, c).to(cdt).t() @ hh).float())              # [C, HID]
        dxs.append(dx)
    dxs[0] = dx0_total.reshape(xs[0].shape)
    return [d if d is not None else dxs[0] for d in dxs] + dw1s + dw3s + dw2s


@_transition_bwd.register_fake
def _(dys, xs, rs, w1s, w3s, w2s, mode):
    f32 = torch.float32
    return [x.new_empty(x.shape, dtype=f32) for x in xs] + [w.new_empty(w.shape, dtype=f32) for w in w1s] + \
        [w.new_empty(w.shape, dtype=f32) for w in w3s] + [w.new_empty(w.shape, dtype=f32) for w in w2s]


def _setup_context(ctx, inputs, output):
    xs, rs, w1s, w3s, w2s, mode = inputs
    ctx.save_for_backward(*xs, *w1s, *w3s, *w2s)
    ctx.n, ctx.rs, ctx.mode = len(xs), rs, mode
    ctx.dtypes = [x.dtype for x in xs]


def _backward(ctx, dys):
    n = ctx.n
    saved = ctx.saved_tensors
    xs, w1s, w3s, w2s = saved[:n], saved[n:2 * n], saved[2 * n:3 * n], saved[3 * n:4 * n]
    g = _transition_bwd(list(dys), list(xs), ctx.rs, list(w1s), list(w3s), list(w2s), ctx.mode)
    dx = [d.to(dt) for d, dt in zip(g[:n], ctx.dtypes)]
    return dx, None, [d.to(w.dtype) for d, w in zip(g[n:2 * n], w1s)], [d.to(w.dtype) for d, w in zip(g[2 * n:3 * n], w3s)], \
        [d.to(w.dtype) for d, w in zip(g[3 * n:], w2s)], None


_transition_fwd.register_autograd(_backward, setup_context=_setup_context)


def typed_transition(x: dict, kinds: List[str], w1: dict, w3: torch.Tensor, hidden: List[int], w2: dict) -> dict:
    """TypedTransition.forward on a normalised feature set: x {kind: [..., C] / [..., 3, C]} with "0e" first in kinds, w1 / w2 {kind: weight}, w3 [sum hidden, C0]
    (the rows of every kind, in the order of kinds) -> {kind: update} (the matmul dtype)"""
    rs = [3 if k in ("1o", "1e") else 1 for k in kinds]
    w3s = list(w3.split(hidden, 0))
    outs = _transition_fwd([x[k] for k in kinds], rs, [w1[k] for k in kinds], w3s, [w2[k] for k in kinds], matmul_mode())
    return dict(zip(kinds, outs))
