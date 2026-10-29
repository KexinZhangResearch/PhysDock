"""Pomelo's Triton attention (Pomelo.models.kernels.attention) against the same arithmetic in torch, on the shapes of the decoder:

  precision   float16 / bfloat16 / float32: the output and the five gradients against torch (float32 scores and softmax, p cast for the p . v product, exactly the
              arithmetic of the kernel); the error is per row, max |a - b| over the channels of the row / max |b| over the row, because a softmax whose two top
              scores are within a rounding step is discontinuous: a whole tensor max would only report those rows, for the kernel and for torch alike
  dispatch    the three paths of pomelo_attention (the plain autograd node, the torch.library custom op, no grad) and torch.compile: the same results
  padding     the rows past n_valid: zero output, zero gradients

tolerances: measured at the three shapes below on an H20 (float16 1e-3 output, 9e-3 gradients; bfloat16 9e-3 / 3e-2; float32 6e-6), a factor 2 to 16 of margin.
Every change of a kernel, of a launch configuration or of the dispatch has to leave this file green.
"""
import pytest
import torch

from Pomelo.models.kernels import attention as att

cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA GPU")

# the conformers, the fragments and the atoms of the decoder (192 x N x 64 in all)
SHAPES = [(256, 16), (1024, 8), (2048, 4)]
TOL = {torch.float16: 2e-2, torch.bfloat16: 5e-2, torch.float32: 1e-4}
SCALE = 0.125
PAD = 37


def setup(N, H, dtype, batch=2, seed=0):
    """q, k, v [B, H, N, 64], pos [B, N, 3], w [B, H], ids [1, N, 2] (two chains, two entities), cw [H, 2], n_valid [1]: everything requiring grad"""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = (torch.randn(batch, H, N, 64, device="cuda",
               dtype=dtype, generator=g) * 0.5 for _ in range(3))
    pos = torch.randn(batch, N, 3, device="cuda", generator=g) * 4
    w = torch.rand(batch, H, device="cuda", generator=g) * 0.05
    ids = torch.zeros(1, N, 2, device="cuda", dtype=torch.int32)
    ids[0, N // 2:, 0] = 1
    ids[0, N // 3:, 1] = 1
    cw = torch.randn(H, 2, device="cuda", generator=g) * 0.25
    n_valid = torch.tensor([N - PAD], device="cuda", dtype=torch.int32)
    for t in (q, k, v, w, cw):
        t.requires_grad_(True)
    return q, k, v, pos, w, ids, cw, n_valid


def torch_reference(q, k, v, pos, w, ids, cw, n, accum):
    """the same attention in torch: float32 (or float64) scores, softmax of the real block, p cast to the dtype of q for the p . v product"""
    s = SCALE * (q.to(accum) @ k.to(accum).transpose(-1, -2))
    d = (pos.to(accum)[:, :, None, :] -
         pos.to(accum)[:, None, :, :]).pow(2).sum(-1)
    s = s - w.to(accum)[:, :, None, None] * d.unsqueeze(1)
    eqc = (ids[0, :, 0][:, None] == ids[0, :, 0][None, :]).to(accum)
    eqe = (ids[0, :, 1][:, None] == ids[0, :, 1][None, :]).to(accum)
    s = s + cw.to(accum)[:, 0, None, None] * eqc + \
        cw.to(accum)[:, 1, None, None] * eqe
    p = torch.softmax(s[..., :n, :n], -1)
    va = v.to(accum)[..., :n, :]
    if accum is not torch.float64:
        p, va = p.to(q.dtype), va.to(q.dtype)
    return (p @ va).to(accum)


def row_err(a, b):
    """per row (the last dimension is the channels): max |a - b| / max |b|; the rows without signal in b are skipped"""
    a, b = a.float().reshape(-1, a.shape[-1]
                             ), b.float().reshape(-1, b.shape[-1])
    den = b.abs().amax(-1)
    keep = den > 0.05 * den.max()
    return float(((a - b).abs().amax(-1)[keep] / den[keep]).max())


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("N,H", SHAPES)
def test_matches_torch(dtype, N, H):
    q, k, v, pos, w, ids, cw, n_valid = setup(N, H, dtype)
    out = att.pomelo_attention(q, k, v, n_valid, SCALE, pos, w, ids, cw)
    do = torch.randn_like(out)
    grads = torch.autograd.grad(out, [q, k, v, w, cw], do)
    n = int(n_valid[0])
    qr, kr, vr = (x.detach().requires_grad_(True) for x in (q, k, v))
    wr, cwr = w.detach().requires_grad_(True), cw.detach().requires_grad_(True)
    ref = torch_reference(qr, kr, vr, pos, wr, ids, cwr, n, torch.float32)
    ref_grads = torch.autograd.grad(
        ref, [qr, kr, vr, wr, cwr], do.float()[:, :, :n])
    rows = [("out", out.detach()[:, :, :n], ref), ("dq", grads[0], ref_grads[0]), ("dk", grads[1], ref_grads[1]),
            ("dv", grads[2], ref_grads[2]), ("dw", grads[3].unsqueeze(0), ref_grads[3].unsqueeze(0)), ("dcw", grads[4].unsqueeze(0), ref_grads[4].unsqueeze(0))]
    worst = {}
    for name, a, b in rows:
        a, b = a[..., :n, :] if a.dim() == 4 else a, b[..., :n,
                                                       :] if b.dim() == 4 else b
        worst[name] = row_err(a, b)
        assert worst[name] < TOL[dtype], (dtype, N, H, name, worst[name])
    print(f"{str(dtype).split('.')[-1]:<9} N={N:<5} H={H:<3} " +
          "  ".join(f"{k} {v:.0e}" for k, v in worst.items()), flush=True)


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_against_float64(dtype):
    """float32 scores against an exact float64 reference, away from the rows where the softmax is discontinuous (the two top scores within 1e-2 of each other):
    float16 compares only to its own dtype (the input rounding alone is 1e-3)"""
    N, H = 512, 4
    q, k, v, pos, w, ids, cw, n_valid = setup(N, H, dtype, batch=1)
    n = int(n_valid[0])
    out = att.pomelo_attention(q, k, v, n_valid, SCALE, pos, w, ids, cw)
    exact = torch_reference(q.detach(), k.detach(), v.detach(
    ), pos, w.detach(), ids, cw.detach(), n, torch.float64)
    s = SCALE * (q.detach().double() @ k.detach().double().transpose(-1, -2))
    d = (pos.double()[:, :, None, :] - pos.double()
         [:, None, :, :]).pow(2).sum(-1)
    s = s - w.detach().double()[:, :, None, None] * d.unsqueeze(1)
    s = s + cw.detach().double()[:, 0, None, None] * \
        (ids[0, :, 0][:, None] == ids[0, :, 0][None, :]).double()
    s = s + cw.detach().double()[:, 1, None, None] * \
        (ids[0, :, 1][:, None] == ids[0, :, 1][None, :]).double()
    top = s[..., :n, :n].topk(2, dim=-1).values
    # the well conditioned rows
    ok = (top[..., 0] - top[..., 1]) > 1e-2
    a, b = out.detach().float()[..., :n, :], exact.float()
    den = b.abs().amax(-1)
    err = ((a - b).abs().amax(-1) / den)[ok & (den > 0.05 * den.max())]
    tol = 1e-5 if dtype == torch.float32 else 5e-3
    assert float(err.max()) < tol, (dtype, float(err.max()))


@cuda
def test_dispatch_paths():
    """the plain autograd node (eager), the torch.library custom op and torch.compile: the same output and the same gradients"""
    N, H, dtype = 128, 4, torch.float16
    q, k, v, pos, w, ids, cw, n_valid = setup(N, H, dtype)
    # the layouts the kernels read: ids [G, 2, N], pos [B, 3, N] (see pomelo_attention)
    tids = ids.transpose(1, 2).contiguous()
    tpos = pos.detach().float().permute(0, 2, 1).contiguous()
    args = (q, k, v, n_valid, tpos, w, tids, cw, SCALE, att._mode(dtype))
    do = None
    results = {}
    for name in ("eager", "op"):
        for t in (q, k, v, w, cw):
            t.grad = None
        if name == "eager":
            out = att.pomelo_attention(
                q, k, v, n_valid, SCALE, pos, w, ids, cw)
        else:
            out = att._attention_fwd(*args)[0]
        do = torch.randn_like(out) if do is None else do
        grads = torch.autograd.grad(
            out, [q, k, v, w, cw], do, retain_graph=False)
        results[name] = (out.detach(), [g.detach() for g in grads])
    for t in (q, k, v, w, cw):
        t.grad = None
    compiled = torch.compile(lambda: att.pomelo_attention(
        q, k, v, n_valid, SCALE, pos, w, ids, cw), fullgraph=False, dynamic=False)
    out_c = compiled()
    grads_c = torch.autograd.grad(out_c, [q, k, v, w, cw], do)
    results["compile"] = (out_c.detach(), [g.detach() for g in grads_c])
    with torch.no_grad():
        results["no grad"] = (att.pomelo_attention(q.detach(), k.detach(
        ), v.detach(), n_valid, SCALE, pos, w.detach(), ids, cw.detach()), [])
    o0, g0 = results["eager"]
    for name, (o, g) in results.items():
        assert torch.equal(o, o0) or row_err(o, o0) < 1e-6, name
        for a, b in zip(g, g0):
            assert torch.equal(a, b) or row_err(a, b) < 1e-6, name


@cuda
def test_padding_is_zero():
    """the rows past n_valid: the output and the gradient of q are exactly zero"""
    N, H, dtype = 320, 4, torch.float16
    q, k, v, pos, w, ids, cw, n_valid = setup(N, H, dtype)
    n = int(n_valid[0])
    out = att.pomelo_attention(q, k, v, n_valid, SCALE, pos, w, ids, cw)
    dq, dk, dv = torch.autograd.grad(out, [q, k, v], torch.randn_like(out))
    assert float(out.detach()[..., n:, :].abs().max()) == 0.0
    assert float(dq[..., n:, :].abs().max()) == 0.0
    assert float(dk[..., n:, :].abs().max()) == 0.0
    assert float(dv[..., n:, :].abs().max()) == 0.0
