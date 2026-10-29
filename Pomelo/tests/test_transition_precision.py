"""EquivariantTransition against the expression it replaces, on the shapes of the decoder.

The transition splits its 0e projection into the five column ranges before promoting every range to float32, instead of promoting the whole projection and
splitting the float32 copy: the same arithmetic on the same values in the same order (f32 only converts), so the outputs and the gradients have to equal those
of the original expressions bit for bit. The block passes [S, N, ...] (not the flat [M, ...] of the isolated module), both are covered.

Every change of the transition has to leave this file green.
"""
import copy

import pytest
import torch
import torch.nn.functional as F

from Pomelo.models.primitives.layers import EquivariantTransition, f32, gate

cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA GPU")

# the channels of the stream of every scale (the base config) and its hidden width (8/3 of them, multiples of 16)
MULT = [{"0e": 96, "0o": 16, "1o": 32, "1e": 16}, {"0e": 192, "0o": 32,
                                                   "1o": 64, "1e": 32}, {"0e": 384, "0o": 64, "1o": 128, "1e": 64}]
HIDDEN = [(256, 48, 80, 48), (512, 80, 176, 80), (1024, 176, 336, 176)]
M = 4096
KINDS = ("0e", "0o", "1o", "1e")


def rel(a, b) -> float:
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-30))


def transition_reference(module, x0e, x0o, x1o, x1e):
    """EquivariantTransition.forward as written before the split: f32 of the whole 0e projection, then the split"""
    u0e, u0o, u1o, u1e = module.linear_up(x0e, x0o, x1o, x1e)
    u0e, g0e, g0o, g1o, g1e = f32(u0e).split(
        [module.h0e, module.h0e, module.h0o, module.h1o, module.h1e], -1)
    return module.linear_down(gate(F.silu(u0e), g0e), gate(f32(u0o), F.silu(g0o)), gate(f32(u1o), F.silu(g1o)),
                              gate(f32(u1e), F.silu(g1e)))


@cuda
@pytest.mark.parametrize("lead", [(M,), (16, 256)])
@pytest.mark.parametrize("scale", range(3))
def test_transition_exact(scale, lead):
    """the split-first hidden layer against the original expressions: the same tensors, bit for bit (the block passes [S, N, ...])"""
    torch.manual_seed(0)
    module = EquivariantTransition(MULT[scale]).cuda()
    # the same weights, the gradient of every parameter of the two paths separately
    ref = copy.deepcopy(module).cuda()
    h = (module.h0e, module.h0o, module.h1o, module.h1e)
    assert tuple(int(x)
                 for x in h) == HIDDEN[scale], f"the hidden widths changed: {h}"
    g = torch.Generator(device="cuda").manual_seed(1)
    x = [torch.randn(*lead, MULT[scale][k], device="cuda", dtype=torch.float16, generator=g) * 0.2 for k in KINDS[:2]] + \
        [torch.randn(*lead, 3, MULT[scale][k], device="cuda",
                     dtype=torch.float16, generator=g) * 0.2 for k in KINDS[2:]]
    a = [t.clone().requires_grad_(True) for t in x]
    b = [t.detach().clone().requires_grad_(True) for t in x]
    with torch.autocast("cuda", dtype=torch.float16):
        out, want = module(*a), transition_reference(ref, *b)
    for kind, (o, w) in enumerate(zip(out, want)):
        assert o.dtype == w.dtype and torch.equal(
            o, w), f"kind {kind}: {rel(o, w):.1e}"
    grad = [torch.randn_like(o) for o in out]
    sum(o.float().mul(g.float()).sum() for o, g in zip(out, grad)).backward()
    sum(o.float().mul(g.float()).sum() for o, g in zip(want, grad)).backward()
    for i, (u, v) in enumerate(zip(a, b)):
        assert torch.equal(
            u.grad, v.grad), f"gradient {i}: {rel(u.grad, v.grad):.1e}"
    for (n, p), (n2, q) in zip(module.named_parameters(), ref.named_parameters()):
        assert n == n2 and torch.equal(
            p.grad, q.grad), f"{n}: {rel(p.grad, q.grad):.1e}"
