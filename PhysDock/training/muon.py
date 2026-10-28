"""Muon for the weight matrices, AdamW for everything else, in one torch optimizer (Lightning's automatic optimisation takes one).

Muon (Jordan et al. 2024; the scaling of Liu et al. 2025, "Muon is Scalable for LLM Training"): for a weight matrix W [m, n] with gradient G

    M <- mu M + G                                  momentum (Nesterov: U = G + mu M, else U = M)
    O = NS5(U)                                     U orthogonalised: U = A S B^T -> ~ A B^T, 5 quintic Newton-Schulz iterations
    W <- W (1 - lr wd) - lr * 0.2 sqrt(max(m, n)) * O

The factor 0.2 sqrt(max(m, n)) is the conversion of the learning rate: an orthogonalised m x n update has RMS 1 / sqrt(max(m, n)), so the factor brings its
RMS to 0.2, the RMS of a typical AdamW update; Muon then uses the learning rate and the weight decay of AdamW unchanged (one lr for both groups, the same
schedule). AdamW is the plain one (torch.optim.AdamW, decoupled weight decay, bias correction).

The matrices of one shape are orthogonalised together (a batched matmul per Newton-Schulz step): a network with ~650 matrices but few distinct shapes.
"""
from collections import defaultdict
from typing import Iterable

import torch

NS_COEFFS = (3.4445, -4.7750, 2.0315)      # the quintic of Jordan et al.: fast convergence of the singular values to ~1 (to within ~0.7 - 1.2)


@torch.no_grad()
def newton_schulz(g: torch.Tensor, steps: int = 5, dtype=torch.bfloat16, eps: float = 1e-7) -> torch.Tensor:
    """g [..., m, n] -> ~ the orthogonal factor of g (the same shape and dtype as g): every matrix divided by its Frobenius norm, then `steps` iterations
    X <- a X + (b A + c A^2) X with A = X X^T (on the smaller side: transposed when m > n), in `dtype`"""
    a, b, c = NS_COEFFS
    x = g.to(dtype)
    x = x / (x.flatten(-2).norm(dim=-1)[..., None, None] + eps)
    tall = g.shape[-2] > g.shape[-1]
    if tall:
        x = x.transpose(-1, -2)
    for _ in range(steps):
        A = x @ x.transpose(-1, -2)
        B = b * A + c * (A @ A)
        x = a * x + B @ x
    if tall:
        x = x.transpose(-1, -2)
    return x.to(g.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """param groups with "muon": True (2D weight matrices) get Muon, the others AdamW; every group has lr and weight_decay (one lr for both, see the module
    docstring).

    Args:
        params: param groups (dicts with "params", "muon", optionally "weight_decay")
        lr: learning rate of both
        betas, eps: AdamW
        weight_decay: default decoupled weight decay
        momentum, nesterov: Muon momentum
        ns_steps: Newton-Schulz iterations
        update_scale: RMS of a Muon update relative to lr (0.2: that of AdamW; the update is scaled by update_scale * sqrt(max(m, n)))
        ns_dtype: dtype of the Newton-Schulz iterations
    """

    def __init__(self, params: Iterable, lr: float, betas=(0.9, 0.95), eps: float = 1e-8, weight_decay: float = 0.0, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5, update_scale: float = 0.2, ns_dtype=torch.bfloat16) -> None:
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        update_scale=update_scale, muon=False)
        super().__init__(params, defaults)
        self.ns_dtype = ns_dtype
        for group in self.param_groups:
            if group["muon"]:
                bad = [tuple(p.shape) for p in group["params"] if p.ndim != 2]
                if bad:
                    raise ValueError(f"Muon groups take 2D weight matrices only, got shapes {bad[:3]}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["muon"]:
                self._muon(group)
            else:
                self._adamw(group)
        return loss

    def _muon(self, group) -> None:
        lr, wd, mu = group["lr"], group["weight_decay"], group["momentum"]
        by_shape = defaultdict(list)
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            by_shape[tuple(p.shape)].append(p)
        for (m, n), ps in by_shape.items():
            grads = [p.grad for p in ps]
            bufs = [self.state[p]["momentum_buffer"] for p in ps]
            torch._foreach_mul_(bufs, mu)
            torch._foreach_add_(bufs, grads)
            upd = torch._foreach_add(grads, bufs, alpha=mu) if group["nesterov"] else bufs
            o = newton_schulz(torch.stack(upd), group["ns_steps"], self.ns_dtype)
            scale = group["update_scale"] * max(m, n) ** 0.5
            if wd:
                torch._foreach_mul_(ps, 1 - lr * wd)
            torch._foreach_add_(ps, list(o.unbind(0)), alpha=-lr * scale)

    def _adamw(self, group) -> None:
        lr, wd, (b1, b2), eps = group["lr"], group["weight_decay"], group["betas"], group["eps"]
        ps, grads, ms, vs, steps = [], [], [], [], []
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "exp_avg" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            state["step"] += 1
            ps.append(p); grads.append(p.grad); ms.append(state["exp_avg"]); vs.append(state["exp_avg_sq"]); steps.append(state["step"])
        if not ps:
            return
        if wd:
            torch._foreach_mul_(ps, 1 - lr * wd)
        torch._foreach_lerp_(ms, grads, 1 - b1)
        torch._foreach_mul_(vs, b2)
        torch._foreach_addcmul_(vs, grads, grads, value=1 - b2)
        by_step = defaultdict(list)                                    # (every tensor has the same step count in practice: one foreach update)
        for i, t in enumerate(steps):
            by_step[t].append(i)
        for t, idx in by_step.items():
            bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
            denom = torch._foreach_sqrt([vs[i] for i in idx])
            torch._foreach_div_(denom, bc2 ** 0.5)
            torch._foreach_add_(denom, eps)
            torch._foreach_addcdiv_([ps[i] for i in idx], [ms[i] for i in idx], denom, value=-lr / bc1)


def split_parameters(model: torch.nn.Module, weight_decay: float, adamw_names=None):
    """the param groups of MuonAdamW: the 2D weight matrices -> Muon (weight decay), unless adamw_names(name) says AdamW (input projections from raw
    features, output heads, tiny matrices); the other matrices -> AdamW with weight decay; vectors (biases, norm scales) -> AdamW without"""
    muon, adam_decay, adam_plain = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2:
            adam_plain.append(p)
        elif p.ndim == 2 and not (adamw_names is not None and adamw_names(name, p)):
            muon.append(p)
        else:
            adam_decay.append(p)
    return [{"params": muon, "muon": True, "weight_decay": weight_decay},
            {"params": adam_decay, "muon": False, "weight_decay": weight_decay},
            {"params": adam_plain, "muon": False, "weight_decay": 0.0}]
