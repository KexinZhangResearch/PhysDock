"""Muon for the weight matrices, AdamW for everything else, in one torch optimizer (Lightning's automatic optimisation takes one).

Muon (Jordan et al. 2024; the scaling of Liu et al. 2025, "Muon is Scalable for LLM Training"): for a weight matrix W [m, n] with gradient G

    M <- mu M + G                                  momentum (Nesterov: U = G + mu M, else U = M)
    O = NS5(U)                                     U orthogonalised: U = A S B^T -> ~ A B^T, 5 quintic Newton-Schulz iterations
    W <- W (1 - lr wd) - lr * 0.2 sqrt(max(m, n)) * O

The factor 0.2 sqrt(max(m, n)) is the conversion of the learning rate: an orthogonalised m x n update has RMS 1 / sqrt(max(m, n)), so the factor brings its
RMS to 0.2, the RMS of a typical AdamW update; Muon then uses the learning rate and the weight decay of AdamW unchanged (one lr for both groups, the same
schedule). AdamW is the plain one (torch.optim.AdamW, decoupled weight decay, bias correction).

The matrices of one shape are orthogonalised together (a batched matmul per Newton-Schulz step): Pomelo has ~600 matrices of 59 shapes.

graph=True (CUDA): the update is one CUDA graph (~2000 small kernels launched from Python otherwise: 36 ms per step, 13 ms of them on the GPU). The gradients
are copied into static buffers first (one multi-tensor copy); the learning rate, the weight-decay factors and the AdamW bias corrections are device scalars
written before every replay; the parameters and the state stay where they are (the graph is rebuilt when the parameters with gradients change or a state
is loaded).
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
        graph: the update as one CUDA graph (see the module docstring)
    """

    def __init__(self, params: Iterable, lr: float, betas=(0.9, 0.95), eps: float = 1e-8, weight_decay: float = 0.0, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5, update_scale: float = 0.2, ns_dtype=torch.bfloat16, graph: bool = False) -> None:
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        update_scale=update_scale, muon=False)
        super().__init__(params, defaults)
        self.ns_dtype = ns_dtype
        self.graph = graph
        self._graph = None
        self._key = None
        for group in self.param_groups:
            if group["muon"]:
                bad = [tuple(p.shape) for p in group["params"] if p.ndim != 2]
                if bad:
                    raise ValueError(f"Muon groups take 2D weight matrices only, got shapes {bad[:3]}")

    def load_state_dict(self, state_dict) -> None:
        super().load_state_dict(state_dict)
        self._graph = None                                             # the state tensors are new: capture again

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        params = [p for group in self.param_groups for p in group["params"] if p.grad is not None]
        if self.graph and params and params[0].is_cuda:
            self._graph_step(params)
            return loss
        for group in self.param_groups:
            if group["muon"]:
                self._muon(group)
            else:
                self._adamw(group)
        return loss

    # ------------------------------------------------------------------ the CUDA graph of the update
    def _init_state(self, group) -> None:
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if group["muon"]:
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            elif "exp_avg" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

    def _build(self, params) -> None:
        """the static gradients, the device scalars and the graph; the first update runs while warming up (on a side stream)"""
        dev = params[0].device
        for group in self.param_groups:
            self._init_state(group)
        self._grads = {p: torch.empty_like(p) for p in params}
        self._scalars = [{"neg_lr": torch.zeros((), device=dev), "decay": torch.ones((), device=dev), "bc2_sqrt": torch.ones((), device=dev),
                          "neg_lr_bc1": torch.zeros((), device=dev)} for _ in self.param_groups]
        self._write_scalars()
        torch._foreach_copy_([self._grads[p] for p in params], [p.grad for p in params])
        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            self._static_update()                                      # the update of this step (and the warm-up of the kernels)
        torch.cuda.current_stream(dev).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._static_update()                                      # recorded only, not run
        self._graph = graph
        self._key = tuple(id(p) for p in params)

    def _write_scalars(self) -> None:
        """the host-side values of this step into the device scalars (the AdamW step counted here)"""
        for group, sc in zip(self.param_groups, self._scalars):
            lr = group["lr"]
            sc["neg_lr"].fill_(-lr)
            sc["decay"].fill_(1 - lr * group["weight_decay"])
            if group["muon"]:
                continue
            steps = set()
            for p in group["params"]:
                if p.grad is not None:
                    self.state[p]["step"] += 1
                    steps.add(self.state[p]["step"])
            if len(steps) > 1:
                raise RuntimeError("graph=True needs one step count for all the AdamW parameters of a group")
            if steps:
                t = steps.pop()
                b1, b2 = group["betas"]
                sc["bc2_sqrt"].fill_((1 - b2 ** t) ** 0.5)
                sc["neg_lr_bc1"].fill_(-lr / (1 - b1 ** t))

    def _graph_step(self, params) -> None:
        if self._graph is None or self._key != tuple(id(p) for p in params):
            self._build(params)
            return
        self._write_scalars()
        torch._foreach_copy_([self._grads[p] for p in params], [p.grad for p in params])
        self._graph.replay()

    def _static_update(self) -> None:
        """the update from the static gradients and the device scalars (the same arithmetic as _muon / _adamw)"""
        for group, sc in zip(self.param_groups, self._scalars):
            ps = [p for p in group["params"] if p in self._grads]
            if not ps:
                continue
            if group["weight_decay"]:
                torch._foreach_mul_(ps, sc["decay"])
            if group["muon"]:
                mu = group["momentum"]
                by_shape = defaultdict(list)
                for p in ps:
                    by_shape[tuple(p.shape)].append(p)
                for (m, n), shape_ps in by_shape.items():
                    grads = [self._grads[p] for p in shape_ps]
                    bufs = [self.state[p]["momentum_buffer"] for p in shape_ps]
                    torch._foreach_mul_(bufs, mu)
                    torch._foreach_add_(bufs, grads)
                    upd = torch._foreach_add(grads, bufs, alpha=mu) if group["nesterov"] else bufs
                    o = list(newton_schulz(torch.stack(upd), group["ns_steps"], self.ns_dtype).unbind(0))
                    torch._foreach_mul_(o, sc["neg_lr"])
                    torch._foreach_add_(shape_ps, o, alpha=group["update_scale"] * max(m, n) ** 0.5)
            else:
                b1, b2 = group["betas"]
                grads = [self._grads[p] for p in ps]
                ms = [self.state[p]["exp_avg"] for p in ps]
                vs = [self.state[p]["exp_avg_sq"] for p in ps]
                torch._foreach_lerp_(ms, grads, 1 - b1)
                torch._foreach_mul_(vs, b2)
                torch._foreach_addcmul_(vs, grads, grads, value=1 - b2)
                denom = torch._foreach_sqrt(vs)
                torch._foreach_div_(denom, sc["bc2_sqrt"])
                torch._foreach_add_(denom, group["eps"])
                upd = torch._foreach_div(ms, denom)
                torch._foreach_mul_(upd, sc["neg_lr_bc1"])
                torch._foreach_add_(ps, upd)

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
