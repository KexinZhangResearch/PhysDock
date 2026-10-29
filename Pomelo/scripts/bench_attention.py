"""Speed of Pomelo's Triton attention (Pomelo.models.kernels.attention) at the shapes of the model, forward and backward:

    python Pomelo/scripts/bench_attention.py                    # the default shapes, float16 and float32
    python Pomelo/scripts/bench_attention.py --shape atoms
    python Pomelo/scripts/bench_attention.py --dtype bf16 --ref   # also a torch SDPA reference of the same shapes

The shapes are those the decoder runs: atoms B x 4 heads x N_atoms, fragments B x 8 x N_frag, conformers B x 16 x N_conf, one structure for every
sample (G = 1). The reported time is the min over the repetitions of one forward + backward; TFLOP/s counts the q . k and p . v products only.
"""
import argparse
import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Pomelo.models.kernels import attention as att  # noqa: E402

SHAPES = {
    "atoms": dict(B=48, H=4, N=2048, D=64),
    "frags": dict(B=48, H=8, N=1024, D=64),
    "confs": dict(B=48, H=16, N=256, D=64),
}


def make(shape, dtype, n_valid=None, device="cuda"):
    B, H, N, D = shape["B"], shape["H"], shape["N"], shape["D"]
    q = torch.randn(B, H, N, D, device=device, dtype=dtype) * 0.5
    k = torch.randn(B, H, N, D, device=device, dtype=dtype) * 0.5
    v = torch.randn(B, H, N, D, device=device, dtype=dtype) * 0.5
    q, k, v = (x.requires_grad_(True) for x in (q, k, v))
    pos = (torch.randn(B, N, 3, device=device) * 4).float()
    w = (torch.rand(B, H, device=device) * 0.05).requires_grad_(True)
    nv = torch.tensor([N if n_valid is None else n_valid],
                      device=device, dtype=torch.int32)
    return q, k, v, pos, w, nv


def flops(shape, n_valid=None):
    B, H, N, D = shape["B"], shape["H"], shape["N"], shape["D"]
    n = N if n_valid is None else n_valid
    return 2 * 2 * B * H * n * n * D


def bench(fn, reps=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        ts.append(start.elapsed_time(end))
    return min(ts)


def bench_gpu(fn, reps=20, warmup=5, calls=8):
    """the time the GPU is busy: `calls` launches between the two events (the launch overhead of the CPU stays ahead of the queue, and the same kernel repeated
    stays in the L2 as it does over the blocks of a model, so the small shapes are not read over again)"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(calls):
            fn()
        end.record()
        torch.cuda.synchronize()
        ts.append(start.elapsed_time(end) / calls)
    return min(ts)


def run(shape, dtype, use_dist=True, use_codes=True, grad_w=False, n_valid=None, ref=False):
    B, H, N = shape["B"], shape["H"], shape["N"]
    q, k, v, pos, w, nv = make(shape, dtype, n_valid)
    gt = torch.randn(B, N, 3, device="cuda")
    ids = torch.tensor([0, 0], device="cuda", dtype=torch.int32).expand(
        1, N, 2).contiguous().view(1, N, 2)
    ids[0, N // 2:, 0] = 1
    cw = (torch.randn(H, 2, device="cuda") * 0.5).requires_grad_(True)
    scale = q.shape[-1] ** -0.5
    pos_ = pos if use_dist else None
    w_ = w if use_dist else None
    ids_ = ids if use_codes else None
    cw_ = cw if use_codes else None

    def fwd():
        return att.pomelo_attention(q, k, v, nv, scale, pos_, w_, ids_, cw_)

    out = fwd()
    do = torch.randn_like(out)

    def fwdbwd():
        o = att.pomelo_attention(q, k, v, nv, scale, pos_, w_, ids_, cw_)
        o.backward(do, retain_graph=False)

    f = flops(shape, n_valid)
    t_f = bench(fwd)
    t_b = bench(fwdbwd) - t_f
    line = (f"{shape['name']:<6} {str(dtype).split('.')[-1]:<9} B={B} H={H:<3} N={N:<5} D={shape['D']:<4} "
            f"dist={int(use_dist)} codes={int(use_codes)} | fwd {t_f:8.3f} ms {f / t_f / 1e9:7.1f} TF | "
            f"bwd {t_b:8.3f} ms {2 * f / t_b / 1e9:7.1f} TF | tot {t_f + t_b:8.3f} ms")
    if ref:
        import torch.nn.functional as F
        qq, kk, vv = (x.transpose(1, 2).float() for x in (q, k, v))

        def ref_fwd():
            return F.scaled_dot_product_attention(qq, kk, vv, scale=scale)

        t_r = bench(ref_fwd)
        line += f" | sdpa fwd {t_r:8.3f} ms {f / t_r / 1e9:7.1f} TF"
    print(line, flush=True)
    return t_f, t_b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shape", default="all", choices=["all", *SHAPES])
    p.add_argument("--dtype", default="all",
                   choices=["all", "fp16", "bf16", "fp32"])
    p.add_argument("--ref", action="store_true")
    p.add_argument("--no-codes", action="store_true")
    p.add_argument("--no-dist", action="store_true")
    a = p.parse_args()
    names = list(SHAPES) if a.shape == "all" else [a.shape]
    dtypes = {"fp16": torch.float16,
              "bf16": torch.bfloat16, "fp32": torch.float32}
    wanted = list(dtypes.values()) if a.dtype == "all" else [dtypes[a.dtype]]
    for name, dt in itertools.product(names, wanted):
        shape = dict(SHAPES[name], name=name)
        run(shape, dt, use_dist=not a.no_dist,
            use_codes=not a.no_codes, ref=a.ref)


if __name__ == "__main__":
    main()
