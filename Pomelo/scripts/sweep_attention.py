"""Sweep of the launch configurations of Pomelo's Triton attention (Pomelo.models.kernels.attention): every (BLOCK_M, BLOCK_N, num_warps, num_stages) of the
forward and of the backward, the fused / two-pass backward, the register caps; at the shapes of the decoder.

    python Pomelo/scripts/sweep_attention.py --shape atoms --dtype fp16 --what bwd
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Pomelo.models.kernels import attention as att  # noqa: E402
from Pomelo.scripts.bench_attention import SHAPES, bench, flops, make  # noqa: E402


def inputs(shape, dtype, use_dist=True, use_codes=True):
    B, H, N = shape["B"], shape["H"], shape["N"]
    q, k, v, pos, w, nv = make(shape, dtype)
    ids = torch.zeros(1, N, 2, device="cuda", dtype=torch.int32)
    ids[0, N // 2:, 0] = 1
    cw = (torch.randn(H, 2, device="cuda") * 0.5).requires_grad_(True)
    return q, k, v, pos, w, nv, (ids if use_codes else None), (cw if use_codes else None), (pos if use_dist else None), (w if use_dist else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shape", default="atoms", choices=list(SHAPES))
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--what", default="both", choices=["fwd", "bwd", "both"])
    p.add_argument("--no-dist", action="store_true")
    p.add_argument("--no-codes", action="store_true")
    p.add_argument("--blocks", default="64,96,128,192,256")
    p.add_argument("--warps", default="4,8")
    p.add_argument("--stages", default="1,2,3,4")
    a = p.parse_args()
    shape = dict(SHAPES[a.shape], name=a.shape)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
             "fp32": torch.float32}[a.dtype]
    q, k, v, pos, w, nv, ids, cw, pos_, w_ = inputs(
        shape, dtype, not a.no_dist, not a.no_codes)
    scale = q.shape[-1] ** -0.5
    f = flops(shape)

    def fwd():
        return att.pomelo_attention(q, k, v, nv, scale, pos_, w_, ids, cw)

    out = fwd()
    do = torch.randn_like(out) * 0.1

    def fwdbwd():
        o = att.pomelo_attention(q, k, v, nv, scale, pos_, w_, ids, cw)
        o.backward(do)

    blocks = [int(x) for x in a.blocks.split(",")]
    warps = [int(x) for x in a.warps.split(",")]
    stages = [int(x) for x in a.stages.split(",")]
    results = []
    base = (att.CONFIG_OVERRIDE, att.MAXNREG, att.FUSED_DQ)
    for fused in ([True] if a.what != "bwd" else [True, False]):
        att.FUSED_DQ = fused
        kernel = "fused" if fused else "dkdv"
        for bm in blocks:
            for bn in blocks:
                for wp in warps:
                    for st in stages:
                        if a.what in ("fwd", "both"):
                            att.CONFIG_OVERRIDE = {"fwd": (bm, bn, wp, st)}
                        if a.what in ("bwd", "both"):
                            att.CONFIG_OVERRIDE = {
                                **att.CONFIG_OVERRIDE, kernel: (bm, bn, wp, st), "dq": (bm, bn, wp, st)}
                        try:
                            t_f = bench(
                                fwd, reps=3, warmup=2) if a.what != "bwd" else 0.0
                            t_t = bench(fwdbwd, reps=3, warmup=2)
                        except Exception as e:  # noqa: BLE001
                            print(f"{bm}x{bn} w{wp} s{st} fused={fused}: {type(e).__name__} {e}"[
                                  :140], flush=True)
                            continue
                        tag = f"{bm}x{bn} w{wp} s{st} fused={int(fused)}"
                        if a.what == "bwd":
                            results.append(
                                (t_t, tag + f"  bwd {t_t:7.3f} ms {2 * f / t_t / 1e9:6.1f} TF"))
                        elif a.what == "fwd":
                            results.append(
                                (t_f, tag + f"  fwd {t_f:7.3f} ms {f / t_f / 1e9:6.1f} TF"))
                        else:
                            results.append(
                                (t_t, tag + f"  fwd {t_f:7.3f} bwd {t_t - t_f:7.3f} tot {t_t:7.3f} ms {3 * f / t_t / 1e9:6.1f} TF"))
                        results[-1] = (results[-1][0], results[-1][1])
    att.CONFIG_OVERRIDE, att.MAXNREG, att.FUSED_DQ = base
    results.sort()
    for _, line in results[:25]:
        print(line, flush=True)


if __name__ == "__main__":
    main()
