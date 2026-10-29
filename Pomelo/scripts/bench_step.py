"""Where a Pomelo training step goes and how fast it is (Pomelo.training): the data pipeline, the forward, the backward, the optimizer and the EMA, with the real
dataloader, the real MuonAdamW update and the real compiled regions (Pomelo.models.model.prepare_training).

    python Pomelo/scripts/bench_step.py                            # eager, float16 (16-mixed: the training precision), the default 1 x 48
    python Pomelo/scripts/bench_step.py compile=true               # the compiled step (what train.yaml can use)
    python Pomelo/scripts/bench_step.py compile=true save=true      # only the step time, one line, for A/B of two trees
    python Pomelo/scripts/bench_step.py data.batch_size=48 model.num_augmentation_sample=1 data.num_workers=32   # 48 structures, one sample each
                                                                   # (Pomelo/configs/train.yaml line 4: the other reading of 48 samples)

The step is timed with CUDA events and one synchronise at the end, so the launches of one step overlap with the GPU of the next as in training (a sync inside a
step would report the bubbles, see the module docstring of Pomelo.models.kernels.attention). The reported step time is the wall time of the whole iteration; the
kernels per step and the host time come from the torch profiler (the second half of the run), which inflates the totals (~2x) but ranks the layers.
"""
import argparse
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("POMELO_ROOT", str(ROOT))

import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

from Pomelo.configs import to_dict  # noqa: E402
from Pomelo.training import PomeloDataModule, PomeloLitModule  # noqa: E402
from Pomelo.utils.precision import set_matmul_precision  # noqa: E402


def flag(v: str) -> bool:
    return v.lower() in ("1", "true", "yes")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("overrides", nargs="*", default=[],
                   help="hydra overrides of train.yaml, e.g. compile=true")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--save", action="store_true",
                   help="one line: the step time")
    p.add_argument("--profile", action="store_true",
                   help="also the kernels and the host time per step")
    p.add_argument("--attn", action="store_true",
                   help="also the GPU time of every attention call (eager only: the wrapper is a python hook)")
    p.add_argument("--attn-cfg", default="",
                   help='an attention launch configuration per sequence length, e.g. \'{"2048": {"fwd": [64,64,4,3], "fused": [64,64,4,3]}}\'')
    p.add_argument("--cudagraphs", action="store_true",
                   help="experiment: CUDA graphs of the compiled regions (torch._inductor.config.triton.cudagraphs)")
    p.add_argument("--whole-step", action="store_true",
                   help="experiment: one torch.compile graph for the whole forward + backward (no per-region graphs)")
    a, unknown = p.parse_known_args()
    if a.cudagraphs:
        import torch._inductor.config as inductor_config
        inductor_config.triton.cudagraphs = True
        print("[step] CUDA graphs of the compiled regions", flush=True)
    # a launch configuration per n, for the A/B of the sweeps (no code change)
    if a.attn_cfg:
        import json
        from Pomelo.models.kernels import attention as att_mod
        spec = {int(n): {k: tuple(v) for k, v in d.items()}
                for n, d in json.loads(a.attn_cfg).items()}
        swept_config = att_mod._config

        def config(half: bool, n: int, width: int, kernel: str):
            if n in spec and kernel in spec[n]:
                return spec[n][kernel]
            return swept_config(half, n, width, kernel)

        att_mod._config = config
        print(f"[step] attention configurations {spec}", flush=True)
    overrides = ["model=base", "model.backend=triton",
                 "logger=null", *a.overrides, *unknown]
    with initialize_config_dir(config_dir=str(ROOT / "Pomelo/configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=overrides)
    compile_ = bool(cfg.compile)
    n_struct, n_sample = int(cfg.data.batch_size), int(
        cfg.model.num_augmentation_sample)
    print(f"[step] {n_struct} x {1 if n_struct > 1 else n_sample} (structures x noisy samples per structure), compile={compile_}, "
          f"precision={cfg.trainer.precision}, optim={cfg.optim.optimizer}", flush=True)

    set_matmul_precision(cfg.matmul_precision)
    dm = PomeloDataModule(features=to_dict(cfg.features), val_features=to_dict(
        cfg.val_features), **to_dict(cfg.data))
    dm.setup("fit")
    it = iter(dm.train_dataloader())
    first = next(it)
    # the workers start and fill their queues (up to prefetch_factor batches each)
    for _ in range(40):
        next(it)
    times = []
    # the steady rate: the queue is drained, the workers are the limit
    for _ in range(60):
        t = time.perf_counter()
        next(it)
        times.append((time.perf_counter() - t) * 1e3)
    data = sum(times) / len(times)
    print(f"[step] dataloader {data:.1f} ms per batch (mean of 60 after 40, median {statistics.median(times):.1f}"
          f", max {max(times):.0f})", flush=True)

    batch = {k: (v.cuda() if torch.is_tensor(v) else v)
             for k, v in first.items()}
    # how much of the padded slots carries a real structure (48 structures of different n)
    for k, v in batch.items():
        if k.endswith("_mask") and torch.is_tensor(v):
            print(
                f"[step] padding {k} {tuple(v.shape)}: {float(v.float().mean()):.1%} real", flush=True)
    module = PomeloLitModule(model=to_dict(cfg.model), loss=to_dict(
        cfg.loss), optim=to_dict(cfg.optim), init_from=None, val=to_dict(cfg.val)).cuda()
    module.model.prepare_training(
        compile=compile_ and not a.whole_step, checkpoint=cfg.checkpoint_blocks)
    half = cfg.trainer.precision in ("16-mixed", "bf16-mixed")
    dtype = torch.bfloat16 if cfg.trainer.precision == "bf16-mixed" else torch.float16

    from Pomelo import Pomelo
    from Pomelo.training.muon import MuonAdamW, split_parameters
    o = cfg.optim
    if o.optimizer == "muon":
        groups = split_parameters(
            module.model, o.weight_decay, Pomelo.adamw_parameter)
        opt = MuonAdamW(groups, lr=o.lr, betas=tuple(o.betas), eps=o.eps, weight_decay=o.weight_decay,
                        momentum=o.muon.momentum, nesterov=o.muon.nesterov, ns_steps=o.muon.ns_steps, update_scale=o.muon.update_scale, graph=o.muon.graph)
    else:
        opt = torch.optim.AdamW([p for p in module.model.parameters(
        ) if p.requires_grad], lr=o.lr, betas=tuple(o.betas), eps=o.eps)
    decay = float(cfg.ema.decay)
    ema = {k: v.detach().clone().float()
           for k, v in module.state_dict().items() if v.dtype.is_floating_point}

    def ema_pass() -> None:                                     # Pomelo.training.EMA.on_train_batch_end, per step
        with torch.no_grad():
            pairs = [(ema[k], w) for k, w in module.state_dict(
            ).items() if w.dtype.is_floating_point]
            torch._foreach_lerp_([e for e, _ in pairs], [
                                 w for _, w in pairs], 1 - decay)

    def step() -> None:
        with torch.autocast("cuda", dtype=dtype, enabled=half):
            loss, _ = module.loss_fn(module.model(batch), batch)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema_pass()

    if a.whole_step:                    # experiment: one graph for the whole forward + backward instead of 29 region graphs
        def forward_backward() -> None:
            with torch.autocast("cuda", dtype=dtype, enabled=half):
                loss, _ = module.loss_fn(module.model(batch), batch)
            loss.backward()
        compiled_fb = torch.compile(forward_backward, dynamic=False)

        def step() -> None:
            compiled_fb()
            opt.step()
            opt.zero_grad(set_to_none=True)
            ema_pass()

    # --attn: (start, end) events around every attention call, per shape
    calls, recording = {}, [False]
    if a.attn:
        import Pomelo.models.kernels as kernels
        original = kernels.pomelo_attention

        def spy(q, k, v, n_valid, scale, *args, **kwargs):
            if not recording[0]:
                return original(q, k, v, n_valid, scale, *args, **kwargs)
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            out = original(q, k, v, n_valid, scale, *args, **kwargs)
            end.record()
            calls.setdefault(tuple(q.shape), []).append((start, end))
            return out

        kernels.pomelo_attention = spy

    # the compile, the CUDA graph of the update
    for _ in range(2):
        step()
    torch.cuda.synchronize()

    ev = [[torch.cuda.Event(True) for _ in range(4)] for _ in range(a.steps)]
    recording[0] = True
    for i in range(a.steps):
        e = ev[i]
        e[0].record()
        with torch.autocast("cuda", dtype=dtype, enabled=half):
            loss, _ = module.loss_fn(module.model(batch), batch)
        e[1].record()
        loss.backward()
        e[2].record()
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema_pass()
        e[3].record()
    wall0 = time.perf_counter()
    torch.cuda.synchronize()
    recording[0] = False
    # the encoder is eager in both paths: its own time, once per step
    if a.attn and not compile_:
        for _ in range(2):
            module.model.encode(batch)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(3):
            module.model.encode(batch)
        torch.cuda.synchronize()
        print(
            f"[step] encoder {(time.perf_counter() - t) * 1e3 / 3:.1f} ms per step", flush=True)
    if a.attn:
        per_step = {shape: sum(s.elapsed_time(e) for s, e in pairs) / len(ev)
                    for shape, pairs in calls.items()}
        for shape, ms in sorted(per_step.items(), key=lambda kv: -kv[1]):
            print(f"[step] attention {shape}: {len(calls[shape]) / len(ev):.0f} calls x {ms / (len(calls[shape]) / len(ev)):.2f} ms"
                  f" = {ms:.1f} ms per step", flush=True)
        print(
            f"[step] attention {sum(per_step.values()):.1f} ms per step", flush=True)
    fwd = statistics.median([e[0].elapsed_time(e[1]) for e in ev])
    bwd = statistics.median([e[1].elapsed_time(e[2]) for e in ev])
    upd = statistics.median([e[2].elapsed_time(e[3]) for e in ev])
    tot = statistics.median([e[0].elapsed_time(e[3]) for e in ev])
    print(f"[step] compile={compile_} | fwd {fwd:.1f} | bwd {bwd:.1f} | optim+ema {upd:.1f} | step {tot:.1f} ms"
          f" | {1000.0 / tot:.2f} steps/s", flush=True)

    if a.profile:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                step()
        torch.cuda.synchronize()
        events = prof.key_averages()
        n = sum(e.count for e in events if e.self_device_time_total > 0) / 3
        print(f"[step] {n:.0f} kernels per step, GPU {sum(e.self_device_time_total for e in events) / 3e3:.0f} ms per step (inflated by the profiler)", flush=True)
        print("[step] --- device, ms per step")
        for e in sorted(events, key=lambda e: -e.self_device_time_total)[:12]:
            print(
                f"   {e.self_device_time_total / 3e3:8.2f}  n={e.count / 3:<6.0f} {e.key[:64]}", flush=True)
        print("[step] --- host, ms per step")
        for e in sorted(events, key=lambda e: -e.self_cpu_time_total)[:8]:
            print(
                f"   {e.self_cpu_time_total / 3e3:8.2f}  n={e.count / 3:<6.0f} {e.key[:64]}", flush=True)
        from collections import defaultdict
        from torch.autograd.profiler import DeviceType
        dev, cnt = defaultdict(float), defaultdict(int)
        # every kernel once (key_averages double counts the custom ops and their kernels)
        for ev in prof.events():
            if ev.device_type == DeviceType.CUDA and ev.self_device_time_total > 0:
                dev[ev.name] += ev.self_device_time_total
                cnt[ev.name] += 1
        print(f"[step] --- kernels by name, ms per step ({len(dev)} distinct)")
        for name in sorted(dev, key=lambda k: -dev[k])[:18]:
            print(
                f"   {dev[name] / 3e3:8.2f}  n={cnt[name] / 3:<6.0f} {name[:68]}", flush=True)
        # every kernel, for the diff of two trees
        dump = os.environ.get("POMELO_PROFILE_DUMP")
        if dump:
            with open(dump, "w") as f:
                for name in sorted(dev, key=lambda k: -dev[k]):
                    f.write(
                        f"{dev[name] / 3e3:9.3f} {cnt[name] / 3:8.1f} {name}\n")
            print(f"[step] every kernel written to {dump}", flush=True)
        poi = [k for k in dev if "triton_" in k]
        print(
            f"[step] --- the {min(16, len(poi))} largest triton kernels, ms per step")
        for name in sorted(poi, key=lambda k: -dev[k])[:16]:
            print(
                f"   {dev[name] / 3e3:8.2f}  n={cnt[name] / 3:<6.0f} {name[:76]}", flush=True)

        def group(name: str) -> str:
            """the family of a kernel, to see where the GPU time goes beyond the top few"""
            n = name
            for label, pats in (("attention", ("_bwd_dkdv", "_bwd_delta", "_bwd_dq", "_fwd", "attention")),
                                ("gemm", ("gemm", "xmma", "cutlass",
                                 "splitk", "mm_aux", "cublas")),
                                ("pack/unpack", ("_pack", "_unpack")),
                                ("sparse", ("sparse", "spmm", "csr", "csc", "coo")),
                                ("loss", ("lddt", "smooth", "x_mse")),
                                ("optimiser", ("adam", "muon", "foreach", "grad_norm")),
                                ("fused pointwise", ("triton_poi", "triton_red")),
                                ("elementwise", ("elementwise",
                                 "unary", "binary", "functor")),
                                ("reduce", ("reduce", "argmax")),
                                ("copy/layout", ("copy", "cat", "gather", "scatter", "index", "memcpy", "transpose"))):
                if any(p in n.lower() for p in pats):
                    return label
            return "other"
        agg = defaultdict(lambda: [0.0, 0])
        for name in dev:
            a = agg[group(name)]
            a[0] += dev[name]
            a[1] += cnt[name]
        print("[step] --- device by family, ms per step")
        for label, (ms, count) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
            print(f"   {ms / 3e3:8.2f}  n={count / 3:<7.0f} {label}", flush=True)


if __name__ == "__main__":
    main()
