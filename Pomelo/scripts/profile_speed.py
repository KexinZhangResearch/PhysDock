#!/usr/bin/env python3
"""One Pomelo training step, timed as a whole and region by region (default: base model, 1 structure x 48 noisy samples, fp16 autocast + torch.compile).

    python Pomelo/scripts/profile_speed.py                      # triton attention, fp16, compile, MuonAdamW
    python Pomelo/scripts/profile_speed.py --no-compile         # eager
    python Pomelo/scripts/profile_speed.py --backend torch      # SDPA (the config default)
    python Pomelo/scripts/profile_speed.py --batch 48 --steps 12
    python Pomelo/scripts/profile_speed.py --profiler           # the top CUDA kernels of three steps
    python Pomelo/scripts/profile_speed.py --json logs/train/prof/triton_compile.json

The step is that of Pomelo/training/lit_module.py: zero_grad, forward (float16 autocast), PomeloLoss, backward, MuonAdamW step. The regions timed with CUDA
events: the encoder (eager), the five stacks and the six float32 regions of the decoder, the loss, the whole forward, the backward and the optimizer. The
first steps include the torch.compile warm-up and the CUDA graph capture of the optimizer: every step is printed, the summary is the median of the timed
steps after --warmup.
"""
import argparse
import json
import statistics
import subprocess
import time
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Pomelo.configs import compose, to_dict  # noqa: E402
from Pomelo.data import CCDLibrary, FeatureConfig, PomeloDataset  # noqa: E402
from Pomelo.models import Pomelo  # noqa: E402
from Pomelo.models.loss import PomeloLoss  # noqa: E402
from Pomelo.utils.precision import set_matmul_precision  # noqa: E402

REGIONS = ("embed", "down_to_frag", "down_to_conf", "up_to_frag", "up_to_atom", "velocity")
STACKS = ("atom_down", "frag_down", "conf_trunk", "frag_up", "atom_up")


class Timer:
    """CUDA events around every call of the wrapped callables, per step."""

    def __init__(self) -> None:
        self.calls = {}             # name -> [(step, start, end)]
        self.step = 0

    def wrap(self, name, fn):
        calls = self.calls.setdefault(name, [])

        def timed(*args, **kwargs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            out = fn(*args, **kwargs)
            end.record()
            calls.append((self.step, start, end))
            return out

        return timed

    def sums(self):
        """{name: {step: ms}}: the calls of one step summed (a stack or region is called once per step, another twice for two samples)"""
        out = {}
        for name, calls in self.calls.items():
            per = {}
            for step, start, end in calls:
                per[step] = per.get(step, 0.0) + start.elapsed_time(end)
            out[name] = per
        return out


def instruments(model, loss_fn, timer: Timer) -> None:
    """the regions of the model and the loss (after prepare_training: it replaces the region attributes)"""
    model.encoder.forward = timer.wrap("encoder", model.encoder.forward)
    model.encode = timer.wrap("encode", model.encode)
    model.decoder.forward = timer.wrap("decoder_total", model.decoder.forward)
    for name in REGIONS:
        setattr(model.decoder, name, timer.wrap(name, getattr(model.decoder, name)))
    for name in STACKS:
        stack = getattr(model.decoder, name)
        stack.forward = timer.wrap(name, stack.forward)
    loss_fn.forward = timer.wrap("loss", loss_fn.forward)


def batch_of(cfg, system, batch_size, training):
    """the featurised system (training: cropped and padded to the budgets, the shapes of a training step); batch_size copies of it"""
    fc = FeatureConfig(**to_dict(cfg.features if training else cfg.val_features))
    path = Path(cfg.data.root) / "train_val" / f"{system}.pkl.gz"
    ds = PomeloDataset([str(path)], str(cfg.ccd), fc, training=training)
    sample = ds[0]
    if sample is None:
        raise SystemExit(f"could not featurise {path}")
    features = sample.features
    if batch_size > 1:
        features = {k: v.unsqueeze(0).expand(batch_size, *v.shape).contiguous() if torch.is_tensor(v) else v for k, v in features.items()}
    return {k: v.cuda() if torch.is_tensor(v) else v for k, v in features.items()}


def git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False).stdout.strip()
        except OSError:
            return ""
    return {"commit": run("rev-parse", "--short", "HEAD"), "dirty": run("status", "--porcelain").splitlines()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="base", help="a configs/model/*.yaml")
    p.add_argument("--samples", type=int, default=None, help="noisy samples per step (default: the config, 48)")
    p.add_argument("--batch", type=int, default=1, help="structures per step: 1 (every sample of it) or --samples (one each)")
    p.add_argument("--steps", type=int, default=10, help="timed steps (after the warm-up)")
    p.add_argument("--warmup", type=int, default=6, help="steps before the timed ones (compile, CUDA graph)")
    p.add_argument("--compile", dest="compile", action="store_true", default=True)
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--fp16", dest="fp16", action="store_true", default=True, help="float16 autocast (trainer.precision=16-mixed)")
    p.add_argument("--fp32", dest="fp16", action="store_false")
    p.add_argument("--backend", default="triton", choices=["triton", "torch", "efficient"], help="the attention (torch: the config default)")
    p.add_argument("--optimizer", dest="optimizer", action="store_true", default=True)
    p.add_argument("--no-optimizer", dest="optimizer", action="store_false", help="forward + backward only")
    p.add_argument("--unpadded", action="store_true", help="the validation features: no crop, no padding (the real sizes)")
    p.add_argument("--system", default=None, help="a training system name (default: the first of logs/lists/scale_5000.txt)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profiler", action="store_true", help="also the top CUDA kernels of --profiler-steps steps")
    p.add_argument("--profiler-steps", type=int, default=3)
    p.add_argument("--json", default=None, help="write the summary here")
    args = p.parse_args()

    set_matmul_precision("auto")
    torch.manual_seed(args.seed)
    cfg = compose("train", [f"model={args.model}"])
    if args.samples is not None:
        cfg.model.num_augmentation_sample = args.samples
    cfg.model.backend = args.backend
    s = int(cfg.model.num_augmentation_sample)
    if args.batch not in (1, s):
        raise SystemExit(f"--batch must be 1 or --samples ({s}), got {args.batch}")

    names = (ROOT / "logs/lists/scale_5000.txt").read_text().split()
    system = args.system or names[0]
    batch = batch_of(cfg, system, args.batch, training=not args.unpadded)

    model = Pomelo(**to_dict(cfg.model)).cuda()
    if args.fp16 and args.backend != "triton":
        model.set_attention_backend("efficient")                     # as train.py
    model.prepare_training(compile=args.compile, checkpoint=False)
    loss_fn = PomeloLoss(**to_dict(cfg.loss))
    params = sum(x.numel() for x in model.parameters())

    optimizer = None
    if args.optimizer:
        from Pomelo.training.muon import MuonAdamW, split_parameters
        mu = to_dict(cfg.optim.muon)
        groups = split_parameters(model, cfg.optim.weight_decay, Pomelo.adamw_parameter)
        optimizer = MuonAdamW(groups, lr=cfg.optim.lr, betas=tuple(cfg.optim.betas), eps=cfg.optim.eps, weight_decay=cfg.optim.weight_decay,
                              momentum=mu["momentum"], nesterov=mu["nesterov"], ns_steps=mu["ns_steps"], update_scale=mu["update_scale"],
                              graph=mu["graph"])

    timer = Timer()
    instruments(model, loss_fn, timer)
    shapes = {k: tuple(v.shape) for k, v in batch.items() if k in ("atom_mask", "frag_mask", "conf_mask")}

    def step():
        timer.step += 1
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16):
            out = model(batch)
            loss, logs = loss_fn(out, batch)
        loss.backward()
        if optimizer is not None:
            optimizer.step()
        return float(loss.detach())

    phases = {k: [] for k in ("total", "forward", "backward", "optimizer")}
    losses = []
    ev = lambda: torch.cuda.Event(enable_timing=True)
    print(f"[profile] {torch.cuda.get_device_name(0)} | torch {torch.__version__} triton {__import__('triton').__version__} | "
          f"{params / 1e6:.1f}M parameters | backend {args.backend} compile {args.compile} fp16 {args.fp16} optimizer {args.optimizer}", flush=True)
    print(f"[profile] system {system} padded {not args.unpadded} | batch {args.batch} structures x {s} samples | {shapes}", flush=True)
    print(f"[profile] git {git_state()['commit']} dirty {git_state()['dirty']}", flush=True)

    steps_ms = []
    for i in range(args.warmup + args.steps):
        timer.step = i + 1                                           # the step index of the region events
        e = [ev() for _ in range(5)]
        e[0].record()
        host = time.perf_counter()
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16):
            out = model(batch)
            loss, logs = loss_fn(out, batch)
        e[1].record()
        loss.backward()
        e[2].record()
        if optimizer is not None:
            optimizer.step()
        e[3].record()
        del out, loss
        torch.cuda.synchronize()                                     # one host sync per step: total is the wall time of the step
        total = (time.perf_counter() - host) * 1e3
        steps_ms.append(total)
        if i >= args.warmup:
            phases["total"].append(total)
            phases["forward"].append(e[0].elapsed_time(e[1]))
            phases["backward"].append(e[1].elapsed_time(e[2]))
            phases["optimizer"].append(e[2].elapsed_time(e[3]))
        losses.append(float(logs["loss"]))
        print(f"[profile] step {i + 1:3d}  {total:8.1f} ms" + ("  (warm-up)" if i < args.warmup else ""), flush=True)

    med = lambda xs: statistics.median(xs) if xs else float("nan")
    summary = {k: med(v) for k, v in phases.items()}
    summary["step_samples"] = [round(x, 1) for x in steps_ms]
    summary["loss"] = losses[-1]
    summary["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    summary["parameters_m"] = params / 1e6
    summary["system"] = system
    summary["padded"] = not args.unpadded
    summary["batch"] = args.batch
    summary["samples"] = s
    summary["backend"] = args.backend
    summary["compile"] = args.compile
    summary["fp16"] = args.fp16
    summary["optimizer"] = args.optimizer

    print(f"\n[profile] first step {steps_ms[0]:.0f} ms (Triton JIT + compile + CUDA graph capture), "
          f"first {args.warmup} steps {sum(steps_ms[:args.warmup]):.0f} ms")
    print(f"[profile] steady (median of {len(phases['total'])} timed steps): "
          f"total {summary['total']:.1f} ms = forward {summary['forward']:.1f} + backward {summary['backward']:.1f} + optimizer {summary['optimizer']:.1f}")
    regions = timer.sums()
    region_med = {}
    for name, per_step in regions.items():
        region_med[name] = med([ms for step, ms in per_step.items() if step > args.warmup])
    total_ms = summary["total"]
    share = lambda k: 100.0 * region_med.get(k, 0.0) / total_ms if total_ms else 0.0
    accounted = sum(region_med.get(k, 0.0) for k in ("encoder", "decoder_total", "loss"))
    print(f"[profile] forward regions (ms, % of the step): encoder {region_med.get('encoder', 0):7.2f} ({share('encoder'):4.1f}%)  "
          f"decoder {region_med.get('decoder_total', 0):7.2f} ({share('decoder_total'):4.1f}%)  loss {region_med.get('loss', 0):7.2f} ({share('loss'):4.1f}%)"
          f"   (sum {accounted:.1f} of forward {summary['forward']:.1f})")
    print(f"[profile]   decoder regions: " + "  ".join(f"{k} {region_med.get(k, 0.0):6.2f}" for k in REGIONS if k in regions))
    print(f"[profile]   decoder stacks:  " + "  ".join(f"{k} {region_med.get(k, 0.0):6.2f}" for k in STACKS if k in regions))
    summary["regions_ms"] = region_med
    summary["first_step_ms"] = steps_ms[0]
    summary["memory_gb"] = summary["peak_memory_gb"]

    if optimizer is not None:                                        # the replay of the CUDA graph, on its own (no zero_grad, the gradients stay)
        for _ in range(2):
            optimizer.step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            optimizer.step()
        torch.cuda.synchronize()
        opt_ms = (time.perf_counter() - t0) / 10 * 1e3
        summary["optimizer_only_ms"] = opt_ms
        print(f"[profile] optimizer alone: {opt_ms:.1f} ms per step (the CUDA graph replay + the host side)")

    if args.profiler:
        from torch.profiler import ProfilerActivity, profile
        for _ in range(2):
            step()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False, with_stack=False) as prof:
            for _ in range(args.profiler_steps):
                step()
        torch.cuda.synchronize()
        print("\n[profile] top CUDA kernels (self time):\n" + prof.key_averages().table(sort_by="cuda_time_total", row_limit=25), flush=True)

    try:
        stats = dict(torch._dynamo.utils.counters["stats"])
    except Exception:                                                # noqa: BLE001
        stats = {}
    summary["dynamo"] = {k: int(v) for k, v in stats.items()}
    print(f"[profile] dynamo: {summary['dynamo']}  | peak memory {summary['peak_memory_gb']:.1f} GiB")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, default=str) + "\n")
        print(f"[profile] wrote {out}")


if __name__ == "__main__":
    main()
