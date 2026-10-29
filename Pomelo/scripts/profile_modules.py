"""Where one Pomelo training step goes, per equivariant layer and per matrix-product shape (eager: the kernels are those of the compiled step, the pointwise work
unfused, so the pointwise labels are an upper bound and the matrix products exact).

    python Pomelo/scripts/profile_modules.py data.batch_size=48 data.num_workers=32

Labels: `mm[row x in x out]` is every F.linear of Pomelo.models.primitives.layers (the four kinds apart, as the model runs them); `cls.path` is every module of the
primitives (inclusive: a parent contains its children). The matrix products are measured between CUDA events, so nested labels are consistent.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

from Pomelo.configs import to_dict  # noqa: E402
from Pomelo.models.primitives import attention as att_mod  # noqa: E402
from Pomelo.models.primitives import layers as lay_mod  # noqa: E402
from Pomelo.training import PomeloDataModule, PomeloLitModule  # noqa: E402
from Pomelo.utils.precision import set_matmul_precision  # noqa: E402

CLS = (lay_mod.EquivariantLinear, lay_mod.EquivariantRMSNorm, lay_mod.EquivariantNormLinear, lay_mod.GeometricProduct,
       lay_mod.EquivariantTransition, att_mod.EquivariantAttention)

SPANS = defaultdict(list)          # label -> [(start, end)]
ON = [False]


def timed(label, fn, *args, **kwargs):
    """fn(*args) between two events (the label collected when the timing is on)"""
    if not ON[0]:
        return fn(*args, **kwargs)
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    out = fn(*args, **kwargs)
    end.record()
    SPANS[label].append((start, end))
    return out


class Shim:
    """Pomelo.models.primitives.layers.F: F.linear timed by its [rows x in x out], the rest as is"""

    def __getattr__(self, name):
        return getattr(F, name)

    @staticmethod
    def linear(x, w, *args, **kwargs):
        rows = x.numel() // x.shape[-1]
        return timed(f"mm[{rows} x {x.shape[-1]} x {w.shape[0]}]", F.linear, x, w, *args, **kwargs)


def label(name: str) -> str:
    """the path of a module without the block indices: decoder.atom_down.blocks.product"""
    parts = [p for p in name.split(".") if not p.isdigit()]
    return ".".join(parts[-4:])


def instrument(model) -> None:
    for name, m in model.named_modules():
        if not isinstance(m, CLS):
            continue
        key = f"{type(m).__name__}:{label(name)}"
        original = m.forward
        m.forward = (lambda orig, k: lambda *a, **
                     kw: timed(k, orig, *a, **kw))(original, key)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("overrides", nargs="*", default=[])
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--kernels", type=int, default=0,
                   help="also that many top CUDA kernels by name (is the float32 of the regions a tensor-core product?)")
    a, unknown = p.parse_known_args()
    overrides = ["model=base", "model.backend=triton",
                 "logger=null", *a.overrides, *unknown]
    with initialize_config_dir(config_dir=str(ROOT / "Pomelo/configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=overrides)
    set_matmul_precision(cfg.matmul_precision)
    n_struct = int(cfg.data.batch_size)
    print(
        f"[mod] {n_struct} structures x 1 sample, precision={cfg.trainer.precision}, eager", flush=True)
    dm = PomeloDataModule(features=to_dict(cfg.features), val_features=to_dict(
        cfg.val_features), **to_dict(cfg.data))
    dm.setup("fit")
    it = iter(dm.train_dataloader())
    for _ in range(40):
        next(it)
    batch = {k: (v.cuda() if torch.is_tensor(v) else v)
             for k, v in next(it).items()}
    module = PomeloLitModule(model=to_dict(cfg.model), loss=to_dict(cfg.loss), optim=to_dict(cfg.optim), init_from=None,
                             val=to_dict(cfg.val)).cuda()
    half = cfg.trainer.precision in ("16-mixed", "bf16-mixed")
    dtype = torch.bfloat16 if cfg.trainer.precision == "bf16-mixed" else torch.float16
    instrument(module.model)
    lay_mod.F = Shim()

    def fwd_bwd() -> None:
        with torch.autocast("cuda", dtype=dtype, enabled=half):
            loss, _ = module.loss_fn(module.model(batch), batch)
        loss.backward()

    for _ in range(2):                                  # the LazyModules, the caches
        fwd_bwd()
        module.model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    SPANS.clear()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    ON[0] = True
    start.record()
    for _ in range(a.steps):
        fwd_bwd()
        module.model.zero_grad(set_to_none=True)
    ON[0] = False
    end.record()
    torch.cuda.synchronize()
    wall = start.elapsed_time(end) / a.steps
    total = sum(s.elapsed_time(e) for spans in SPANS.values()
                for s, e in spans) / a.steps
    print(
        f"[mod] one forward + backward: {total:.1f} ms of GPU in the primitives (wall {wall:.1f} ms per step, eager)\n", flush=True)
    rows = []
    for k, spans in SPANS.items():
        t = sum(s.elapsed_time(e) for s, e in spans) / a.steps
        rows.append((t, len(spans) / a.steps, k))
    rows.sort(reverse=True)
    print(f"{'ms':>8} {'calls':>7}  label")
    for t, n, k in rows:
        if t >= 0.15:
            print(f"{t:8.2f} {n:7.1f}  {k}", flush=True)
    # the families: what a fusion of the norms into the products of their linear can remove
    fam = defaultdict(float)
    for t, n, k in rows:
        if k.startswith("mm["):
            fam["matrix products (F.linear of layers)"] += t
        elif k.startswith("EquivariantRMSNorm"):
            fam["norms (EquivariantRMSNorm)"] += t
        elif "transition.linear_up" in k or "transition.linear_down" in k:
            fam["transition: its two products"] += t
        elif k.startswith("EquivariantTransition"):
            fam["transition: the rest (silu, gates, casts)"] += t
        elif k.startswith("GeometricProduct"):
            fam["geometric product (the rest)"] += t
        elif k.startswith("EquivariantAttention"):
            fam["attention (inclusive: its products, pack, kernel)"] += t
        elif k.startswith("EquivariantLinear"):
            fam["projections outside the blocks"] += t
        elif k.startswith("EquivariantNormLinear"):
            fam["norm+linear outside the blocks (the regions)"] += t
    print("\n[mod] --- the families, ms per step (inclusive, so they overlap)")
    for k in sorted(fam, key=lambda k: -fam[k]):
        print(f"{fam[k]:8.2f}  {k}", flush=True)
    print(flush=True)

    if a.kernels:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            fwd_bwd()
            module.model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        from torch.autograd.profiler import DeviceType
        dev, cnt = defaultdict(float), defaultdict(int)
        for e in prof.events():
            if e.device_type == DeviceType.CUDA and e.self_device_time_total > 0:
                dev[e.name] += e.self_device_time_total
                cnt[e.name] += 1
        print("[mod] --- the kernels by name, ms per forward + backward (the profiler inflates the totals)")
        for name in sorted(dev, key=lambda k: -dev[k])[:a.kernels]:
            print(
                f"{dev[name] / 1e3:8.2f}  n={cnt[name]:<5} {name[:70]}", flush=True)


if __name__ == "__main__":
    main()
