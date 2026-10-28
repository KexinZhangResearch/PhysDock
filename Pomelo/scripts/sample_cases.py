#!/usr/bin/env python3
"""Sample the same systems with several trained runs and write the structures as PDB files, with the RMSDs of every sample.

Every run is rebuilt from its .hydra/config.yaml and the EMA weights of its newest (or a given) checkpoint; the systems are featurised once with the validation
settings of the first run (the same crop and random draws for every run). Sampling as in validation, in float32.

    python Pomelo/scripts/sample_cases.py --runs <run> ... --cases 20 --samples 10 --steps 10
    python Pomelo/scripts/sample_cases.py --runs <run> --systems logs/lists/posebusters_lt30.txt --cases 117 --data_dir data/benchmarks/PoseBusters

Output (logs/samples/<name>/): <case>/gt.pdb, <case>/<run>/sample_XX.pdb (superposed on the ground truth on all atoms), <case>/<run>_all.pdb, metrics.tsv (one line
per sample) and summary.tsv:
  lrmsd         the ligand RMSD after superposing all atoms
  lig_rmsd      the ligand RMSD after superposing the ligand (its conformation only)
  prot_rmsd     the RMSD of the protein centre atoms after superposing them
  pocket_lrmsd  the ligand RMSD after superposing the centre atoms of the pocket residues
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Pomelo.configs import to_dict  # noqa: E402
from Pomelo.data import CCDLibrary, FeatureConfig, PomeloDataset  # noqa: E402
from Pomelo.models import Pomelo  # noqa: E402
from Pomelo.models.loss import rigid_align  # noqa: E402
from Pomelo.utils.io import load_state_dict  # noqa: E402


def newest_checkpoint(run_dir: Path) -> Path:
    ckpts = sorted((run_dir / "checkpoints").glob("step_*.ckpt"), key=lambda p: int(p.stem.split("_")[1]))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoint in {run_dir / 'checkpoints'}")
    return ckpts[-1]


def build_model(run_dir: Path, ckpt: Path, device, overrides=()):
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    for o in overrides:                                                     # model config overrides (--set key=value)
        k, v = o.split("=", 1)
        OmegaConf.update(cfg.model, k, OmegaConf.create({"v": v})["v"])
    model = Pomelo(**to_dict(cfg.model))
    model.load_state_dict(load_state_dict(str(ckpt)), strict=True)
    return model.to(device).eval(), cfg


def rmsd(x, y, mask):
    """x, y [S, N, 3], mask [N] -> [S]"""
    m = mask.float()
    return torch.sqrt(((x - y) ** 2).sum(-1).mul(m).sum(-1) / m.sum().clamp(min=1))


def align(x, gt, w):
    """gt [N, 3] superposed on every sample x [S, N, 3] with the weights w [N]"""
    s = x.shape[0]
    return rigid_align(x * (w > 0)[..., None], gt[None].expand(s, -1, -1), w[None].expand(s, -1).float())


def to_models(pdb_texts) -> str:
    out = []
    for i, text in enumerate(pdb_texts, 1):
        out += [f"MODEL     {i:>4}"] + [l for l in text.splitlines() if l.startswith(("ATOM", "HETATM", "TER"))] + ["ENDMDL"]
    return "\n".join(out + ["END"]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run directories in logs/train")
    ap.add_argument("--ckpt", default=None, help="the checkpoint file name in every run (default: the newest step_*.ckpt)")
    ap.add_argument("--systems", default=None, help="a system list (default: data.systems of the first run)")
    ap.add_argument("--cases", type=int, default=4, help="the first CASES systems of the list")
    ap.add_argument("--names", nargs="*", default=None, help="these systems instead of the first CASES")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="overrides of the model config of every run, key=value")
    ap.add_argument("--data_dir", default=None, help="the directory of the system pickles (default: <data.root of the first run>/train_val)")
    ap.add_argument("--out", default=None, help="the output directory (default logs/samples/<checkpoint>)")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    run_dirs = [ROOT / "logs" / "train" / r for r in args.runs]
    ckpts = [rd / "checkpoints" / args.ckpt if args.ckpt else newest_checkpoint(rd) for rd in run_dirs]
    first = OmegaConf.load(run_dirs[0] / ".hydra" / "config.yaml")
    names = args.names or Path(args.systems or first.data.systems).read_text().split()[:args.cases]
    out = Path(args.out or ROOT / "logs" / "samples" / ckpts[0].stem)
    out.mkdir(parents=True, exist_ok=True)
    sys_dir = Path(args.data_dir or Path(first.data.root) / "train_val")
    ds = PomeloDataset([str(sys_dir / f"{n}.pkl.gz") for n in names], CCDLibrary(str(first.ccd)), FeatureConfig(**to_dict(first.val_features)), on_error="skip")
    cases = []
    for i, name in enumerate(names):                                       # featurised once: every run sees the same crop and inputs
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        s = ds[i]
        if s is None:
            print(f"skip {name}: not featurised")
            continue
        f = {k: v.to(device) for k, v in s.features.items()}
        (out / name).mkdir(exist_ok=True)
        s.meta.write_pdb(out / name / "gt.pdb", f["x_gt"])
        cases.append((name, f, s.meta))

    rows = []
    for run, rd, ckpt in zip(args.runs, run_dirs, ckpts):
        model, _ = build_model(rd, ckpt, device, args.set)
        print(f"{run}: {ckpt.name}", flush=True)
        for name, f, meta in cases:
            torch.manual_seed(args.seed)
            x = model.sample(f, num_samples=args.samples, steps=args.steps).float()
            am, gt = f["atom_mask"], f["x_gt"].float()
            lig = (f["is_ligand"][f["atom_to_conf"]] * am) > 0
            centre = torch.zeros_like(am, dtype=torch.bool)
            centre[f["conf_centre_atom"][(f["conf_mask"] * f["is_protein"]) > 0]] = True
            pocket = torch.zeros_like(am, dtype=torch.bool)
            pocket[f["conf_centre_atom"][(f["conf_mask"] * f["is_pocket"]) > 0]] = True
            lrmsd = rmsd(x, align(x, gt, am), lig)
            lig_rmsd = rmsd(x, align(x, gt, lig.float()), lig)
            prot_rmsd = rmsd(x, align(x, gt, centre.float()), centre)
            pocket_rmsd = rmsd(x, align(x, gt, pocket.float()), lig) if pocket.sum() >= 3 else torch.full_like(lrmsd, float("nan"))
            x_on_gt = rigid_align(gt[None].expand_as(x), x, am[None].expand(x.shape[0], -1).float())     # every sample on the ground truth
            (out / name / run).mkdir(exist_ok=True)
            texts = []
            for k in range(args.samples):
                texts.append(meta.to_pdb(x_on_gt[k]))
                (out / name / run / f"sample_{k:02d}.pdb").write_text(texts[-1])
                rows.append((name, run, k, float(lrmsd[k]), float(lig_rmsd[k]), float(prot_rmsd[k]), float(pocket_rmsd[k])))
            (out / name / f"{run}_all.pdb").write_text(to_models(texts))
        del model
        torch.cuda.empty_cache()

    with open(out / "metrics.tsv", "w") as fh:
        fh.write("case\trun\tsample\tlrmsd\tlig_rmsd\tprot_rmsd\tpocket_lrmsd\n")
        for r in rows:
            fh.write("\t".join(map(str, r[:3])) + "".join(f"\t{v:.3f}" for v in r[3:]) + "\n")
    lines = ["case\trun\tlrmsd mean\tlrmsd min\tsuccess<2A\tlig_rmsd mean\tprot_rmsd mean\tpocket_lrmsd mean\tpocket_lrmsd min\tlrmsd of every sample"]
    for name, _, _ in cases:
        for run in args.runs:
            v = np.array([r[3:] for r in rows if r[0] == name and r[1] == run])
            lines.append(f"{name}\t{run}\t{v[:, 0].mean():.2f}\t{v[:, 0].min():.2f}\t{(v[:, 0] < 2).mean():.0%}\t{v[:, 1].mean():.2f}\t{v[:, 2].mean():.2f}\t"
                         f"{v[:, 3].mean():.2f}\t{v[:, 3].min():.2f}\t" + " ".join(f"{a:.1f}" for a in v[:, 0]))
    (out / "summary.tsv").write_text("\n".join(lines) + "\n")
    print(f"\n{out}\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
