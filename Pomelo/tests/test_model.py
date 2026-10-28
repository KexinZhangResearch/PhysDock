"""Pomelo on featurised training systems:

  equivariance   rotations and translations of the noisy sample; a reflection of the sample together with every reference (float64)
  batching       a batch of structures (one sample each) == every structure alone; one structure broadcast to its samples == the structure repeated
  padding        the padded training features == the unpadded ones on the real atoms; 0 at the padding
  references     the random frame of every fragment and conformer reference does not change the output
  precision      float32 (triton, SDPA) against float64; every parameter gets a gradient
  loss           the loss of a batch of structures == the mean of the losses of every structure alone (triton and torch lDDT)
"""
import copy
import random
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["6u5l__1__1.A__1.B", "6pbt__1__1.B__1.F", "2bkj__1__1.A_1.B__1.D_1.E", "6ktv__1__1.A__1.DA"]
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
needs_data = pytest.mark.skipif(not (ROOT / "data/v1/train_val").exists(), reason="needs data/v1")


def features(training=True, n=4, overrides=()):
    from Pomelo.configs import compose, to_dict
    from Pomelo.data import FeatureConfig, PomeloDataset
    cfg = compose("train", ["features.train_crop_ligand_centre=true", "features.train_use_pocket_ratio=1.0", "features.use_pocket=true",
                            "features.use_template=true", "features.train_use_template_ratio=1.0", "val_features.use_template=true", *overrides])
    fc = FeatureConfig(**to_dict(cfg.features if training else cfg.val_features))
    ds = PomeloDataset([str(ROOT / "data/v1/train_val" / f"{x}.pkl.gz") for x in NAMES[:n]], str(ROOT / "data/ccd_id_meta_data.pkl.gz"), fc, training=training)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    return [ds[i].features for i in range(n)], to_dict(cfg.loss)


def stack(fs, dtype=None):
    out = {k: torch.stack([f[k] for f in fs]).cuda() for k in fs[0]}
    return {k: v.to(dtype) if dtype is not None and v.is_floating_point() else v for k, v in out.items()}


def model(name="tiny", s=4):
    from Pomelo.configs import model_config
    from Pomelo import Pomelo
    torch.manual_seed(0)
    m = Pomelo.from_config(model_config(name, [f"model.num_augmentation_sample={s}"])).cuda()
    torch.manual_seed(5)
    for p in m.parameters():                                       # off the zero init of the gates and heads
        p.data.add_(torch.randn_like(p) * 0.02)
    for blk in m.blocks():
        if blk.attention.code_weight is not None:
            blk.attention.code_weight.data.zero_()                  # (the SDPA backend's chain codes are random per call)
    return m


def run(m, b, x, seed=7):
    torch.manual_seed(seed)
    return m.decoder(b, x, m.encode(b))


def f64(m):
    m = copy.deepcopy(m).double()
    m.set_attention_backend("math")
    return m


@cuda
@needs_data
def test_equivariance():
    fs, _ = features()
    m = f64(model())
    b = stack(fs, torch.float64)
    am = b["atom_mask"]
    x = torch.randn(4, *b["x_gt"].shape[1:], dtype=torch.float64, device="cuda") * am[..., None]
    o = run(m, b, x)
    q = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))[0].cuda()
    q = q * torch.det(q)
    assert (run(m, b, x @ q.T) - o @ q.T).abs().max() < 1e-10
    assert (run(m, b, x + torch.tensor([3.0, -2.0, 1.0], dtype=torch.float64, device="cuda") * am[..., None]) - o).abs().max() < 1e-10
    p = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64, device="cuda"))
    br = dict(b)
    for k in ("rs_ref", "ref_f_nbr", "ref_conf", "frag_ref_offset", "templ_pos", "bond_ref"):
        br[k] = b[k] @ p.T
    br["v_ref"] = -b["v_ref"]
    assert (run(m, br, x @ p.T) - o @ p.T).abs().max() < 1e-10


@cuda
@needs_data
def test_batching():
    fs, _ = features()
    m = f64(model())
    b = stack(fs, torch.float64)
    x = torch.randn(4, *b["x_gt"].shape[1:], dtype=torch.float64, device="cuda") * b["atom_mask"][..., None]
    o = run(m, b, x)
    for i in range(4):
        assert (run(m, {k: v[i:i + 1] for k, v in b.items()}, x[i:i + 1]) - o[i:i + 1]).abs().max() < 1e-10
    b1 = {k: v[:1] for k, v in b.items()}
    x1 = torch.randn(4, *b["x_gt"].shape[1:], dtype=torch.float64, device="cuda") * b1["atom_mask"][..., None]
    rep = {k: v[:1].expand(4, *v.shape[1:]).contiguous() for k, v in b.items()}
    assert (run(m, b1, x1) - run(m, rep, x1)).abs().max() < 1e-10


@cuda
@needs_data
def test_padding_and_references():
    from Pomelo.data.featurizer import random_rotation
    fs, _ = features(n=1)
    m = f64(model())
    b = stack(fs, torch.float64)
    na, nf, nc = (int(b[k].sum()) for k in ("atom_mask", "frag_mask", "conf_mask"))
    ne, nb = int(b["rs_mask"].sum()), int(b["bond_mask"].sum())
    rows = {**{k: na for k in ("x_gt", "atom_mask", "atom_to_frag", "atom_to_conf", "atom_feat", "v_ref", "nbr3", "has3", "ref_f_nbr", "ref_conf", "atom_rs",
                               "ref_feat")},
            **{k: nf for k in ("frag_mask", "frag_to_conf", "frag_feat", "frag_ref_offset")}, **{k: ne for k in ("rs_frag", "rs_atom", "rs_ref", "rs_mask")},
            **{k: nb for k in ("bond_index", "bond_feat", "bond_ref", "bond_mask")},
            **{k: 2 * nb for k in ("edge_src", "edge_dst", "edge_feat", "edge_mask", "edge_cross_frag", "edge_cross_conf")}}
    cut = {k: v[:, :rows.get(k, nc)] for k, v in b.items()}
    x = torch.randn(3, *b["x_gt"].shape[1:], dtype=torch.float64, device="cuda") * b["atom_mask"][..., None]
    o = run(m, b, x)
    assert (run(m, cut, x[:, :na]) - o[:, :na]).abs().max() < 1e-10
    assert o[:, na:].abs().max() == 0
    rot = lambda q, v: torch.einsum("gnij,gnj->gni", q, v)
    qf = torch.from_numpy(random_rotation(b["frag_mask"].shape[1]))[None].cuda()
    qc = torch.from_numpy(random_rotation(b["conf_mask"].shape[1]))[None].cuda()
    g = lambda q, idx: torch.gather(q, 1, idx[..., None, None].expand(*idx.shape, 3, 3))
    a2f, bi, bj = b["atom_to_frag"], b["bond_index"][..., 0], b["bond_index"][..., 1]
    br = dict(b)
    br["rs_ref"] = rot(g(qf, b["rs_frag"]), b["rs_ref"]) + 3.0
    br["ref_f_nbr"], br["frag_ref_offset"] = rot(g(qf, a2f), b["ref_f_nbr"]), rot(qf, b["frag_ref_offset"])
    br["bond_ref"] = torch.stack([rot(g(qf, torch.gather(a2f, 1, bi)), b["bond_ref"][..., 0, :]), rot(g(qf, torch.gather(a2f, 1, bj)), b["bond_ref"][..., 1, :])], -2)
    br["ref_conf"] = rot(g(qc, b["atom_to_conf"]), b["ref_conf"])
    assert (run(m, br, x) - o).abs().max() < 1e-10


@cuda
@needs_data
def test_precision_and_gradients():
    from Pomelo.models.loss import PomeloLoss
    fs, loss_cfg = features()
    m = model("base")
    b = stack(fs)
    x = torch.randn(4, *b["x_gt"].shape[1:], device="cuda") * b["atom_mask"][..., None]
    m64 = f64(m)
    ref = run(m64, {k: v.double() if v.is_floating_point() else v for k, v in b.items()}, x.double())
    for backend in ("triton", "math"):
        m.set_attention_backend(backend)
        with torch.no_grad():
            o = run(m, b, x)
        assert float((o.double() - ref).abs().max() / ref.abs().max()) < 3e-2           # TF32
    m.set_attention_backend("triton")
    loss, _ = PomeloLoss(**loss_cfg)(m(b), b)
    loss.backward()
    assert not [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().max()) == 0]


@cuda
@needs_data
def test_loss_batch_of_structures():
    from Pomelo.models.loss import PomeloLoss
    fs, loss_cfg = features()
    b = stack(fs)
    x_gt = b["x_gt"] / 16.0
    x = (x_gt + 0.1 * torch.randn_like(x_gt)) * b["atom_mask"][..., None]
    out = {"x_gt": x_gt, "x_denoised": x, "t_hat": torch.full((4,), 0.7, device="cuda")}
    for backend in ("triton", "torch"):
        lf = PomeloLoss(**{**loss_cfg, "lddt_backend": backend})
        terms = lf.terms(out, b)
        each = [lf.terms({"x_gt": x_gt[i:i + 1], "x_denoised": x[i:i + 1], "t_hat": out["t_hat"][i:i + 1]}, {k: v[i:i + 1] for k, v in b.items()})
                for i in range(4)]
        for k, v in terms.items():
            assert abs(float(v) - float(torch.stack([e[k] for e in each]).mean())) < 1e-5 * max(1.0, abs(float(v))), (backend, k)
