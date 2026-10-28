"""Structure metrics of sampled structures (validation): lower is better, except success / best_success."""
import torch
from rdkit import Chem

from Pomelo.models.loss import aligned_mse, masked_mean, rigid_align, smooth_lddt

SAMPLE_METRICS = ("lrmsd", "success", "best_success", "ligand_mse", "slddt", "within_slddt", "ligand_bond_error", "inter_clash")
_pt = Chem.GetPeriodicTable()
VDW_RADIUS = torch.tensor([_pt.GetRvdw(z) if z <= 118 else 2.0 for z in range(1, 129)], dtype=torch.float32)   # by the element index of ref_feat
ELEMENT_SLICE = slice(4, 132)       # the element one-hot in ref_feat


@torch.no_grad()
def sample_metrics(x: torch.Tensor, batch) -> dict:
    """x [S, N, 3] sampled structures (Angstrom), batch: the features of one structure (with or without the batch dimension) -> {name: scalar}: lrmsd (the ligand
    after superposing all atoms), success / best_success (< 2 A), ligand_mse (superposed on the ligand), slddt / within_slddt, ligand_bond_error (mean |d - d_gt|
    of the ligand bonds and angles), inter_clash (the share of inter-chain atom pairs closer than r_i + r_j - 0.4 A); the ligand metrics only with ligand atoms,
    the clash only with two or more chains"""
    b = {k: v[0] if v.dim() and v.shape[0] == 1 and batch["x_gt"].dim() == 3 else v for k, v in batch.items()}
    x_gt, am, a2c = b["x_gt"], b["atom_mask"], b["atom_to_conf"]
    S = x.shape[0]
    full = lambda t: t[None].expand(S, *t.shape)
    out = {}
    a, w = smooth_lddt(x, full(x_gt), full(am), full(a2c))
    out["slddt"], out["within_slddt"] = a.mean(), w.mean()
    is_lig = b["is_ligand"][a2c] * am
    if is_lig.sum() > 0:
        gt = rigid_align(x * am[..., None], full(x_gt), full(am))
        lrmsd = masked_mean(is_lig[None], (x - gt).square().sum(-1), dim=-1).sqrt()
        out["lrmsd"], out["success"], out["best_success"] = lrmsd.mean(), (lrmsd < 2).float().mean(), (lrmsd < 2).any().float()
        out["ligand_mse"] = aligned_mse(x, full(x_gt), full(am / 1000 + is_lig * 1000), full(is_lig)).mean()
        n = am.shape[0]
        bi, bj = b["bond_index"][:, 0], b["bond_index"][:, 1]
        bonds = torch.zeros(n, n, device=x.device).index_put_((bi, bj), b["bond_mask"].float(), accumulate=True)
        bonds = (bonds + bonds.T).clamp(max=1) * is_lig[:, None] * is_lig[None, :]
        if bonds.sum() > 0:
            angles = ((bonds @ bonds) > 0).float() * (1 - bonds) * (1 - torch.eye(n, device=x.device))
            mask = (bonds + angles).clamp(max=1)
            out["ligand_bond_error"] = masked_mean(mask[None], (torch.cdist(x, x) - torch.cdist(x_gt[None], x_gt[None])).abs(), dim=(-1, -2)).mean()
    asym = b["asym_id"][a2c]
    inter = (asym[:, None] != asym[None, :]).float() * am[:, None] * am[None, :]
    if inter.sum() > 0:
        radius = VDW_RADIUS.to(x.device)[b["ref_feat"][:, ELEMENT_SLICE].argmax(-1)]
        clash = (torch.cdist(x, x) < (radius[:, None] + radius[None, :] - 0.4)[None]).float()
        out["inter_clash"] = masked_mean(inter[None], clash, dim=(-1, -2)).mean()
    return out
