"""Training loss (PhysDock2 style): aligned MSE, ligand-frame MSE, smooth lDDT (all pairs and within each conformer)
and distogram. S = number of noisy samples; weights and settings come from configs/physdock/loss.yaml.

The model returns normalised coordinates (Angstrom / sigma_data) and noise levels. The MSE terms are computed on them
with the EDM weight in normalised form, (1 + t^2) / t^2 / 3 (= (t_A^2 + sigma^2) / (t_A sigma)^2 / 3 times the
squared error in Angstrom^2, the same value). Smooth lDDT and the distogram are defined on Angstrom distances and
get Angstrom coordinates.

Fixes w.r.t. the released PhysDock loss:
* distogram: padding tokens were counted (their pseudo-beta index 0 points at a real atom); now masked by token_mask
* smooth lDDT: atom self-pairs (always delta 0) were included and diluted the loss; now excluded (AF3)
* the MSE was clamped with torch.clamp(max=1e4), which silently zeroes the gradient of large losses; removed
"""
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from PhysDock.utils.tensor_utils import masked_mean, weighted_rigid_align


def edm_weight(t_hat: torch.Tensor) -> torch.Tensor:
    """EDM / AF3 loss weight of normalised coordinates (1 + t^2) / t^2 / 3; t_hat: [S] noise level -> [S]"""
    return (t_hat ** 2 + 1) / t_hat ** 2 / 3


def aligned_mse(x_denoised, x_gt, align_weights, mse_mask, align_grad: bool = True) -> torch.Tensor:
    """Squared error after superposing x_gt onto every sample, with the gradient through the superposition (PhysDock2): the superposition
    weights (1 + alpha_ligand on the ligand) differ from the uniform error weights, so the superposition is not the minimiser of the error and its
    gradient is not zero; detached (AF3), the 100-system overfit stalls at x_mse ~0.39 where this reaches 0.15 by step 1600.

    Args:
        x_denoised: [S, N_atom, 3]
        x_gt: [N_atom, 3]
        align_weights: [N_atom] weights of the superposition
        mse_mask: [N_atom] atoms averaged in the error
        align_grad: False: the superposition detached (AF3, the behaviour before the fix)

    Returns:
        [S] mean squared error per sample
    """
    with torch.set_grad_enabled(align_grad and torch.is_grad_enabled()):
        x_gt_aligned = weighted_rigid_align(x_denoised * (align_weights > 0)[..., None], x_gt, align_weights)
    sq = torch.norm(x_denoised - x_gt_aligned, dim=-1) ** 2
    return masked_mean(mse_mask[None], sq, dim=-1)


def smooth_lddt(x_denoised, x_gt, atom_mask, atom_to_conformer, max_clamp_distance: float = 15.):
    """1 - smooth lDDT (AF3 eq. 9) over atom pairs i != j closer than max_clamp_distance in the ground truth, and
    over the pairs inside each conformer (residue / ligand).

    Args:
        x_denoised: [S, N_atom, 3]
        x_gt: [N_atom, 3]
        atom_mask: [N_atom]
        atom_to_conformer: [N_atom]

    Returns:
        (all-pair loss, within-conformer loss), scalars
    """
    d_pred = torch.norm(x_denoised[..., None, :] - x_denoised[..., None, :, :], dim=-1)
    d_gt = torch.norm(x_gt[..., None, :] - x_gt[..., None, :, :], dim=-1)
    n = x_gt.shape[-2]
    pairs = atom_mask[:, None] * atom_mask[None, :] * (1 - torch.eye(n, device=x_gt.device, dtype=x_gt.dtype))
    near = (pairs * (d_gt < max_clamp_distance))[None]
    same_conf = (pairs * (atom_to_conformer[:, None] == atom_to_conformer[None, :]))[None]
    delta = (d_pred - d_gt[None]).abs()
    eps = 0.25 * (torch.sigmoid(-0.5 + delta) + torch.sigmoid(-1 + delta) + torch.sigmoid(-2 + delta)
                  + torch.sigmoid(-4 + delta))
    return masked_mean(near, eps, dim=(-1, -2)).mean(), masked_mean(same_conf, eps, dim=(-1, -2)).mean()


def distogram_loss(p_distogram, x_gt, token_mask, token_to_pseudo_beta_atom, min_bin: float, max_bin: float,
                   no_bins: int) -> torch.Tensor:
    """Cross-entropy of the binned pseudo-beta distances over real token pairs.

    Args:
        p_distogram: [N_token, N_token, no_bins] logits
        x_gt: [N_atom, 3]
        token_mask: [N_token]
        token_to_pseudo_beta_atom: [N_token]

    Returns:
        scalar
    """
    x = x_gt[token_to_pseudo_beta_atom]
    mask = token_mask[:, None] * token_mask[None, :]
    boundaries = torch.linspace(min_bin, max_bin, no_bins - 1, device=p_distogram.device) ** 2
    d2 = torch.sum((x[:, None] - x[None, :]) ** 2, dim=-1, keepdims=True)
    labels = F.one_hot(torch.sum(d2 > boundaries, dim=-1), no_bins)
    errors = -torch.sum(labels * F.log_softmax(p_distogram, dim=-1), dim=-1)
    return masked_mean(mask, errors, dim=(-1, -2))


class PhysDockLoss(nn.Module):
    """Weighted sum of the loss terms; a non-finite term is left out of the sum (logged as it is). Settings: configs/physdock/loss.yaml.

    Args:
        sigma_data: data scale (Angstrom) of the normalised model outputs (for the Angstrom-based terms)
        weights: {x_mse, ligand_mse, smooth_lddt, within_smooth_lddt, distogram} loss weights
        alpha_ligand: x_mse superposition weight of ligand atoms is 1 + alpha_ligand
        ligand_align_weight: ligand_mse superposes on the ligand (ligand atoms this weight, other atoms 1 / it)
        max_clamp_distance: smooth lDDT pair cutoff (Angstrom)
        distogram: {min_bin, max_bin, no_bins}
        align_grad: the gradient through the superposition of the aligned MSE terms (False: detached, as AF3)
        lddt_backend: "torch" or "triton" (PhysDock.pomelo.kernels.lddt: the same terms without the [S, N, N] tensors; configs/pomelo/loss.yaml)
    """

    def __init__(self, sigma_data: float, weights, alpha_ligand: float, ligand_align_weight: float,
                 max_clamp_distance: float, distogram, align_grad: bool = True, lddt_backend: str = "torch") -> None:
        super().__init__()
        self.sigma_data = sigma_data
        self.weights = dict(weights)
        self.alpha_ligand = alpha_ligand
        self.ligand_align_weight = ligand_align_weight
        self.max_clamp_distance = max_clamp_distance
        self.distogram = dict(distogram)
        self.align_grad = align_grad
        if lddt_backend not in ("torch", "triton"):
            raise ValueError(f"lddt_backend must be torch or triton, got {lddt_backend!r}")
        self.lddt_backend = lddt_backend

    def forward(self, outputs, batch):
        """
        Args:
            outputs: normalised x_gt [N_atom, 3], x_denoised [S, N_atom, 3], t_hat [S]; p_distogram [N_token, N_token, bins]
            batch: x_gt (Angstrom), atom_mask, atom_to_token, atom_to_conformer, is_ligand, token_mask,
                token_to_pseudo_beta_atom

        Returns:
            (loss, {name: detached value})
        """
        total = 0.
        logs = {}
        terms = self.terms(outputs, batch)
        # a non-finite term is dropped from the sum (no gradient: torch.where would still send 0 * nan = nan back through it); one host check for all
        # the terms (the CPU waits for the GPU once per step)
        finite = torch.isfinite(torch.stack([t.detach().float() for t in terms.values()])).tolist() if terms else []
        for (name, loss), ok in zip(terms.items(), finite):
            logs[name] = loss.detach().clone()
            if not ok:
                logging.warning(f"{name} is not finite, skipped")
                continue
            total = total + self.weights.get(name, 0.) * loss
        if not torch.is_tensor(total):                         # every term dropped: a zero loss outside the graph (the backward reaches no parameter)
            device = next(iter(terms.values())).device if terms else None
            total = torch.zeros((), device=device, requires_grad=True)
        logs["loss"] = total.detach().clone()
        return total, logs

    def terms(self, outputs, batch) -> dict:
        """Unweighted loss terms {name: scalar}, in float32 (arguments as forward)."""
        with torch.autocast(batch["x_gt"].device.type, enabled=False):
            outputs = {k: v.float() for k, v in outputs.items()}
            x, x_gt, atom_mask = outputs["x_denoised"], outputs["x_gt"], batch["atom_mask"]       # normalised
            # the padding is replaced, not multiplied by 0 (0 * nan = nan): whatever the network or the data holds there cannot reach a loss term
            real = (atom_mask > 0)[..., None]
            x, x_gt = torch.where(real, x, torch.zeros_like(x)), torch.where(real, x_gt, torch.zeros_like(x_gt))
            is_lig = batch["is_ligand"][batch["atom_to_token"]] * atom_mask          # real ligand atoms
            w_t = edm_weight(outputs["t_hat"])
            terms = {}
            if self.weights.get("x_mse"):
                align = atom_mask * (1 + self.alpha_ligand * is_lig)
                terms["x_mse"] = (aligned_mse(x, x_gt, align, atom_mask, self.align_grad) * w_t).mean()
            if self.weights.get("ligand_mse"):
                align = atom_mask / self.ligand_align_weight + is_lig * self.ligand_align_weight
                terms["ligand_mse"] = (aligned_mse(x, x_gt, align, is_lig, self.align_grad) * w_t).mean()
            if self.weights.get("smooth_lddt") or self.weights.get("within_smooth_lddt"):
                lddt = smooth_lddt
                if self.lddt_backend == "triton" and x.is_cuda:
                    from PhysDock.pomelo.kernels.lddt import smooth_lddt as lddt
                terms["smooth_lddt"], terms["within_smooth_lddt"] = lddt(
                    x * self.sigma_data, x_gt * self.sigma_data, atom_mask, batch["atom_to_conformer"], self.max_clamp_distance)
            if self.weights.get("distogram"):
                terms["distogram"] = distogram_loss(outputs["p_distogram"], x_gt * self.sigma_data, batch["token_mask"],
                                                    batch["token_to_pseudo_beta_atom"], **self.distogram)
            return terms
