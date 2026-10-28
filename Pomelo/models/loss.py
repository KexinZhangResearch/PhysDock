"""The training loss: aligned MSE (EDM weighted), ligand-frame MSE and smooth lDDT (all pairs and within each conformer), on normalised coordinates.

Every sample has its ground truth: x_gt [B, N, 3] with the batch [B, ...], B = S (one sample of every structure) or 1 (every sample of one structure).
"""
import logging

import torch
import torch.nn as nn

from Pomelo.data.dataset import batched

PROCRUSTES_EPS = 1e-6


def edm_weight(s: torch.Tensor) -> torch.Tensor:
    """the EDM / AF3 loss weight of normalised coordinates (1 + s^2) / s^2 / 3 of the noise-to-signal ratio s [S] -> [S]"""
    return (s ** 2 + 1) / s ** 2 / 3


def masked_mean(mask, value, dim, eps=1e-9):
    mask = mask.expand(*value.shape)
    return torch.sum(mask * value, dim=dim) / (eps + torch.sum(mask, dim=dim))


class ProperProcrustes(torch.autograd.Function):
    """H [..., 3, 3] -> the proper rotation U D Vh of H = U S Vh (D = diag(1, 1, sign det(U Vh))), with the exact gradient in closed form (only s_j + e_ij s_i in
    the denominators: finite at equal singular values, where torch's SVD backward is not), kept at least PROCRUSTES_EPS relative to s_1"""

    @staticmethod
    def forward(ctx, H):
        U, S, Vh = torch.linalg.svd(H)
        d = torch.ones_like(S)
        d[..., -1] = torch.where(torch.det(U @ Vh) < 0, -1.0, 1.0)
        ctx.save_for_backward(U, S, Vh, d)
        return (U * d[..., None, :]) @ Vh

    @staticmethod
    def backward(ctx, G):
        U, S, Vh, d = ctx.saved_tensors
        M = U.transpose(-1, -2) @ G @ Vh.transpose(-1, -2)
        e = d[..., :, None] * d[..., None, :]
        den = S[..., None, :] + e * S[..., :, None]
        floor = PROCRUSTES_EPS * S[..., :1, None].clamp(min=torch.finfo(S.dtype).tiny)
        den = torch.where(den.abs() < floor, torch.where(den < 0, -floor, floor), den)
        K = d[..., None, :] * (M - e * M.transpose(-1, -2)) / den * (1 - torch.eye(3, dtype=M.dtype, device=M.device))
        return U @ K @ Vh


def rigid_align(x: torch.Tensor, x_gt: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """x_gt [S, N, 3] superposed on x [S, N, 3] by weighted Kabsch (proper), weights [S, N], in float32 (the gradient flows through the superposition)"""
    with torch.autocast(x.device.type, enabled=False):
        x, x_gt, w = x.float(), x_gt.float(), weights.float()[..., None]
        mu, mu_gt = (x * w).sum(1, keepdim=True) / w.sum(1, keepdim=True), (x_gt * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)
        h = ((x_gt - mu_gt) * w).transpose(-1, -2) @ (x - mu)
        r = ProperProcrustes.apply(h).transpose(-1, -2)
        return (x_gt - mu_gt) @ r.transpose(-1, -2) + mu


def aligned_mse(x, x_gt, align_weights, mse_mask, align_grad: bool = True) -> torch.Tensor:
    """the squared error of every sample after superposing its ground truth on it (the gradient through the superposition: its weights differ from those of the
    error) -> [S]"""
    with torch.set_grad_enabled(align_grad and torch.is_grad_enabled()):
        x_gt = rigid_align(x * (align_weights > 0)[..., None], x_gt, align_weights)
    return masked_mean(mse_mask, (x - x_gt).square().sum(-1), dim=-1)


def smooth_lddt(x, x_gt, atom_mask, atom_to_conf, cutoff: float = 15.):
    """1 - smooth lDDT (AF3 eq. 9) of every sample over the pairs i != j closer than the cutoff in the ground truth and over the pairs inside each conformer,
    in Angstrom -> ([S], [S])"""
    d = torch.cdist(x, x)
    d_gt = torch.cdist(x_gt, x_gt)
    n = x.shape[1]
    pairs = atom_mask[:, :, None] * atom_mask[:, None, :] * (1 - torch.eye(n, device=x.device, dtype=x.dtype))
    near = pairs * (d_gt < cutoff)
    same = pairs * (atom_to_conf[:, :, None] == atom_to_conf[:, None, :])
    delta = (d - d_gt).abs()
    eps = 0.25 * sum(torch.sigmoid(delta - c) for c in (0.5, 1.0, 2.0, 4.0))
    return masked_mean(near, eps, dim=(-1, -2)), masked_mean(same, eps, dim=(-1, -2))


class PomeloLoss(nn.Module):
    """the weighted sum of the terms; a non-finite term is left out of the sum (and logged).

    Args:
        sigma_data: the data scale (Angstrom) of the normalised coordinates
        weights: {x_mse, ligand_mse, smooth_lddt, within_smooth_lddt}
        alpha_ligand: the x_mse superposition weight of a ligand atom is 1 + alpha_ligand
        ligand_align_weight: ligand_mse superposes on the ligand (ligand atoms this weight, other atoms 1 / it)
        max_clamp_distance: the smooth lDDT pair cutoff (Angstrom)
        align_grad: the gradient through the superposition of the aligned MSE terms
        lddt_backend: "torch" or "triton" (Pomelo.models.kernels.lddt: the same terms without the [S, N, N] tensors)
    """

    def __init__(self, sigma_data: float, weights, alpha_ligand: float, ligand_align_weight: float, max_clamp_distance: float, align_grad: bool = True,
                 lddt_backend: str = "triton") -> None:
        super().__init__()
        if lddt_backend not in ("torch", "triton"):
            raise ValueError(f"lddt_backend must be torch or triton, got {lddt_backend!r}")
        self.sigma_data = sigma_data
        self.weights = dict(weights)
        self.alpha_ligand = alpha_ligand
        self.ligand_align_weight = ligand_align_weight
        self.max_clamp_distance = max_clamp_distance
        self.align_grad = align_grad
        self.lddt_backend = lddt_backend

    def terms(self, outputs, batch) -> dict:
        """the unweighted terms {name: scalar} (the means over the samples), in float32"""
        batch = batched(batch)
        with torch.autocast(batch["x_gt"].device.type, enabled=False):
            x = outputs["x_denoised"].float()
            S = x.shape[0]
            full = lambda t: t.expand(S, *t.shape[1:])                              # the ground truth of every sample
            atom_mask = full(batch["atom_mask"].float())
            real = (atom_mask > 0)[..., None]
            x = torch.where(real, x, torch.zeros_like(x))                            # (replaced, not multiplied: a nan at the padding cannot reach a term)
            x_gt = torch.where(real, full(outputs["x_gt"].float()), torch.zeros_like(x))
            is_lig = torch.gather(full(batch["is_ligand"].float()), 1, full(batch["atom_to_conf"])) * atom_mask
            w = edm_weight(outputs["t_hat"].float())
            terms = {}
            if self.weights.get("x_mse"):
                terms["x_mse"] = (aligned_mse(x, x_gt, atom_mask * (1 + self.alpha_ligand * is_lig), atom_mask, self.align_grad) * w).mean()
            if self.weights.get("ligand_mse"):
                align = atom_mask / self.ligand_align_weight + is_lig * self.ligand_align_weight
                terms["ligand_mse"] = (aligned_mse(x, x_gt, align, is_lig, self.align_grad) * w).mean()
            if self.weights.get("smooth_lddt") or self.weights.get("within_smooth_lddt"):
                lddt = smooth_lddt
                if self.lddt_backend == "triton" and x.is_cuda:
                    from Pomelo.models.kernels.lddt import smooth_lddt_samples as lddt
                a, b = lddt(x * self.sigma_data, x_gt * self.sigma_data, atom_mask, full(batch["atom_to_conf"]), self.max_clamp_distance)
                terms["smooth_lddt"], terms["within_smooth_lddt"] = a.mean(), b.mean()
            return terms

    def forward(self, outputs, batch):
        """outputs: x_gt [B, N, 3], x_denoised [S, N, 3], t_hat [S] (normalised); batch: the features [B, ...] -> (loss, {name: detached value})"""
        terms = self.terms(outputs, batch)
        finite = torch.isfinite(torch.stack([t.detach() for t in terms.values()])).tolist() if terms else []      # one host check for all the terms
        total, logs = 0., {}
        for (name, value), ok in zip(terms.items(), finite):
            logs[name] = value.detach()
            if not ok:
                logging.warning(f"{name} is not finite, skipped")
                continue
            total = total + self.weights.get(name, 0.) * value
        if not torch.is_tensor(total):
            total = torch.zeros((), device=outputs["x_denoised"].device, requires_grad=True)
        logs["loss"] = total.detach()
        return total, logs
