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


class AdaptiveLossWeight(nn.Module):
    """EDM2's learned loss weighting (Karras et al. 2024, Analyzing and Improving the Training Dynamics of Diffusion Models, Eq. 21-22): every sample's loss
    L(s) is replaced by L(s) / exp(u(s)) + u(s), u a small MLP of the noise level s (Fourier features of ln(s) / 4 -> one number; initialised at 0). For a
    fixed L the minimiser is u(s) = ln E[L | s]: the weighted losses of every noise level are brought to ~1, so no noise level dominates the gradient
    (the uncertainty weighting of Kendall et al. over a continuum of tasks). The fixed EDM weight stays inside L; u corrects it where the network finds
    some noise levels easier or harder."""

    def __init__(self, channels: int = 128) -> None:
        super().__init__()
        self.register_buffer("freqs", torch.randn(channels) * 2 * torch.pi)          # fixed random Fourier features (EDM2: MPFourier)
        self.register_buffer("phases", torch.rand(channels) * 2 * torch.pi)
        self.linear = nn.Linear(channels, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """s [S] noise levels -> u(s) [S]"""
        c = torch.log(s.float()) / 4
        return self.linear(torch.cos(c[:, None] * self.freqs[None] + self.phases[None]) * 2 ** 0.5)[:, 0]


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
        adaptive_weight: EDM2's learned per-noise-level loss weight (AdaptiveLossWeight; its parameters train with the model): the per-sample total loss
            L_i / exp(u(s_i)) + u(s_i); the logged terms stay unweighted
        xm_k: the group size K of the group losses: the S samples come in groups of K consecutive ones that share the noise level (the model's noising,
            group_size, the same K). 1: off
        group_loss: how the samples of a group are trained on (xm_k > 1; only under gradients; the logged terms: every sample, comparable with xm_k 1):
            mode "xm": best-of-K (Explorative Modeling, Gladstone, Ji, Du 2026, arXiv 2607.27372): only the sample with the lowest weighted loss of every
                group is trained on (the loss minimiser is a data sample, not the mean of the modes)
            mode "grpo": group-relative weights (GRPO's advantage, on the regression losses of one denoising step, no trajectory): A_i =
                -(L_i - mean L) / max(std L, std_floor) within the group (clipped to +- adv_clip); every sample's loss weighted by w_i ~ max(A_i, 0)
                (normalised to the group size: the scale of an ordinary step), and, with repel > 0, the samples of negative advantage pushed apart from the
                group's winner by a hinge repel * |A_i| * max(0, margin - rmsd(x_i, x_win)) (the winner detached: a loser is moved off the winner's mode,
                never away from the data)
    """

    def __init__(self, sigma_data: float, weights, alpha_ligand: float, ligand_align_weight: float,
                 max_clamp_distance: float, distogram, align_grad: bool = True, lddt_backend: str = "torch", xm_k: int = 1,
                 adaptive_weight: bool = False, group_loss=None) -> None:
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
        self.xm_k = int(xm_k)
        g = dict(group_loss or {})
        self.group_mode = g.get("mode", "xm")
        if self.group_mode not in ("xm", "grpo"):
            raise ValueError(f"group_loss.mode must be xm or grpo, got {self.group_mode!r}")
        self.std_floor, self.adv_clip = float(g.get("std_floor", 0.02)), float(g.get("adv_clip", 3.0))
        self.repel, self.margin = float(g.get("repel", 0.0)), float(g.get("margin", 0.25))
        self.adaptive = AdaptiveLossWeight() if adaptive_weight else None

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
        per_sample = None
        if self.xm_k > 1 and torch.is_grad_enabled():
            if self.adaptive is not None:
                raise ValueError("adaptive_weight and xm_k > 1 together are not supported")
            if self.group_mode == "grpo":
                return self._grpo_forward(outputs, batch)
            per_sample = self.per_sample_terms(outputs, batch)           # best-of-K: train on the best sample of every group
            outputs = self._winners(outputs, per_sample)
        if self.adaptive is not None and torch.is_grad_enabled():
            return self._adaptive_forward(outputs, batch)
        terms = self.terms(outputs, batch)
        # a non-finite term is dropped from the sum (no gradient: torch.where would still send 0 * nan = nan back through it); one host check for all
        # the terms (the CPU waits for the GPU once per step)
        finite = torch.isfinite(torch.stack([t.detach().float() for t in terms.values()])).tolist() if terms else []
        for (name, loss), ok in zip(terms.items(), finite):
            logs[name] = per_sample[name].mean() if per_sample is not None else loss.detach().clone()   # (best-of-K: logged over every sample)
            if not ok:
                logging.warning(f"{name} is not finite, skipped")
                continue
            total = total + self.weights.get(name, 0.) * loss
        if not torch.is_tensor(total):                         # every term dropped: a zero loss outside the graph (the backward reaches no parameter)
            device = next(iter(terms.values())).device if terms else None
            total = torch.zeros((), device=device, requires_grad=True)
        logs["loss"] = total.detach().clone()
        return total, logs

    @torch.no_grad()
    def group_advantages(self, score: torch.Tensor):
        """score [S] (lower is better) in groups of xm_k -> (advantages A [S], the index of every group's best sample [G])"""
        k = self.xm_k
        sc = torch.nan_to_num(score.float(), nan=float("inf"), posinf=float("inf"))
        g = sc.view(-1, k)
        finite = torch.isfinite(g)
        mean = torch.where(finite, g, 0).sum(1, keepdim=True) / finite.sum(1, keepdim=True).clamp(min=1)
        var = torch.where(finite, (g - mean) ** 2, 0).sum(1, keepdim=True) / finite.sum(1, keepdim=True).clamp(min=1)
        std = var.sqrt().clamp(min=self.std_floor)
        adv = torch.where(finite, -(g - mean) / std, -self.adv_clip).clamp(-self.adv_clip, self.adv_clip)
        best = g.argmin(1) + torch.arange(g.shape[0], device=g.device) * k
        return adv.flatten(), best

    def _grpo_forward(self, outputs, batch):
        """the GRPO-style group loss (see group_loss): per-sample losses with gradient, weighted by the clipped positive group advantages (normalised to
        the group size), plus the repulsion of the negative-advantage samples from the group winner"""
        per = self.sample_terms(outputs, batch)                            # {name: [S]} with gradient
        logs = {k: v.detach().mean() for k, v in per.items()}
        total_i = sum(self.weights.get(k, 0.) * v for k, v in per.items())
        adv, best = self.group_advantages(total_i.detach())
        k = self.xm_k
        pos = adv.clamp(min=0).view(-1, k)
        w = pos / pos.sum(1, keepdim=True).clamp(min=1e-12) * k            # a group of equal samples (A = 0): every weight 1
        w = torch.where(pos.sum(1, keepdim=True) > 0, w, torch.ones_like(w)).flatten()
        ok = torch.isfinite(total_i)
        loss = (torch.where(ok, total_i, torch.zeros_like(total_i)) * w * ok).sum() / ok.sum().clamp(min=1)
        logs["grpo_weight_max"] = w.max().detach()
        if self.repel > 0:
            x = outputs["x_denoised"].float()
            am = batch["atom_mask"].float()
            win = best.repeat_interleave(k)                                 # the winner of every sample's group
            d = ((x - x[win].detach()).square().sum(-1) * am).sum(-1) / am.sum().clamp(min=1)
            rmsd = (d + 1e-8).sqrt()                                        # normalised units (sigma_data)
            neg = (-adv).clamp(min=0) * (torch.arange(x.shape[0], device=x.device) != win)
            rep = (neg * torch.relu(self.margin - rmsd)).sum() / ok.sum().clamp(min=1)
            loss = loss + self.repel * rep
            logs["grpo_repel"] = rep.detach()
        logs["loss"] = loss.detach()
        return loss, logs

    def _adaptive_forward(self, outputs, batch):
        """the loss with EDM2's learned weight: the per-sample weighted total of the terms, L_i / exp(u_i) + u_i, averaged over the samples"""
        per = self.sample_terms(outputs, batch)                            # {name: [S]} with gradient
        logs = {k: v.detach().mean() for k, v in per.items()}
        total_i = sum(self.weights.get(k, 0.) * v for k, v in per.items())
        ok = torch.isfinite(total_i)                                        # a non-finite sample is left out (no gradient through it)
        u = self.adaptive(outputs["t_hat"])
        weighted = torch.where(ok, total_i, torch.zeros_like(total_i)) * torch.exp(-u) + u
        total = (weighted * ok).sum() / ok.sum().clamp(min=1)
        logs["loss"] = (torch.where(ok, total_i, torch.zeros_like(total_i)).sum() / ok.sum().clamp(min=1)).detach()
        logs["adaptive_u_mean"] = u.detach().mean()
        return total, logs

    def sample_terms(self, outputs, batch) -> dict:
        """the loss terms of every sample {name: [S]} with gradient (their means are terms)"""
        with torch.autocast(batch["x_gt"].device.type, enabled=False):
            outputs = {k: v.float() for k, v in outputs.items() if torch.is_tensor(v)}
            x, x_gt, atom_mask = outputs["x_denoised"], outputs["x_gt"], batch["atom_mask"]
            real = (atom_mask > 0)[..., None]
            x, x_gt = torch.where(real, x, torch.zeros_like(x)), torch.where(real, x_gt, torch.zeros_like(x_gt))
            is_lig = batch["is_ligand"][batch["atom_to_token"]] * atom_mask
            w_t = edm_weight(outputs["t_hat"])
            out = {}
            if self.weights.get("x_mse"):
                out["x_mse"] = aligned_mse(x, x_gt, atom_mask * (1 + self.alpha_ligand * is_lig), atom_mask, self.align_grad) * w_t
            if self.weights.get("ligand_mse"):
                out["ligand_mse"] = aligned_mse(x, x_gt, atom_mask / self.ligand_align_weight + is_lig * self.ligand_align_weight, is_lig, self.align_grad) * w_t
            if self.weights.get("smooth_lddt") or self.weights.get("within_smooth_lddt"):
                args = (x * self.sigma_data, x_gt * self.sigma_data, atom_mask, batch["atom_to_conformer"], self.max_clamp_distance)
                if self.lddt_backend == "triton" and x.is_cuda:
                    from PhysDock.pomelo.kernels.lddt import smooth_lddt_samples
                    out["smooth_lddt"], out["within_smooth_lddt"] = smooth_lddt_samples(*args)
                else:
                    pairs = [smooth_lddt(x[i:i + 1] * self.sigma_data, *args[1:]) for i in range(x.shape[0])]
                    out["smooth_lddt"] = torch.stack([a for a, _ in pairs])
                    out["within_smooth_lddt"] = torch.stack([b for _, b in pairs])
            if self.weights.get("distogram"):
                raise ValueError("adaptive_weight does not support the distogram term (one prediction per structure)")
            return out

    @torch.no_grad()
    def per_sample_terms(self, outputs, batch) -> dict:
        """the loss terms of every sample {name: [S]} (no gradient; as terms, with the mean over the samples left out)"""
        with torch.autocast(batch["x_gt"].device.type, enabled=False):
            outputs = {k: v.float() for k, v in outputs.items() if torch.is_tensor(v)}
            x, x_gt, atom_mask = outputs["x_denoised"], outputs["x_gt"], batch["atom_mask"]
            real = (atom_mask > 0)[..., None]
            x, x_gt = torch.where(real, x, torch.zeros_like(x)), torch.where(real, x_gt, torch.zeros_like(x_gt))
            is_lig = batch["is_ligand"][batch["atom_to_token"]] * atom_mask
            w_t = edm_weight(outputs["t_hat"])
            out = {}
            if self.weights.get("x_mse"):
                out["x_mse"] = aligned_mse(x, x_gt, atom_mask * (1 + self.alpha_ligand * is_lig), atom_mask, False) * w_t
            if self.weights.get("ligand_mse"):
                out["ligand_mse"] = aligned_mse(x, x_gt, atom_mask / self.ligand_align_weight + is_lig * self.ligand_align_weight, is_lig, False) * w_t
            if self.weights.get("smooth_lddt") or self.weights.get("within_smooth_lddt"):
                args = (x * self.sigma_data, x_gt * self.sigma_data, atom_mask, batch["atom_to_conformer"], self.max_clamp_distance)
                if self.lddt_backend == "triton" and x.is_cuda:
                    from PhysDock.pomelo.kernels.lddt import smooth_lddt_per_sample
                    out["smooth_lddt"], out["within_smooth_lddt"] = smooth_lddt_per_sample(*args)
                else:                                                  # one sample at a time (the [S, N, N] tensors of all samples at once)
                    pairs = [smooth_lddt(x[i:i + 1] * self.sigma_data, *args[1:]) for i in range(x.shape[0])]
                    out["smooth_lddt"] = torch.stack([a for a, _ in pairs])
                    out["within_smooth_lddt"] = torch.stack([b for _, b in pairs])
            if self.weights.get("distogram"):
                raise ValueError("best-of-K (xm_k > 1) does not support the distogram term (one prediction per structure)")
            return out

    def _winners(self, outputs, per_sample) -> dict:
        """the outputs reduced to the best sample of every group of xm_k consecutive samples (the lowest weighted sum of the terms; a non-finite sample
        loses)"""
        score = sum(self.weights.get(k, 0.) * v for k, v in per_sample.items())
        score = torch.nan_to_num(score, nan=float("inf"), posinf=float("inf"))
        s = score.shape[0]
        if s % self.xm_k:
            raise ValueError(f"{s} samples do not split into groups of xm_k = {self.xm_k}")
        g = s // self.xm_k
        idx = score.view(g, self.xm_k).argmin(1) + torch.arange(g, device=score.device) * self.xm_k
        return {k: (v[idx] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == s and k != "x_gt" else v) for k, v in outputs.items()}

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
