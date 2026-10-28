"""Flow matching around the decoder network, on normalised coordinates x = x_Angstrom / sigma_data:

    z = (1 - t) x + t e,  e ~ N(0, I),  t in (0, 1)        the network predicts the velocity e - x: x_pred = z - t net(z)

The time comes from the noise-to-signal ratio s = t / (1 - t): in training ln(s) ~ N(mean, std^2) (as EDM), the sampler steps over a Karras grid of s. Every
noisy sample is centred, randomly rotated and shifted (the network is equivariant: the rotation changes nothing, it keeps the process that of the data).
The sampler: the probability-flow ODE of AF3 Alg. 18 (optional churn while s > gamma_min).
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class KarrasNoiseSchedule:
    """noise-to-signal ratios (s_max^(1/rho) + i/(N-1) (s_min^(1/rho) - s_max^(1/rho)))^rho, then 0"""
    s_min: float
    s_max: float
    rho: float

    def __call__(self, num_steps: int) -> torch.Tensor:
        if num_steps < 2:
            raise ValueError(f"num_steps must be at least 2, got {num_steps}")
        i = torch.arange(num_steps, dtype=torch.float32)
        s = (self.s_max ** (1 / self.rho) + i / (num_steps - 1) * (self.s_min ** (1 / self.rho) - self.s_max ** (1 / self.rho))) ** self.rho
        return torch.cat([s, torch.zeros_like(s[:1])])


@dataclass(frozen=True)
class LogNormalTimeSampler:
    """training noise-to-signal ratios: ln(s) ~ N(mean, std^2); min_of > 1: the smallest of min_of draws"""
    mean: float
    std: float
    min_of: int = 1

    def __call__(self, n: int, device) -> torch.Tensor:
        return torch.exp(torch.randn(self.min_of, n, device=device).amin(0) * self.std + self.mean)


@dataclass(frozen=True)
class SamplerSettings:
    """churn gamma_0 while the noise-to-signal ratio exceeds gamma_min, the noise scale of the churn, the Euler step scales (with / without churn) and the std of
    the random translation before every step (lengths in units of sigma_data)"""
    gamma_0: float
    gamma_min: float
    noise_scale: float
    step_scale: float
    ode_step_scale: float
    trans_scale: float


def random_rotation(n: int, device) -> torch.Tensor:
    """[n, 3, 3] uniform proper rotations"""
    q, r = torch.linalg.qr(torch.randn(n, 3, 3, device=device))
    q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))[:, None, :]
    return q * torch.sign(torch.linalg.det(q))[:, None, None]


def augment(x: torch.Tensor, mask: torch.Tensor, trans: float) -> torch.Tensor:
    """x [S, N, 3], mask [B, N] (B = S or 1): every sample centred on its real atoms, randomly rotated and shifted by N(0, trans^2), in float32"""
    x, m = x.float(), mask.float()
    x = x - (x * m[..., None]).sum(1, keepdim=True) / m.sum(-1)[:, None, None]
    x = x @ random_rotation(x.shape[0], x.device).transpose(-1, -2)
    return x + trans * torch.randn(x.shape[0], 1, 3, device=x.device)


class FlowMatching:
    """the process, its training noising and its sampler (the diffusion section of the model config)"""

    def __init__(self, time_sampler: dict, noise_schedule: dict, sampler: dict, trans_scale: float) -> None:
        self.time_sampler = LogNormalTimeSampler(**time_sampler)
        self.noise_schedule = KarrasNoiseSchedule(**noise_schedule)
        self.sampler = SamplerSettings(**sampler)
        self.trans_scale = trans_scale

    @staticmethod
    def noise_level(t: torch.Tensor) -> torch.Tensor:
        """the noise-to-signal ratio s = t / (1 - t)"""
        return t / (1 - t)

    @torch.no_grad()
    def noising(self, x: torch.Tensor, mask: torch.Tensor, n: int):
        """x [B, N, 3] clean (B = 1 or n), mask [B, N] -> z [n, N, 3] noised and augmented, t [n]"""
        s = self.time_sampler(n, x.device)
        t = s / (1 + s)
        z = (1 - t)[:, None, None] * x + t[:, None, None] * torch.randn(n, *x.shape[1:], device=x.device)
        return augment(z, mask, self.trans_scale), t

    def denoise(self, net, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """net(z) the velocity -> x_pred = z - t net(z)"""
        return z - t[:, None, None] * net(z)

    @torch.no_grad()
    def sample(self, net, mask: torch.Tensor, n: int, num_steps: int) -> torch.Tensor:
        """the probability-flow ODE from the prior: net(z) the velocity, mask [1, N] -> [n, N, 3] normalised coordinates"""
        cfg = self.sampler
        s_grid = self.noise_schedule(num_steps).to(mask.device)
        ts = s_grid / (1 + s_grid)
        x = ts[0] * torch.randn(n, mask.shape[-1], 3, device=mask.device)
        for t_cur, t_next in zip(ts[:-1], ts[1:]):
            x = augment(x, mask, cfg.trans_scale)
            s = t_cur / (1 - t_cur)
            if s > cfg.gamma_min and cfg.gamma_0 > 0:
                s_hat = s * (1 + cfg.gamma_0)
                t_hat = s_hat / (1 + s_hat)
                x = (x / (1 - t_cur) + cfg.noise_scale * torch.sqrt(s_hat ** 2 - s ** 2) * torch.randn_like(x)) * (1 - t_hat)
                scale = cfg.step_scale
            else:
                t_hat, scale = t_cur, (cfg.step_scale if s > cfg.gamma_min else cfg.ode_step_scale)
            th = torch.full((n,), float(t_hat), device=x.device)
            x_pred = self.denoise(net, x, th)
            x = x + scale * (t_next - t_hat) * (x - x_pred) / t_hat
        return x
