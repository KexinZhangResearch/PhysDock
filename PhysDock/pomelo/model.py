"""Pomelo model: encoder (ConditionEncoder), decoder (AllAtomDecoder) and diffuser, with the interface of PhysDock's model (PhysDock.models.model.PhysDock), so that
PhysDock's training (PhysDockLitModule, the data module, PhysDockLoss, the EMA, the optimiser and its schedule) and its sampler run it unchanged:
forward(batch) -> {x_gt, x_denoised, x_hat, t_hat, stream_rms}, sample_diffusion(batch, ...).

What is PhysDock's: the diffuser (PhysDock.models.diffusion, built from the `diffusion` section of the model config: flow matching only for Pomelo (type
linear), the training noise-to-signal ratio ln s ~ N(-1.2, 1.5^2), the
noising of num_augmentation_sample samples with PhysDock's random rotation and translation, the preconditioning, the AF3 sampler). What is Pomelo's: the encoder
(PhysDock.pomelo.encoders) and the decoder (PhysDock.pomelo.decoders). The random rotation of the noising is kept: for an equivariant network it changes nothing, and it
keeps the training process the same as PhysDock's.
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from PhysDock.models.diffusion import build_diffuser
from PhysDock.pomelo.decoders import AllAtomDecoder
from PhysDock.pomelo.encoders import ConditionEncoder
from PhysDock.pomelo.primitives.transformers import TypedTransition


class Pomelo(nn.Module):
    """Built from the model config (configs/pomelo/model/*.yaml; sigma_data from configs/pomelo/global.yaml). Encoder and decoder have PhysDock's names
    ``diffusion_conditioning`` and ``dit``.

    Args:
        num_augmentation_sample: noisy samples per structure in training
        encoder, decoder: ConditionEncoder / AllAtomDecoder arguments
        diffusion: diffusion settings (see PhysDock/models/diffusion.py), in normalised units
        sigma_data: data scale (Angstrom); x_normalised = x_Angstrom / sigma_data
        backend: "torch" or "triton": the attention kernels of PhysDock.pomelo.kernels (the TypedTransition kernel is slower than compiled torch: opt-in,
            set_kernel_backend)
        xm_k: the noisy samples in groups of xm_k that share the noise level and differ in the noise (and the augmentation): the groups of the group
            loss of PhysDockLoss (best-of-K, xm_k); 1: off
    """

    def __init__(self, num_augmentation_sample: int, encoder, decoder, diffusion, sigma_data: float, backend: str = "torch", xm_k: int = 1) -> None:
        super().__init__()
        if backend not in ("torch", "triton"):
            raise ValueError(f"backend must be torch or triton, got {backend!r}")
        self.num_augmentation_sample = num_augmentation_sample
        self.sigma_data = sigma_data
        if num_augmentation_sample % xm_k:
            raise ValueError(f"num_augmentation_sample {num_augmentation_sample} is not a multiple of xm_k {xm_k}")
        self.xm_k = xm_k
        if diffusion.get("type") != "linear":                # Pomelo trains flow matching only (PhysDock keeps EDM: PhysDock.models.model)
            raise ValueError(f"Pomelo supports diffusion.type linear (flow matching) only, got {diffusion.get('type')!r}")
        self.diffuser = build_diffuser(diffusion)
        self.diffusion_conditioning = ConditionEncoder(**encoder)
        self.dit = AllAtomDecoder(**decoder)
        self.kernel_backend = backend
        if backend == "triton":
            self.set_attention_backend("triton", "triton")

    @classmethod
    def from_config(cls, cfg) -> "Pomelo":
        """Model from a model config (DictConfig of configs/pomelo/model/*.yaml or a plain dict)."""
        from PhysDock.configs import to_dict
        return cls(**to_dict(cfg))

    def forward(self, batch):
        """Training step on one (padded) structure.

        Returns (coordinates and noise levels normalised by sigma_data):
            x_gt [N_atom, 3] target, x_denoised [S, N_atom, 3], x_hat [S, N_atom, 3] noisy input, t_hat [S] noise level, stream_rms [3];
            S = num_augmentation_sample
        """
        x_gt = batch["x_gt"] / self.sigma_data
        conds = self.dit.condition(batch, self.encode(batch))
        z, t = self.diffuser.noising(x_gt, batch["atom_mask"], self.num_augmentation_sample, self.xm_k if self.training else 1)
        x_denoised = self.diffuser.denoise(self.dit, batch, z, t, conds)
        return {"x_gt": x_gt, "x_denoised": x_denoised, "x_hat": z, "t_hat": self.diffuser.noise_level(t), "stream_rms": self.stream_rms(conds)}

    def encode(self, batch):
        """the encoder in float32 (TF32 matmuls) under any autocast: it runs once per structure (a small share of the step), and its outputs are read by
        every noisy sample, so their gradients are sums over the samples (measured: ~1e3, 1e4 times the gradients inside the DiT blocks; under float16 they
        set the loss scale and the blocks underflowed; PhysDock.pomelo.decoders.full_precision)"""
        with torch.autocast(batch["x_gt"].device.type, enabled=False):
            return self.diffusion_conditioning({k: v.float() if torch.is_tensor(v) and v.is_floating_point() and v.dtype != torch.float64 else v
                                                for k, v in batch.items()})

    @torch.no_grad()
    def stream_rms(self, conds) -> torch.Tensor:
        """[3] root mean square of the real entries of the 0e atom and token conditions, 0 (no pair representation): the diagnostic of PhysDock.stream_rms"""
        am, tm = conds["atom_mask"][:, None], conds["token_mask"][:, None]
        rms = lambda x, m: ((x.float() ** 2 * m).sum() / (m.sum() * x.shape[-1])).sqrt()
        return torch.stack([rms(conds["a"]["0e"], am), rms(conds["s"]["0e"], tm), torch.zeros((), device=am.device)])

    @torch.no_grad()
    def sample_diffusion(self, batch, num_sample: int = 5, steps: int = 200, **guidance) -> torch.Tensor:
        """PhysDock's sampler (AF3 Alg. 18 with the settings of the diffusion config).

        Args:
            batch: features of one structure
            num_sample, steps: number of structures, denoising steps
            guidance: the ligand guidance arguments of PhysDock.sample_diffusion (MMFF relaxation, reference poses): accepted and ignored (not wired in)

        Returns:
            [num_sample, N_atom, 3] Angstrom
        """
        conds = self.dit.condition(batch, self.encode(batch))
        x = self.diffuser.sample(self.dit, batch, conds, batch["atom_mask"], num_sample, steps)
        return x * self.sigma_data

    # Muon (PhysDock.training.muon): the weight matrices that stay with AdamW
    ADAMW_PREFIXES = ("diffusion_conditioning.linear_c.", "diffusion_conditioning.linear_target_feat.", "diffusion_conditioning.linear_key_res_feat.",
                      "diffusion_conditioning.linear_flags_s.", "diffusion_conditioning.linear_esm.", "dit.linear_noisy.", "dit.linear_templ.",          # the input projections of raw features
                      "dit.product_r.", "dit.linear_r.", "dit.linear_r_token.")                                    # the output heads (the 1o displacement)
    ADAMW_SUFFIXES = ("attention.code_weight", "linear_dist.weight")                                               # per-head scalars of the logit terms

    @staticmethod
    def adamw_parameter(name: str, p: torch.Tensor) -> bool:
        """True: this weight matrix is optimised by AdamW under Muon: the input projections of raw features (one-hot / flags / geometric inputs with a few
        columns), the output heads, the per-head weights of the distance and chain terms, and any matrix with a side below 16 (no meaningful
        orthogonalisation)"""
        return name.startswith(Pomelo.ADAMW_PREFIXES) or name.endswith(Pomelo.ADAMW_SUFFIXES) or min(p.shape) < 16

    REGIONS = ("inputs", "to_tokens", "to_atoms", "heads")         # the parts of the decoder between the DiTs (compiled as regions of their own)

    def blocks(self):
        """every TypedDiTBlock: atom DiT encoder, token DiT, atom DiT decoder"""
        return [*self.dit.atom_dit_encoder.blocks, *self.dit.token_dit.blocks, *self.dit.atom_dit_decoder.blocks]

    def set_kernel_backend(self, backend: str = "triton") -> None:
        """the backend of the TypedTransitions (PhysDock.pomelo.kernels.transition): "torch" or "triton" """
        for module in self.modules():
            if isinstance(module, TypedTransition):
                module.backend = backend

    def set_attention_backend(self, atom: str = "math", token: str = "math") -> None:
        """the backend of the atom and of the token attentions: an SDPA backend of PhysDock.pomelo.primitives.attentions.BACKENDS or "triton" """
        for block in [*self.dit.atom_dit_encoder.blocks, *self.dit.atom_dit_decoder.blocks]:
            block.attention.backend = atom
        for block in self.dit.token_dit.blocks:
            block.attention.backend = token

    def prepare_training(self, compile: bool = True, checkpoint_blocks: bool = False, cuda_graphs: bool = False) -> None:
        """every DiT block: torch.compile (static shapes: PhysDock pads the crop), optionally inside activation checkpointing (less memory, one more forward), used while
        gradients are on (validation and sampling, other numbers of samples, stay eager); the encoder and the parts of the decoder between the DiTs (the input
        geometry, pool / unpool, the heads) compiled as regions of their own. cuda_graphs: the regions as CUDA graphs (torch.compile mode "reduce-overhead"):
        one launch per region instead of hundreds of small kernels from Python"""
        def wrap(owner, name, compiled, checkpointed=False):
            eager = getattr(owner, name)

            def forward(*args):
                if not torch.is_grad_enabled():
                    return eager(*args)
                return checkpoint(compiled, *args, use_reentrant=False) if checkpointed else compiled(*args)
            setattr(owner, name, forward)
        mode = "reduce-overhead" if cuda_graphs else None
        self.cuda_graphs = compile and cuda_graphs                  # the training step then starts with torch.compiler.cudagraph_mark_step_begin (PhysDockLitModule)
        if compile:
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        for block in self.blocks():
            wrap(block, "forward", torch.compile(block.forward, dynamic=False, mode=mode) if compile else block.forward, checkpoint_blocks)
        if compile:
            wrap(self.diffusion_conditioning, "forward", torch.compile(self.diffusion_conditioning.forward, dynamic=False))
            for name in self.REGIONS:
                wrap(self.dit, name, torch.compile(getattr(self.dit, name), dynamic=False, mode=mode))
