"""Pomelo: an O(3)-equivariant network for PhysDock on three nested scales, atoms -> fragments (the rigid groups of PhysDock.data.rigid_groups) -> conformers
(residues, ligand molecules), with typed features (0e, 0o, 1o, 1e), without a pair representation and without a time input (flow matching), and PhysDock's
interface (forward(batch) -> {x_gt, x_denoised, x_hat, t_hat, stream_rms}, sample_diffusion), so that PhysDock's training (PhysDockLitModule, the loss, the EMA,
the optimiser) and sampler run it.

  encoder   PhysDock.pomelo.encoder.Encoder: the scalar conditions of the three scales, once per structure
  decoder   PhysDock.pomelo.decoder.Decoder: the U-Net of block stacks, per noisy sample
  diffuser  PhysDock.models.diffusion (flow matching only, type linear)

The batch: the features of PhysDock.data.multiscale with a leading batch dimension B (a batch of B structures), or without (one structure: [None] added). The
noisy samples S = num_augmentation_sample: B = 1 (S samples of one structure, its conditions broadcast) or B = S (one sample of every structure).
"""
import torch
import torch.nn as nn

from PhysDock.models.diffusion import build_diffuser
from PhysDock.pomelo.decoder import Decoder
from PhysDock.pomelo.encoder import Encoder


def batched(batch) -> dict:
    """the features with a leading batch dimension (one structure without one: [None] added)"""
    if batch["x_gt"].dim() == 3:
        return batch
    return {k: v[None] if torch.is_tensor(v) else v for k, v in batch.items()}


class Pomelo(nn.Module):
    """Built from the model config (configs/pomelo/model/*.yaml).

    Args:
        num_augmentation_sample: noisy samples per training step (S)
        encoder, decoder: Encoder / Decoder arguments
        diffusion: diffusion settings (PhysDock/models/diffusion.py; type linear), in normalised units
        sigma_data: data scale (Angstrom); x_normalised = x_Angstrom / sigma_data
        backend: the attention: "triton" (PhysDock.pomelo.kernels) or "torch" (SDPA)
    """

    def __init__(self, num_augmentation_sample: int, encoder, decoder, diffusion, sigma_data: float, backend: str = "torch") -> None:
        super().__init__()
        if backend not in ("torch", "triton"):
            raise ValueError(f"backend must be torch or triton, got {backend!r}")
        if diffusion.get("type") != "linear":
            raise ValueError(f"Pomelo trains flow matching only (diffusion.type linear), got {diffusion.get('type')!r}")
        self.num_augmentation_sample, self.sigma_data = num_augmentation_sample, sigma_data
        self.diffuser = build_diffuser(diffusion)
        self.encoder = Encoder(**encoder)
        self.decoder = Decoder(**decoder)
        self.kernel_backend = backend
        self.cuda_graphs = False
        if backend == "triton":
            self.set_attention_backend("triton", "triton")

    @classmethod
    def from_config(cls, cfg) -> "Pomelo":
        from PhysDock.configs import to_dict
        return cls(**to_dict(cfg))

    def forward(self, batch):
        """a training step on a batch of structures (see the module docstring) -> x_gt [B, Na, 3], x_denoised [S, Na, 3], x_hat [S, Na, 3] (the noisy input),
        t_hat [S] (the noise level), stream_rms [3] (coordinates and noise levels normalised by sigma_data)"""
        b = batched(batch)
        S, B = self.num_augmentation_sample, b["x_gt"].shape[0]
        if B not in (1, S):
            raise ValueError(f"a batch of {B} structures for {S} noisy samples: 1 (S samples of one structure) or {S} (one sample each)")
        x_gt = b["x_gt"] / self.sigma_data
        conds = self.encode(b)
        z, t = self.diffuser.noising(x_gt, b["atom_mask"], S)
        x_denoised = self.diffuser.denoise(self.decoder, b, z, t, conds)
        return {"x_gt": x_gt, "x_denoised": x_denoised, "x_hat": z, "t_hat": self.diffuser.noise_level(t), "stream_rms": self.stream_rms(conds, b)}

    def encode(self, b):
        """the encoder in float32 (TF32 matmuls) under any autocast: once per structure, read by every noisy sample (its gradients the sums over them)"""
        with torch.autocast(b["x_gt"].device.type, enabled=False):
            return self.encoder({k: v.float() if torch.is_tensor(v) and v.is_floating_point() and v.dtype != torch.float64 else v for k, v in b.items()})

    @torch.no_grad()
    def stream_rms(self, conds, b) -> torch.Tensor:
        """[3] the root mean square of the real entries of the 0e conditions of the atoms, the conformers and the fragments"""
        rms = lambda x, m: ((x.float() ** 2 * m[..., None]).sum() / (m.sum() * x.shape[-1])).sqrt()
        return torch.stack([rms(conds["atom_0e"], b["atom_mask"]), rms(conds["conf_0e"], b["token_mask"]), rms(conds["frag_0e"], b["fragment_mask"])])

    @torch.no_grad()
    def sample_diffusion(self, batch, num_sample: int = 5, steps: int = 200, **guidance) -> torch.Tensor:
        """PhysDock's sampler (the settings of the diffusion config) on one structure -> [num_sample, Na, 3] Angstrom; guidance: PhysDock's ligand guidance
        arguments, accepted and ignored"""
        b = batched(batch)
        if b["x_gt"].shape[0] != 1:
            raise ValueError("sample_diffusion takes one structure")
        conds = self.encode(b)
        return self.diffuser.sample(self.decoder, b, conds, b["atom_mask"][0], num_sample, steps) * self.sigma_data

    # Muon (PhysDock.training.muon): the weight matrices that stay with AdamW
    ADAMW_PREFIXES = ("encoder.atom.linear_feat.", "encoder.frag.linear_feat.", "encoder.conf.linear_feat.",               # the projections of raw features
                      "decoder.linear_noisy_atom.", "decoder.down_to_frag.linear_noisy.", "decoder.down_to_conf.linear_noisy.",
                      "decoder.head_atom.", "decoder.head_frag.", "decoder.head_conf.")                                    # the output heads
    ADAMW_SUFFIXES = ("attention.code_weight",)

    @staticmethod
    def adamw_parameter(name: str, p: torch.Tensor) -> bool:
        """True: a weight matrix optimised by AdamW under Muon (the projections of raw features, the heads, per-head scalars, any matrix with a side below 16)"""
        return name.startswith(Pomelo.ADAMW_PREFIXES) or name.endswith(Pomelo.ADAMW_SUFFIXES) or min(p.shape) < 16

    def blocks(self):
        return [blk for st in self.decoder.stacks() for blk in st.blocks]

    def set_attention_backend(self, atom: str = "math", token: str = "math") -> None:
        """the backend of the atom attentions and of the fragment and conformer attentions: an SDPA backend of PhysDock.pomelo.primitives.attention.BACKENDS or
        "triton" """
        d = self.decoder
        for st, be in ((d.atom_down, atom), (d.atom_up, atom), (d.frag_down, token), (d.frag_up, token), (d.conf_stack, token)):
            for blk in st.blocks:
                blk.attention.backend = be

    REGIONS = ("inputs", "down_frag", "down_conf", "up_frag", "up_atom", "heads")      # the parts of the decoder between the stacks

    def prepare_training(self, compile: bool = True, checkpoint_blocks: bool = False, cuda_graphs: bool = False) -> None:
        """every block of the stacks torch.compile'd (static shapes: the crop is padded) and optionally activation-checkpointed, while gradients are on; the
        encoder and the regions of the decoder between the stacks compiled as regions of their own. cuda_graphs: the blocks and regions as CUDA graphs (mode
        "reduce-overhead"; the training step then starts with torch.compiler.cudagraph_mark_step_begin, PhysDockLitModule)"""
        mode = "reduce-overhead" if cuda_graphs else None
        self.cuda_graphs = compile and cuda_graphs
        if compile:
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        for st in self.decoder.stacks():
            st.prepare(compile, checkpoint_blocks, mode)
        if not compile:
            return

        def wrap(owner, name, mode_):
            eager = getattr(owner, name)
            compiled = torch.compile(eager, dynamic=False, mode=mode_)
            setattr(owner, name, lambda *args: compiled(*args) if torch.is_grad_enabled() else eager(*args))
        wrap(self.encoder, "forward", None)
        for name in self.REGIONS:
            wrap(self.decoder, name, mode)
