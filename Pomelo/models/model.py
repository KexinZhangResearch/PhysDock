"""Pomelo: an O(3)-equivariant diffusion model of protein-ligand structures on three nested scales, atoms -> fragments (rigid groups) -> conformers (residues,
ligand molecules), without a pair representation and without a time input (flow matching).

Coordinates are normalised here and only here: the diffused structure is x_gt / sigma_data, the loss works on normalised coordinates, and sampled
structures are scaled back by sigma_data.

The batch: the features of Pomelo.data with a leading batch dimension B (one structure without it gets [None]). The noisy samples S = num_augmentation_sample:
B = 1 (S samples of one structure, its conditions broadcast) or B = S (one sample of every structure).
"""
import torch
import torch.nn as nn

from Pomelo.data.dataset import batched
from Pomelo.models.decoder import Decoder
from Pomelo.models.diffusion import FlowMatching
from Pomelo.models.encoder import Encoder


class Pomelo(nn.Module):
    """Built from the model config (configs/model/*.yaml).

    Args:
        num_augmentation_sample: noisy samples per training step (S)
        encoder, decoder: Encoder / Decoder arguments
        diffusion: the flow matching settings (Pomelo.models.diffusion), in normalised units
        sigma_data: data scale (Angstrom); x_normalised = x_Angstrom / sigma_data
        backend: the attention: "triton" (Pomelo.models.kernels) or "torch" (SDPA)
    """

    def __init__(self, num_augmentation_sample: int, encoder, decoder, diffusion, sigma_data: float, backend: str = "torch") -> None:
        super().__init__()
        self.num_augmentation_sample = num_augmentation_sample
        self.sigma_data = sigma_data
        self.diffuser = FlowMatching(**diffusion)
        self.encoder = Encoder(**encoder)
        self.decoder = Decoder(**decoder)
        self.set_attention_backend(backend if backend == "triton" else "math")

    @classmethod
    def from_config(cls, cfg) -> "Pomelo":
        from Pomelo.configs import to_dict
        return cls(**to_dict(cfg))

    def forward(self, batch):
        """a training step -> x_gt [B, Na, 3], x_denoised [S, Na, 3], x_hat [S, Na, 3] (the noisy input), t_hat [S] (the noise-to-signal ratio) (normalised)"""
        b = batched(batch)
        S, B = self.num_augmentation_sample, b["x_gt"].shape[0]
        if B not in (1, S):
            raise ValueError(f"a batch of {B} structures for {S} noisy samples: 1 or {S}")
        x_gt = b["x_gt"] / self.sigma_data
        cond = self.encode(b)
        z, t = self.diffuser.noising(x_gt, b["atom_mask"], S)
        x_denoised = self.diffuser.denoise(lambda x: self.decoder(b, x, cond), z, t)
        return {"x_gt": x_gt, "x_denoised": x_denoised, "x_hat": z, "t_hat": self.diffuser.noise_level(t)}

    def encode(self, b):
        """the encoder in float32 under any autocast (once per structure, read by every sample: its gradients the sums over them)"""
        with torch.autocast(b["x_gt"].device.type, enabled=False):
            return self.encoder({k: v.float() if v.is_floating_point() and v.dtype != torch.float64 else v for k, v in b.items()})

    @torch.no_grad()
    def sample(self, batch, num_samples: int = 5, steps: int = 200) -> torch.Tensor:
        """structures of one system -> [num_samples, Na, 3] Angstrom"""
        b = batched(batch)
        if b["x_gt"].shape[0] != 1:
            raise ValueError("sample takes one structure")
        cond = self.encode(b)
        return self.diffuser.sample(lambda x: self.decoder(b, x, cond), b["atom_mask"], num_samples, steps) * self.sigma_data

    # Muon (Pomelo.training.muon): the weight matrices that stay with AdamW
    ADAMW_PREFIXES = ("encoder.atom.linear.", "encoder.frag.linear.", "encoder.conf.linear.",                 # the projections of raw features
                      "decoder.linear_noisy.", "decoder.to_frag.linear_noisy.", "decoder.to_conf.linear_noisy.",
                      "decoder.head_atom.", "decoder.head_frag.", "decoder.head_conf.")                         # the output heads
    ADAMW_SUFFIXES = ("attention.code_weight",)

    @staticmethod
    def adamw_parameter(name: str, p: torch.Tensor) -> bool:
        """a weight matrix optimised by AdamW under Muon: the projections of raw features, the heads, per-head scalars, any matrix with a side below 16"""
        return name.startswith(Pomelo.ADAMW_PREFIXES) or name.endswith(Pomelo.ADAMW_SUFFIXES) or min(p.shape) < 16

    def blocks(self):
        return [blk for t in self.decoder.transformers() for blk in t.blocks]

    def set_attention_backend(self, atom: str = "math", other: str = None) -> None:
        """the backend of the atom attentions and of the fragment and conformer ones: "triton" or an SDPA backend ("math", "efficient")"""
        other = atom if other is None else other
        d = self.decoder
        for t, backend in ((d.atom_down, atom), (d.atom_up, atom), (d.frag_down, other), (d.frag_up, other), (d.conf_trunk, other)):
            for blk in t.blocks:
                blk.attention.backend = backend

    REGIONS = ("embed", "down_to_frag", "down_to_conf", "up_to_frag", "up_to_atom", "velocity")

    def prepare_training(self, compile: bool = True, checkpoint: bool = False) -> None:
        """torch.compile of the training step region by region (as PhysDock.training.compile): one compiled call shared by all the blocks (their parameters
        graph inputs: one graph per scale) and the parts of the decoder between the transformers as regions of their own (the encoder stays eager: its
        message passing is a sparse matrix product, once per structure); static shapes (the
        crops are padded). checkpoint: the blocks activation-checkpointed. Only calls with gradients run compiled (validation and sampling stay eager)."""
        from Pomelo.models.primitives import transformers
        stacks = self.decoder.transformers()
        for t in stacks:
            t.checkpoint = checkpoint
        if not compile:
            return
        torch._dynamo.config.inline_inbuilt_nn_modules = True                 # parameters as graph inputs: the blocks share graphs
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        call = torch.compile(transformers.call, dynamic=False)
        checkpointed = torch.compile(transformers.checkpointed, dynamic=False)
        for t in stacks:
            t.call = call
            t.checkpointed = checkpointed

        def wrap(owner, name):
            # a float32 region: autocast is switched off outside the compiled function (torch 2.6: an autocast(enabled=False) inside a compiled function
            # holds in its forward only, its backward runs the matrix products in the outer float16 and overflowed at the loss scale)
            eager = getattr(owner, name)
            compiled = torch.compile(eager, dynamic=False)

            def region(*args):
                if not torch.is_grad_enabled():
                    return eager(*args)
                with torch.autocast(args[0].device.type if torch.is_tensor(args[0]) else "cuda", enabled=False):
                    return compiled(*args)
            setattr(owner, name, region)
        for name in self.REGIONS:
            wrap(self.decoder, name)
