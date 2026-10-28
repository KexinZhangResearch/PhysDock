"""Pomelo: an alternative network for PhysDock, O(3)-equivariant by construction (rotations, translations and reflections), with typed features (0e, 0o, 1o, 1e), without
a pair representation. The same interface as PhysDock.models.model.PhysDock (forward(batch) -> {x_gt, x_denoised, x_hat, t_hat, stream_rms}, sample_diffusion);
data, diffusion, loss and training are PhysDock's. Configs: configs/pomelo (configs/train_pomelo.yaml).

  model.py       Pomelo: encoder, decoder and diffuser (Pomelo.from_config)
  model_v2.py    PomeloV2: atoms -> fragments -> conformers (network pomelo_v2, features.multiscale; PhysDock.data.multiscale)
  encoders.py    ConditionEncoder: PhysDock's features -> the frame-free conditions of the decoder, once per structure
  decoders.py    AllAtomDecoder: atom DiT -> pool -> token DiT -> unpool -> atom DiT, every stream all four kinds
  primitives/    the typed layers (geometry, irreps, attentions, alignment, relations, transformers, timestep_embeddings)
  kernels/       the Triton kernels (attention, packing, transition)
"""
from PhysDock.pomelo.model import Pomelo
