"""Pomelo: an O(3)-equivariant network for PhysDock on three nested scales (atoms -> fragments -> conformers), typed features (0e, 0o, 1o, 1e), no pair
representation, no time input; PhysDock's interface (forward(batch) -> {x_gt, x_denoised, x_hat, t_hat, stream_rms}, sample_diffusion). Data: the three-scale
features of PhysDock.data.multiscale; diffusion, loss and training are PhysDock's. Configs: configs/pomelo (configs/train_pomelo.yaml).

  model.py       Pomelo: encoder, decoder and diffuser
  encoder.py     Encoder: the scalar conditions of the three scales, once per structure
  decoder.py     Decoder: the U-Net of block stacks over atoms, fragments and conformers, per noisy sample
  primitives/    the typed layers: irreps (TypedLinear, TypedRMSNorm), attention, blocks (GeometricProduct, Transition, Block, Stack), alignment, scatter, geometry
  kernels/       the Triton kernels (attention, q / k / v packing, smooth lDDT)
"""
from PhysDock.pomelo.model import Pomelo
