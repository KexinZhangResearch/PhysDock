"""Pomelo's network.

  model.py       Pomelo: encoder, decoder and the flow matching
  encoder.py     Encoder: the scalar conditions of the three scales, once per structure
  decoder.py     Decoder: the U-Net of equivariant transformers over atoms, fragments and conformers, per noisy sample
  diffusion.py   FlowMatching: noising, denoising, the sampler
  loss.py        PomeloLoss
  primitives/    the equivariant layers
  kernels/       the Triton kernels
"""
from Pomelo.models.model import Pomelo
