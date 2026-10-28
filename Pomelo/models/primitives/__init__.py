"""The layers of Pomelo, on the four kinds of features x0e, x0o [..., N, C], x1o, x1e [..., N, 3, C]:

  layers.py        EquivariantLinear, EquivariantRMSNorm, EquivariantNormLinear, GeometricProduct (the exchange between the kinds), EquivariantTransition (SwiGLU)
  attention.py     EquivariantAttention (one fused projection q | k | v | gates; triton or SDPA), Geometry, RoPE, the chain / entity codes
  transformers.py  Stack, EquivariantBlock, EquivariantTransformer
  geometry.py      batched gathers and scatters, Kabsch rotations, squash, signed volume
"""
from Pomelo.models.primitives.attention import EquivariantAttention, Geometry
from Pomelo.models.primitives.layers import EquivariantLinear, GeometricProduct, EquivariantNormLinear, EquivariantRMSNorm, EquivariantTransition
from Pomelo.models.primitives.transformers import EquivariantBlock, EquivariantTransformer, Stack
