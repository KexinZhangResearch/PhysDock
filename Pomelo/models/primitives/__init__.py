"""The layers of Pomelo, on scalars s [..., N, even + odd] and vectors v [..., N, 3, polar + axial]:

  layers.py        Irreps, EquivariantLinear, RMSNorm, NormLinear, GeometricProduct (the exchange between the kinds), Transition (SwiGLU)
  attention.py     EquivariantAttention (one fused projection q | k | v | gates; triton or SDPA), Geometry, RoPE, the chain / entity codes
  transformers.py  Stack, EquivariantBlock, EquivariantTransformer
  geometry.py      batched gathers and scatters, Kabsch rotations, squash, signed volume
"""
from Pomelo.models.primitives.attention import EquivariantAttention, Geometry
from Pomelo.models.primitives.layers import EquivariantLinear, GeometricProduct, Irreps, NormLinear, RMSNorm, Transition
from Pomelo.models.primitives.transformers import EquivariantBlock, EquivariantTransformer, Stack
