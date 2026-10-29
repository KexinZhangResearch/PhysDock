"""Triton kernels of Pomelo:

  attention.py   pomelo_attention: the equivariant attention (flash attention with the distance and the same-chain / same-entity terms computed in the kernel),
                 forward and backward, for samples of one structure each or of one structure
  pack.py        qkv_pack / out_unpack: q / k / v of the fused projection into heads (norms, RoPE, the positions) and the output back with the gates
  lddt.py        the smooth lDDT terms of the loss
  quaternion.py  the proper rotations of the Kabsch fits of the noisy features (Horn's quaternion by repeated squaring, in registers)
"""
from Pomelo.models.kernels.attention import pomelo_attention
from Pomelo.models.kernels.pack import out_unpack, qkv_pack

__all__ = ["pomelo_attention", "qkv_pack", "out_unpack"]
