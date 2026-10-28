"""Triton kernels of Pomelo (PhysDock.pomelo), separate from PhysDock's own (PhysDock.models.kernels):

  attention.py   pomelo_attention: the typed attention of the blocks (flash attention with the distance term and the same-chain / same-entity terms computed in
                 the kernel), forward and backward, for samples of one structure each or of one structure
  pack.py        qkv_pack / out_unpack: the q / k / v of the fused projection into heads (norms, RoPE, the positions) and the output back with the gates
  lddt.py        the smooth lDDT terms of the loss (one ground truth for every sample, or one per sample)

Switched on by the model config (backend: triton); the torch path stays the reference (tests/test_pomelo.py).
"""
from PhysDock.pomelo.kernels.attention import pomelo_attention

__all__ = ["pomelo_attention"]
