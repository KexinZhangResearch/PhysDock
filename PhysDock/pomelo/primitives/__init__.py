"""The typed layers of Pomelo, bottom up:

geometry.py   the kinds of features ("0e", "0o", "1o", "1e"), their products (dot, cross, signed volume, scale), squash, the O(3) checker
irreps.py     feature sets {kind: tensor}: TypedLinear, TypedRMSNorm, NormLinear, the product terms, the names of the representations (atom_0e, frag_1o, ...)
scatter.py    batched gathers and scatters between the scales and over the bonds (the structures [G, ...], the samples [S, ...], G = S or 1)
alignment.py  batched proper Kabsch rotations of reference frames into the frame of a noisy sample
attention.py  Attention: the typed attention (one fused projection q | k | v | gates; triton or SDPA), RoPE, the chain / entity codes
blocks.py     GeometricProduct, Transition, Block (Peri-LN, plain), Stack
"""
