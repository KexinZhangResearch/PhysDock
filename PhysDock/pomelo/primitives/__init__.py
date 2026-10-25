"""The typed layers of Pomelo, bottom up (torch only).

geometry.py             the kinds of features ("0e", "0o", "1o", "1e"), their products (dot, cross, signed volume, scale), the O(3) checker, group means of a structure
irreps.py               feature sets {kind: tensor}: TypedLinear, TypedNorm, NormLinear, Gate, GeometricProduct (the exchange between the kinds), and the helpers add / mask_rows
attentions.py           GlobalAttention: the typed attention of a batch of noisy samples (one SDPA call), RoPE, the distance term and the direction messages
alignment.py            proper Kabsch rotations of the reference conformers and of the template into the frame of a noisy sample
relations.py            pair relations as single features: the bond graph of the ligands (RWSE, message passing), the chain / entity codes
transformers.py         TypedTransition, TypedDiTBlock, TypedDiT
timestep_embeddings.py  TimestepEmbeddings
"""
