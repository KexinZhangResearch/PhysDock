"""Pomelo: an O(3)-equivariant diffusion model of protein-ligand structures on three nested scales (atoms -> fragments -> conformers).

  configs.py   the configs (Pomelo/configs, Hydra)
  data/        the three-scale features, the dataset
  models/      the network, the flow matching, the loss
  training/    the Lightning module, the data module, EMA, Muon
  utils/       file helpers, matmul precision
  scripts/     train.py, sample_cases.py
"""
from Pomelo.models import Pomelo
