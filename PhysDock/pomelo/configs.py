"""The size and settings of Pomelo's network. Everything outside the network (sigma_data, the diffusion, the number of noisy samples, the loss, the data) is PhysDock's own
config (configs/model/mini_p2.yaml and configs/train.yaml), used unchanged."""
import dataclasses
from dataclasses import dataclass

from PhysDock.pomelo.primitives.irreps import Mult


@dataclass
class Config:
    mult_a: Mult = None             # atom stream (PhysDock c_a 128)
    mult_s: Mult = None             # token stream (PhysDock c_s 512)
    heads_atom: int = 4             # PhysDock: channels / 32
    heads_token: int = 16
    n_atom_blocks: int = 3          # the local atom DiT before and after the token trunk (PhysDock mini_p2: 3 + 3)
    n_token_blocks: int = 12        # the global token trunk (PhysDock mini_p2: Pairformer 8 + token DiT 6; here one trunk, no pair representation)
    t_dim: int = 256                # PhysDock's TimestepEmbeddings
    atom_product_channels: int = 16 # channels of every product of the GeometricProduct of an atom / token block
    token_product_channels: int = 32
    rope_res: int = 12              # RoPE frequencies of the residue index / of the chain index on the 0e channels of a head (q, k)
    rope_chain: int = 4
    centroid_length: float = 16.0   # the input vector x - centroid squashed at this length (units of 4 A)
    direction_length: float = 8.0   # the direction messages squashed at this length (units of 4 A)
    zero_gates: bool = True         # the AdaLN gates start at about 0 (AdaLN-Zero, as PhysDock)
    ligand_graph: bool = True       # the bond graph of the ligands as atom features (PhysDock.pomelo.relations): RWSE, the bonds of every edge feature, message passing
    rwse_steps: int = 16            # RWSE: the return probabilities after 1 .. rwse_steps steps
    bond_mp_rounds: int = 2         # rounds of the message passing along the bonds (0: none)
    chain_codes: int = 16           # the same chain / the same entity as columns of q and k (random orthonormal codes of this size, exact up to this many chains /
                                    # entities; 0: none); the chain index stays in the RoPE (rope_chain)
    head_mult_a: Mult = None        # the channels of every kind in one attention head (q, k, v), independent of the stream (PhysDock.pomelo.primitives.attentions;
    head_mult_s: Mult = None        # None: the stream's / heads, the layout of mini / tiny)
    hidden_align: Mult = None       # TypedTransition: every hidden width rounded to a multiple of this per kind (None: round(8 / 3 C))
    sigma_data_conformer: float = 4.0   # Angstrom: the scale of the reference conformers (ligands: coordinate std ~3 A, radius of gyration ~4 A; residues ~1.3 / 2 A);
                                        # Pomelo / SingleTrack: keep 4, the unit of the positions of the DiT

    def __post_init__(self):
        self.mult_a = dict(self.mult_a or {"0e": 128, "0o": 32, "1o": 32, "1e": 16})
        self.mult_s = dict(self.mult_s or {"0e": 512, "0o": 64, "1o": 64, "1e": 32})


# hardware-aligned layout (mini_aligned): every attention head 64 wide (0e 32 + 0o 8 + 1o 3 x 4 + 1e 3 x 4; the positions one of the 1o value channels), the
# output of the attention and its gate multiples of 64, the hidden widths of the transitions multiples of 64 (0e) / 16 (the rest)
HEAD_64 = {"0e": 32, "0o": 8, "1o": 4, "1e": 4}
HIDDEN_ALIGN = {"0e": 64, "0o": 16, "1o": 16, "1e": 16}

PRESETS = {
    "mini": Config(),                                                                                     # the scale of PhysDock mini_p2
    "mini_aligned": Config(head_mult_a=HEAD_64, head_mult_s=HEAD_64, hidden_align=HIDDEN_ALIGN),         # mini, every width aligned (see HEAD_64)
    "tiny": Config(mult_a={"0e": 64, "0o": 16, "1o": 16, "1e": 8}, mult_s={"0e": 128, "0o": 32, "1o": 32, "1e": 16}, heads_atom=4, heads_token=4,
                   n_atom_blocks=1, n_token_blocks=2, t_dim=128, atom_product_channels=8, token_product_channels=8, rope_res=6, rope_chain=2),
    "tiny_aligned": Config(mult_a={"0e": 64, "0o": 16, "1o": 16, "1e": 16}, mult_s={"0e": 128, "0o": 32, "1o": 32, "1e": 16}, heads_atom=2, heads_token=4,
                           n_atom_blocks=1, n_token_blocks=2, t_dim=128, atom_product_channels=16, token_product_channels=16, rope_res=12, rope_chain=4,
                           head_mult_a=HEAD_64, head_mult_s=HEAD_64, hidden_align=HIDDEN_ALIGN),
}


def ratio_preset(head: Mult, heads_atom: int = 4, heads_token: int = 16, aligned: bool = True, **kw) -> Config:
    """one ratio of the kinds from the head to the streams and the hidden layers: every attention head `head` (power-of-two channels per kind, 64 numbers wide), the
    atom stream heads_atom heads of it, the token stream heads_token heads (the streams = heads x head: the attention reads and writes them without a change of
    ratio), the transition hidden widths 8/3 of every kind (aligned); the RoPE frequencies fill the 0e channels of a head (3 / 8 residue, 1 / 8 chain)"""
    head = dict(head)
    return Config(mult_a={k: heads_atom * c for k, c in head.items()}, mult_s={k: heads_token * c for k, c in head.items()}, heads_atom=heads_atom,
                  heads_token=heads_token, head_mult_a=head, head_mult_s=head, hidden_align=HIDDEN_ALIGN if aligned else None,
                  rope_res=3 * head["0e"] // 8, rope_chain=head["0e"] // 8, **kw)


# the ablation of the ratios of the kinds (64-wide heads, every kind a power of two): 0e / 0o / 1o / 1e channels of a head
RATIOS = {"r8211": {"0e": 32, "0o": 8, "1o": 4, "1e": 4},          # scalars 62% of the numbers (as mini)
          "r16141": {"0e": 32, "0o": 2, "1o": 8, "1e": 2},         # 53%: more polar vectors
          "r1111": {"0e": 8, "0o": 8, "1o": 8, "1e": 8},           # 25%: every kind the same
          "r4181": {"0e": 8, "0o": 2, "1o": 16, "1e": 2}}          # 16%: mostly polar vectors
# 6:1:2:1 (logs/train/ratio_*: the ablation of the ratios; scripts/diagnose/pomelo_step.py: the speeds): every head 0e 24, 0o 4, 1o 8, 1e 4 = 64 numbers (44 % scalars),
# the same ratio in the atom and the token streams (4 / 16 heads of it: atoms 96 / 16 / 32 / 16, tokens 384 / 64 / 128 / 64) and in the attention. 50.7M parameters.
HEAD_6121 = {"0e": 24, "0o": 4, "1o": 8, "1e": 4}
RATIO_HEADS = {"r8211": (4, 16), "r16141": (4, 16), "r1111": (8, 32), "r4181": (8, 32)}   # heads (atoms, tokens): ~70M parameters each (75 / 71 / 70 / 73M)
PRESETS.update({name: ratio_preset(h, *RATIO_HEADS[name]) for name, h in RATIOS.items()})
PRESETS.update({name + "_tiny": ratio_preset(h, 2, 2, n_atom_blocks=1, n_token_blocks=2, t_dim=128) for name, h in RATIOS.items()})
PRESETS["r6121"] = ratio_preset(HEAD_6121, 4, 16, aligned=False)                            # the chosen ratio (the hidden widths: 8/3 of every kind, as the ablation)
PRESETS["r6121_tiny"] = ratio_preset(HEAD_6121, 2, 2, aligned=False, n_atom_blocks=1, n_token_blocks=2, t_dim=128)


def preset(name_or_dict) -> Config:
    """a preset by name, or a Config from a dict (the overrides of a preset: {"preset": "mini", "n_token_blocks": 8, ...}; or {"head": {kind: channels per head}, ...}:
    ratio_preset, the streams heads x head, every kind the same ratio in the streams and the attention, plain 8/3 hidden widths)"""
    if isinstance(name_or_dict, Config):
        return name_or_dict
    if isinstance(name_or_dict, str):
        return dataclasses.replace(PRESETS[name_or_dict])
    d = dict(name_or_dict)
    if "head" in d:
        head = {k: int(v) for k, v in dict(d.pop("head")).items()}
        return ratio_preset(head, d.pop("heads_atom", 4), d.pop("heads_token", 16), aligned=False, **d)
    return dataclasses.replace(PRESETS[d.pop("preset", "mini")], **d)
