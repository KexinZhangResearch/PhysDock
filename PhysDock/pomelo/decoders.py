"""The decoder of Pomelo (AllAtomDecoder), multi-scale as PhysDock's AllAtomDecoder and SimpleFold (atom encoder -> pool to tokens -> token trunk -> unpool -> atom decoder), parity-equivariant,
without a pair representation and without pair biases (as SimpleFold: the capacity is in the token trunk):

  atom DiT encoder / decoder  no_blocks_atom TypedDiTBlocks each, global attention over all atoms (as PhysDock's atom DiTs)
  token DiT                   no_blocks_dit TypedDiTBlocks, global attention over all tokens
  RoPE (residue index, chain) on the 0e channels of q and k, the distance of the noisy sample in the logits (w_h(t)), the direction messages: the positions of the attentions are
  the noisy atoms (atom blocks) and the mean of the atoms of every token (token blocks)

It works on a batch of noisy samples of one structure, x_in [B, N_atom, 3] (PhysDock's decoder interface: forward(batch, x_in, t_in, conds)), with the conditions of
PhysDock.pomelo.encoders.ConditionEncoder shared by the samples. Every stream holds the four kinds 0e (scalar), 0o (pseudoscalar), 1o (polar vector), 1e (axial vector).

The vectors of the inputs (every one squashed: bounded):
  atoms   1o  x - conformer centre, x - token centre, x - mean of the bonded neighbours, x - centroid (the noisy sample); R_k (r - conformer centre), R_k (r - neighbour mean)
              (the reference conformer, rotated into the frame of the sample by the proper Kabsch rotation R_k of its conformer, PhysDock.pomelo.primitives.alignment)
          1e  the cross products (x - neighbour mean) x (x - conformer centre), (x - neighbour mean) x (x - token centre), R_k (r - neighbour mean) x R_k (r - centre)
          0o  V_x: the signed volume of the neighbour triple of every atom in the noisy sample;  0e  V_ref * V_x (does the sample have the hand of the reference?), |x - token centre|
  tokens  1o  R_c (template - its chain centre), R_c (next - this), R_c (previous - this) (the template, rotated by the proper Kabsch rotation of its chain onto the token centres of the sample)
          1e  their cross product (the normal of the local template frame)

The exchange between the kinds (s -> s), in every block: GeometricProduct (all products of two kinds up to l = 1 and the signed volume, within a row), the attention (q . k over
all kinds, values of every kind, direction messages: across the rows), TypedTransition (the vector channels gated by the scalars); each behind a typed AdaLN-Zero of the time.
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from PhysDock.pomelo.primitives import geometry as G
from PhysDock.pomelo.primitives.alignment import kabsch, rotate
from PhysDock.pomelo.primitives.geometry import masked_group_mean, pad_rows, signed_volume
from PhysDock.pomelo.primitives.irreps import Feats, GeometricProduct, Mult, NormLinear, TypedLinear, TypedNorm, add
from PhysDock.pomelo.primitives.timestep_embeddings import TimestepEmbeddings
from PhysDock.pomelo.primitives.transformers import TypedDiT

GEOM = 4.0                      # the normalised coordinates (sigma_data = 16 Angstrom) times 4: positions in units of 4 Angstrom


def _f32(h: Feats) -> Feats:
    return {k: v.to(torch.promote_types(v.dtype, torch.float32)) for k, v in h.items()}


class full_precision:
    """the region in float32 (TF32 matmuls) under any autocast, its float inputs promoted. The parts of the decoder between the DiTs run here: they are the
    per-structure condition projections (computed once, read by every noisy sample: their gradient is the sum over the samples) and the narrow projections
    that write the residual streams directly (their output gradient is the gradient of the whole stream). Under float16 these gradients are 1e3 - 1e4 times
    those inside the DiT blocks (measured: 60 / 39 against <= 0.2), more than one float16 loss scale can serve: the scale fell to ~1 by step 5000 and the
    gradients of the blocks underflowed (relative error 13%, encoder 64%). They are a few % of the FLOPs."""

    def __init__(self, device_type: str = "cuda") -> None:
        self.ctx = torch.autocast(device_type, enabled=False)

    def __enter__(self):
        return self.ctx.__enter__()

    def __exit__(self, *exc):
        return self.ctx.__exit__(*exc)


def _stream(h: Feats) -> Feats:
    """the residual streams of the DiTs in at least float32 (under half autocast the linear layers give float16, and the stream of the token DiT grows past
    the float16 range during training: the adds of the residual updates in float32; the matrix products still read float16)"""
    return {k: v.to(torch.promote_types(v.dtype, torch.float32)) for k, v in h.items()}


def pool_tokens(pool: torch.Tensor, h: Feats) -> Feats:
    """the mean over the real atoms of every token: pool [Nt, Na], h {kind: [B, Na, ...]} -> [B, Nt, ...]"""
    return {k: torch.einsum("ta,ba...->bt...", pool, v) for k, v in h.items()}


def broadcast(h: Feats, b: int) -> Feats:
    return {k: v.expand(b, *v.shape) for k, v in h.items()}


class AllAtomDecoder(nn.Module):
    """atom DiT -> pool to tokens -> token DiT -> unpool -> atom DiT (see the module docstring). Pre-/post-conditioning (c_in, c_skip, c_out) is done by the diffuser.

    Args:
        c_a, c_s: channels of every kind of the atom / token stream
        c_t: time embedding channels
        c_head_atom, c_head_token: channels of every kind in one attention head of the atom / token blocks (None: the stream's / heads)
        no_heads_atom, no_heads_token: attention heads
        no_blocks_atom: blocks of the atom DiT encoder and of the atom DiT decoder
        no_blocks_dit: blocks of the token DiT
        c_product_atom, c_product_token: channels of every product of the GeometricProduct of an atom / token block
        hidden_align: TypedTransition: every hidden width a multiple of this per kind (None: round(8 / 3 C))
        rope_res, rope_chain: RoPE frequencies of the residue index / of the chain index on the 0e channels of a head
        chain_codes: size of the chain / entity codes (as the encoder's)
        centroid_length: the input vector x - centroid squashed at this length (units of 4 A)
        direction_length: the direction messages squashed at this length (units of 4 A)
        zero_gates: the AdaLN gates start at 0 (AdaLN-Zero, as PhysDock)
        noise_conditioning: False: the network does not see the noise level (Sun, Jiang, Zhao, He 2025, "Is Noise Conditioning Necessary for Denoising
            Generative Models?"): the time embedding is a learned constant, so the AdaLN shift / scale / gate and the distance weights w_h of every block
            are learned constants; the noise level is left to be inferred from the noisy input (the diffuser, its preconditioning and the loss weights
            are unchanged)
        peri_ln: the output of every sublayer of the DiT blocks normalised before its gate (Peri-LN, TypedDiTBlock): bounded updates
        adaln: False: the simplified network without AdaLN and without any time input (TypedDiTBlock adaln; implies noise_conditioning False)
    """

    def __init__(self, c_a: Mult, c_s: Mult, c_t: int = 256, c_head_atom: Mult = None, c_head_token: Mult = None, no_heads_atom: int = 4,
                 no_heads_token: int = 16, no_blocks_atom: int = 3, no_blocks_dit: int = 12, c_product_atom: int = 16, c_product_token: int = 32,
                 hidden_align: Mult = None, rope_res: int = 9, rope_chain: int = 3, chain_codes: int = 16, centroid_length: float = 16.0,
                 direction_length: float = 8.0, zero_gates: bool = True, peri_ln: bool = False, noise_conditioning: bool = True,
                 adaln: bool = True) -> None:
        super().__init__()
        ma, ms = dict(c_a), dict(c_s)
        self.centroid_length = centroid_length
        sa, ss = {k: ma[k] for k in G.SCALAR_KINDS}, {k: ms[k] for k in G.SCALAR_KINDS}
        block = dict(c_t=c_t, rope_res=rope_res, rope_chain=rope_chain, direction_length=direction_length, chain_codes=chain_codes, hidden_align=hidden_align,
                     zero_gates=zero_gates, peri_ln=peri_ln, adaln=adaln)
        atom = dict(mult=ma, no_heads=no_heads_atom, c_product=c_product_atom, c_head=c_head_atom, **block)
        self.noise_conditioning = noise_conditioning and adaln
        self.adaln = adaln
        if not adaln:                                          # no time input at all: the blocks ignore t
            pass
        elif self.noise_conditioning:
            self.time_embedder = TimestepEmbeddings(c_t)
        else:                                                  # no noise input: one learned "time embedding" for every noise level
            self.time_const = nn.Parameter(torch.zeros(c_t))
        self.linear_cond_a = NormLinear(sa, sa)                                                # the atom conditions (0e, 0o)
        self.linear_cond_s_to_a = NormLinear(ss, sa, bias=False)                               # + the token conditions broadcast to the atoms (PhysDock: s -> a)
        self.linear_noisy = TypedLinear({"0e": 2, "0o": 1, "1o": 6, "1e": 3}, ma, bias=False)               # the noisy sample and the reference conformer
        self.linear_templ = TypedLinear({"1o": 3, "1e": 1}, {"1o": ms["1o"], "1e": ms["1e"]}, bias=False)     # the template
        self.atom_dit_encoder = TypedDiT(no_blocks_atom, **atom)
        self.norm_downscale, self.linear_downscale = TypedNorm(ma), TypedLinear(ma, ms)        # PhysDock: silu(linear_downscale(x)), mean over the token
        self.linear_cond_s = NormLinear(ss, ss)
        self.token_dit = TypedDiT(no_blocks_dit, mult=ms, no_heads=no_heads_token, c_product=c_product_token, c_head=c_head_token, **block)
        self.linear_upscale = NormLinear(ms, ma)
        self.atom_dit_decoder = TypedDiT(no_blocks_atom, **atom)
        self.product_r = GeometricProduct(ma, {"1o": 8}, channels=8)
        self.linear_r = TypedLinear({"1o": 8}, {"1o": 1}, bias=False)
        self.linear_r_token = NormLinear({"1o": ms["1o"]}, {"1o": 1}, bias=False)              # PhysDock's token_out: the token stream predicts a displacement too

    def condition(self, batch, conds):
        """PhysDock's decoder interface: the per-structure inputs of the decoder; ConditionEmbedder already gives them"""
        return conds

    def noisy_features(self, pos: torch.Tensor, c: Dict[str, object]) -> Feats:
        """the atom inputs from the noisy sample and the reference conformer: pos [B, Na, 3] (centred on the real atoms, padding 0) -> {0e [B, Na, 2], 0o [B, Na, 1],
        1o [B, Na, 3, 6], 1e [B, Na, 3, 3]}. The reference vectors (r - conformer centre, r - mean of the bonded neighbours) rotated into the frame of the sample by the
        proper Kabsch rotation of their conformer"""
        am = c["atom_mask"][None, :, None]
        conf, nt = c["atom_to_conformer"], c["token_mask"].shape[0]                                 # at most as many conformers as tokens
        conf_c = masked_group_mean(pos, conf, c["atom_mask"], nt)
        tok_c = torch.einsum("ta,bac->btc", c["pool"], pos)[:, c["atom_to_token"]]
        nbr = c["nbr_mean"]
        v_nbr = torch.where(nbr.sum(1)[None, :, None] > 0, pos - nbr @ pos, torch.zeros_like(pos))
        u_conf, u_tok, u_nbr = G.squash(pos - conf_c, 1.0), G.squash(pos - tok_c, 1.0), G.squash(v_nbr, 1.0)
        r, r_c = kabsch(pos, c["ref"], conf, c["atom_mask"], nt)
        ra = r[:, conf]                                                                             # [B, Na, 3, 3] the rotation of the conformer of every atom
        ref_c, ref_n = G.squash(rotate(ra, r_c), 2.0), G.squash(rotate(ra, c["ref_nbr"]), 1.0)
        v_x = signed_volume(pos, c["idx"], c["has3"])                                               # [B, Na] 0o
        f = {"0e": torch.stack([c["v_ref"][None] * v_x, u_tok.norm(dim=-1)], -1),
             "0o": v_x[..., None],
             "1o": torch.stack([u_conf, u_tok, u_nbr, G.squash(pos, self.centroid_length), ref_c, ref_n], -1),
             "1e": torch.stack([torch.linalg.cross(u_nbr, u_conf, dim=-1), torch.linalg.cross(u_nbr, u_tok, dim=-1), torch.linalg.cross(ref_n, ref_c, dim=-1)], -1)}
        return {k: v * (am if k in G.SCALAR_KINDS else am[..., None]) for k, v in f.items()}

    def template_features(self, centre_t: torch.Tensor, c: Dict[str, object]) -> Feats:
        """the token inputs from the template: centre_t [B, Nt, 3] (the token centres of the sample) -> {1o [B, Nt, 3, 3], 1e [B, Nt, 3, 1]} (components, channels): the template positions rotated
        into the frame of the sample by the proper Kabsch rotation of their chain (every chain a frame of its own: the chains relative to each other are not in it), centred
        on their chain; the directions to the next and previous residue; their cross product (the normal of the local template frame). 0 where there is no template"""
        on, tp, chain = c["templ_on"], c["templ_pos"], c["templ_chain"]
        nt = on.shape[0]
        r, t_c = kabsch(centre_t, tp, chain, on, nt)
        rt = r[:, chain]
        step = lambda m: torch.where(m.sum(1, keepdim=True) > 0, (m @ tp) / m.sum(1, keepdim=True).clamp(min=1) - tp, torch.zeros_like(tp))    # the mean if an index repeats
        nxt, prv = step(c["templ_next"]), step(c["templ_prev"])
        vc, vn, vp = G.squash(rotate(rt, t_c), self.centroid_length), G.squash(rotate(rt, nxt), 1.0), G.squash(rotate(rt, prv), 1.0)
        m = on.to(tp.dtype)[None, :, None, None]
        return {"1o": torch.stack([vc, vn, vp], -1) * m, "1e": torch.linalg.cross(vn, vp, dim=-1)[..., None] * m}

    def forward(self, batch, x_in: torch.Tensor, t_in: torch.Tensor, c: Dict[str, object]) -> torch.Tensor:
        """x_in [B, Na, 3]: the preconditioned noisy coordinates (normalised, times c_in), t_in [B]: the noise conditioning, c: the conditions of the encoder -> the raw
        output F [B, Na, 3] (a polar vector per atom; 0 at the padding)"""
        a, pos, centre_t, t, templ = self.inputs(x_in, t_in, c)
        a = self.atom_dit_encoder(a, pos, t, c["atom_geo"])
        s = self.to_tokens(a, templ, c)
        s = self.token_dit(s, centre_t, t, c["token_geo"])
        a = self.to_atoms(a, s, c)
        a = self.atom_dit_decoder(a, pos, t, c["atom_geo"])
        return self.heads(a, s, c, x_in.shape[1])

    # the parts between the DiTs (separate methods: compiled as regions of their own while training, Pomelo.prepare_training)
    def inputs(self, x_in: torch.Tensor, t_in: torch.Tensor, c: Dict[str, object]):
        """-> the atom stream a, the positions of the atoms pos [B, Na, 3] and of the tokens centre_t [B, Nt, 3], the time embedding t, the template inputs"""
        b = x_in.shape[0]
        am = c["atom_mask"].to(x_in.dtype)
        if not self.adaln:
            t = x_in.new_zeros(b, 1)                           # (unused by the blocks)
        else:
            t = self.time_embedder(t_in) if self.noise_conditioning else self.time_const.to(x_in.dtype).expand(b, -1)
        with torch.autocast(x_in.device.type, enabled=False):                                  # the geometry of the inputs in float32 (Kabsch: an SVD), under any autocast
            xg = pad_rows(x_in.to(torch.promote_types(x_in.dtype, torch.float32)).transpose(0, 1), am.shape[0]).transpose(0, 1) * GEOM * am[None, :, None]
            pos = (xg - xg.sum(1, keepdim=True) / am.sum()) * am[None, :, None]               # centred on the real atoms: translation-free
            noisy = self.noisy_features(pos, c)
            centre_t = torch.einsum("ta,bac->btc", c["pool"], pos)
            templ = self.template_features(centre_t, c)
        with full_precision(x_in.device.type):                                                   # (see full_precision)
            cond = add(self.linear_cond_a(_f32(c["a"])), {k: v[c["atom_to_token"]] for k, v in self.linear_cond_s_to_a(_f32(c["s"])).items()})
            a = add(self.linear_noisy(noisy), broadcast(cond, b))
        return _stream(a), pos, centre_t, t, templ

    def to_tokens(self, a: Feats, templ: Feats, c: Dict[str, object]) -> Feats:
        with full_precision(a["0e"].device.type):
            h = self.linear_downscale(self.norm_downscale(_f32(a)))
            s = pool_tokens(c["pool"].to(torch.promote_types(c["pool"].dtype, torch.float32)), {**h, "0e": F.silu(h["0e"])})
            return _stream(add(add(s, broadcast(self.linear_cond_s(_f32(c["s"])), a["0e"].shape[0])), self.linear_templ(_f32(templ))))

    def to_atoms(self, a: Feats, s: Feats, c: Dict[str, object]) -> Feats:
        with full_precision(a["0e"].device.type):
            return add(_f32(a), {k: v[:, c["atom_to_token"]] for k, v in self.linear_upscale(_f32(s)).items()})

    def heads(self, a: Feats, s: Feats, c: Dict[str, object], na: int) -> torch.Tensor:
        am = c["atom_mask"].to(a["0e"].dtype)
        out = self.linear_r(self.product_r(a))["1o"][..., 0] + self.linear_r_token({"1o": s["1o"]})["1o"][..., 0][:, c["atom_to_token"]]
        return (out * am[None, :, None])[:, :na]
