"""The decoder of Pomelo, per noisy sample: a U-Net of block stacks over atoms, fragments and conformers, every attention global with the distance of the noisy
sample (positions: the atoms, the centres of the fragments and of the conformers), PhysDock's decoder interface forward(batch, x_in, t_in, conds) (no time
input: t_in is not read):

  inputs           the noisy features of the three scales (NoisyFeatures) and the atom stream: linear(noisy atom features) + the atom conditions
  atom_down        Stack of blocks on the atoms
  down_frag        the fragment stream: the mean over its atoms of silu(linear(norm(atom))) + the fragment conditions + linear(noisy fragment features)
  frag_down        Stack on the fragments
  down_conf        the conformer stream: the same from the fragments, the conformer conditions, linear(noisy conformer features)
  conf_stack       Stack on the conformers (the bottom of the U)
  up_frag          frag (the skip: the output of frag_down) + linear(norm(conf)) of its conformer
  frag_up          Stack on the fragments
  up_atom          atom (the skip: the output of atom_down) + linear(norm(frag)) of its fragment
  atom_up          Stack on the atoms
  heads            a polar vector per atom: the products of the atom stream (GeometricProduct to one 1o channel) + linear(norm(frag 1o)) of its fragment +
                   linear(norm(conf 1o)) of its conformer

The conditions of every scale (the encoder's scalars, the coarser ones gathered to the finer rows) are projected once per structure and broadcast over its
samples. The parts between the stacks run in float32 (they read the per-structure conditions, whose gradients are sums over the samples, and write the residual
streams directly); the streams are float32, the matrix products of the blocks follow the autocast.

The vector inputs (each squashed: bounded)
  atoms      1o  x - conformer centre, x - fragment centre, x - bonded-neighbour mean, x - centroid; R_f (r - rigid-set centre), R_f (r - bonded-neighbour mean),
                 R_c (r - conformer centre): the references rotated into the sample by the Kabsch rotation R_f of the atom's fragment (on its rigid set: exact) and
                 R_c of its conformer (all atoms: approximate for a flexible conformer)
             1e  their cross products;  0o  V_x the signed volume of the neighbour triple in the sample;  0e V_ref V_x, |x - fragment centre|, the Kabsch residuals
  fragments  1o  centre - conformer centre, centre - centroid, the mean bond vector to the neighbouring fragments in the sample and in the reference (R_f), the
                 member centre - rigid-set centre (R_f);  1e  cross products;  0e  the Kabsch residual, |centre - conformer centre|, the bonds to other fragments
  conformers 1o  centre - centroid, the template (R_chain (template - chain centre), the directions to the chain neighbours);  1e  their cross product;
             0e  the Kabsch residual of the conformer
A conformer without a reference conformer (the CCD entries without coordinates) has no rotation, no reference vectors and no residual.
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from PhysDock.pomelo.primitives import geometry as G
from PhysDock.pomelo.primitives.alignment import kabsch, rotate
from PhysDock.pomelo.primitives.blocks import Block, GeometricProduct, Stack
from PhysDock.pomelo.primitives.irreps import Feats, Mult, NormLinear, TypedLinear, TypedRMSNorm, add, kinds, named
from PhysDock.pomelo.primitives.scatter import count, gather, scatter_mean, scatter_sum

GEOM = 4.0                      # the normalised coordinates (sigma_data = 16 Angstrom) times 4: positions in units of 4 Angstrom
REF_UNIT = 4.0                  # Angstrom: the references in the units of the decoder
NOISY_ATOM = {"0e": 4, "0o": 1, "1o": 7, "1e": 3}
NOISY_FRAG = {"0e": 3, "1o": 5, "1e": 2}
NOISY_CONF = {"0e": 1, "1o": 4, "1e": 1}


def _f32(h: Feats) -> Feats:
    return {k: v.to(torch.promote_types(v.dtype, torch.float32)) for k, v in h.items()}


class full_precision:
    """the region in float32 (TF32 matmuls) under any autocast"""

    def __init__(self, device_type: str = "cuda") -> None:
        self.ctx = torch.autocast(device_type, enabled=False)

    def __enter__(self):
        return self.ctx.__enter__()

    def __exit__(self, *exc):
        return self.ctx.__exit__(*exc)


def scalars(m: Mult) -> Mult:
    return {k: m[k] for k in G.SCALAR_KINDS}


def signed_volume(pos: torch.Tensor, nbr3: torch.Tensor, has3: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """pos [S, N, 3], nbr3 [G, N, 3] (the first three bonded neighbours), has3 [G, N] -> [S, N]: u1 . (u2 x u3) of the unit vectors to them (a pseudoscalar)"""
    s, n = pos.shape[:2]
    v = gather(pos, nbr3.reshape(nbr3.shape[0], -1)).reshape(s, n, 3, 3) - pos[:, :, None]
    u = v * torch.rsqrt(v.square().sum(-1, keepdim=True) + eps)
    return (u[..., 0, :] * torch.linalg.cross(u[..., 1, :], u[..., 2, :], dim=-1)).sum(-1) * has3.to(pos.dtype)


class NoisyFeatures(nn.Module):
    """the geometric inputs of the three scales from the noisy positions (see the module docstring); no parameters, no gradient"""

    def __init__(self, centroid_length: float) -> None:
        super().__init__()
        self.centroid_length = centroid_length

    @torch.no_grad()
    def forward(self, pos: torch.Tensor, frag_pos: torch.Tensor, conf_pos: torch.Tensor, b) -> Dict[str, torch.Tensor]:
        """pos [S, Na, 3], frag_pos [S, Nf, 3], conf_pos [S, Nc, 3] (units of 4 A) -> {atom_0e, ..., conf_1e}"""
        sq = G.squash
        cross = lambda u, v: torch.linalg.cross(u, v, dim=-1)
        am, fm, cm = b["atom_mask"], b["fragment_mask"], b["token_mask"]
        a2f, a2c, f2c = b["atom_to_fragment"], b["atom_to_conformer"], b["fragment_to_conformer"]
        nf, nc = fm.shape[-1], cm.shape[-1]
        has_ref = b["conf_has_ref"]
        # the fragments: Kabsch on the rigid sets (exact)
        rs_f = b["rs_fragment"]
        rs_m = b["rs_mask"] * gather(has_ref, gather(f2c, rs_f))
        xe = gather(pos, b["rs_atom"])
        r_f, yc, xc = kabsch(xe, b["rs_ref"] / REF_UNIT, rs_f, rs_m, nf)
        fit = rotate(gather(r_f, rs_f), yc) - xc
        res_f = (scatter_sum(fit.square().sum(-1), rs_f, nf, rs_m) / count(rs_f, nf, rs_m).clamp(min=1)).sqrt()          # [S, Nf]
        ra = gather(r_f, a2f)
        ref_f, ref_fn = rotate(ra, gather(yc, b["atom_rs"])), rotate(ra, b["ref_f_nbr"] / REF_UNIT)
        # the conformers: Kabsch on all their atoms (approximate for a flexible conformer)
        cam = am * gather(has_ref, a2c)
        r_c, ycc, xcc = kabsch(pos, b["ref_conf"] / REF_UNIT, a2c, cam, nc)
        rc_a = gather(r_c, a2c)
        ref_c = rotate(rc_a, ycc)
        res_c = (scatter_sum((ref_c - xcc).square().sum(-1), a2c, nc, cam) / count(a2c, nc, cam).clamp(min=1)).sqrt()     # [S, Nc]
        # the bonded neighbours inside the conformers
        intra = b["edge_mask"] * (1 - b["edge_cross_conf"])
        nsum = scatter_sum(gather(pos, b["edge_src"]), b["edge_dst"], pos.shape[1], intra)
        ncnt = count(b["edge_dst"], pos.shape[1], intra)[..., None]
        v_nbr = torch.where(ncnt > 0, pos - nsum / ncnt.clamp(min=1), torch.zeros_like(pos))
        u_conf, u_frag, u_nbr = sq(pos - gather(conf_pos, a2c), 1.0), sq(pos - gather(frag_pos, a2f), 1.0), sq(v_nbr, 1.0)
        rf, rfn, rcv = sq(ref_f, 2.0), sq(ref_fn, 1.0), sq(ref_c, 2.0)
        v_x = signed_volume(pos, b["nbr3"], b["has3"])
        sq0 = lambda r: sq(r[..., None], 1.0)[..., 0]
        ma = am[..., None]
        out = {"atom_0e": torch.stack([b["v_ref"] * v_x, u_frag.norm(dim=-1), gather(sq0(res_f), a2f), gather(sq0(res_c), a2c)], -1) * ma,
               "atom_0o": v_x[..., None] * ma,
               "atom_1o": torch.stack([u_conf, u_frag, u_nbr, sq(pos, self.centroid_length), rf, rfn, rcv], -1) * ma[..., None],
               "atom_1e": torch.stack([cross(u_nbr, u_frag), cross(u_nbr, u_conf), cross(rfn, rf)], -1) * ma[..., None]}
        # the fragments: the bonds to the neighbouring fragments, in the sample and in the reference of the fragment
        bi, bj, bm = b["bond_index"][..., 0], b["bond_index"][..., 1], b["bond_mask"]
        fi, fj = gather(a2f, bi), gather(a2f, bj)
        ci = gather(a2c, bi)
        bnd = bm * (fi != fj).to(bm.dtype)
        bref = bnd * (ci == gather(a2c, bj)).to(bm.dtype) * gather(has_ref, ci)
        d = gather(pos, bj) - gather(pos, bi)
        ref0 = rotate(gather(r_f, fi), b["bond_ref"][..., 0, :] / REF_UNIT)
        ref1 = rotate(gather(r_f, fj), b["bond_ref"][..., 1, :] / REF_UNIT)
        out_x = scatter_sum(d, fi, nf, bnd) - scatter_sum(d, fj, nf, bnd)
        out_r = scatter_sum(ref0, fi, nf, bref) + scatter_sum(ref1, fj, nf, bref)
        n_b, n_r = count(fi, nf, bnd) + count(fj, nf, bnd), count(fi, nf, bref) + count(fj, nf, bref)
        ux, ur = sq(out_x / n_b.clamp(min=1)[..., None], 1.0), sq(out_r / n_r.clamp(min=1)[..., None], 1.0)
        u_fc, off = sq(frag_pos - gather(conf_pos, f2c), 1.0), sq(rotate(r_f, b["frag_ref_offset"] / REF_UNIT), 1.0)
        mf = fm[..., None]
        out.update({"frag_0e": torch.stack([sq0(res_f), u_fc.norm(dim=-1), (n_b / 4).expand_as(res_f)], -1) * mf,
                    "frag_1o": torch.stack([u_fc, sq(frag_pos, self.centroid_length), ux, ur, off], -1) * mf[..., None],
                    "frag_1e": torch.stack([cross(ux, ur), cross(u_fc, ur)], -1) * mf[..., None]})
        # the conformers: the template, every chain rotated onto the conformer centres of the sample
        on, tp, chain = b["templ_on"], b["templ_pos"] / REF_UNIT, b["asym_id"]
        r_t, t_c, _ = kabsch(conf_pos, tp, chain, on, nc)
        rt = gather(r_t, chain)
        step = lambda nxt: torch.where((nxt >= 0)[..., None], gather(tp, nxt.clamp(min=0)) - tp, torch.zeros_like(tp))
        vc = sq(rotate(rt, t_c), self.centroid_length)
        vn, vp = sq(rotate(rt, step(b["templ_next"])), 1.0), sq(rotate(rt, step(b["templ_prev"])), 1.0)
        mt, mc = on[..., None], cm[..., None]
        out.update({"conf_0e": sq0(res_c)[..., None] * mc,
                    "conf_1o": torch.stack([sq(conf_pos, self.centroid_length) * mc, vc * mt, vn * mt, vp * mt], -1),
                    "conf_1e": cross(vn, vp)[..., None] * mt[..., None]})
        return out


class Down(nn.Module):
    """the stream of a coarser scale: the mean over its members of silu(linear(norm(fine))) (silu on 0e) + its conditions + linear(its noisy features)"""

    def __init__(self, c_fine: Mult, c: Mult, noisy: Mult) -> None:
        super().__init__()
        self.norm, self.linear = TypedRMSNorm(), TypedLinear(c_fine, c)
        self.linear_noisy = TypedLinear(noisy, {k: c[k] for k in noisy}, bias=False)

    def forward(self, fine: Feats, cond: Feats, noisy: Feats, member: torch.Tensor, fine_mask: torch.Tensor, n: int) -> Feats:
        h = self.linear(self.norm(_f32(fine)))
        h["0e"] = F.silu(h["0e"])
        return add(add({k: scatter_mean(v, member, n, fine_mask) for k, v in h.items()}, cond), self.linear_noisy(_f32(noisy)))


class Up(nn.Module):
    """fine += linear(norm(coarse)) of the coarse row of every fine row (the skip: fine is the output of the down path)"""

    def __init__(self, c: Mult, c_fine: Mult) -> None:
        super().__init__()
        self.proj = NormLinear(c, c_fine)

    def forward(self, fine: Feats, coarse: Feats, member: torch.Tensor) -> Feats:
        return add(_f32(fine), {k: gather(v, member) for k, v in self.proj(_f32(coarse)).items()})


class Decoder(nn.Module):
    """see the module docstring.

    Args:
        c_atom, c_frag, c_conf: channels of every kind of the three streams
        heads_atom, heads_frag, heads_conf: attention heads; c_head: channels of every kind in one head (every scale)
        blocks_atom, blocks_frag: blocks of the atom / fragment stacks on each side of the U; blocks_conf: blocks of the conformer stack
        product_atom, product_frag, product_conf: channels of every product of the GeometricProduct of a block
        rope_res, rope_chain, chain_codes, direction_length: the attention (PhysDock.pomelo.primitives.attention)
        centroid_length: the vectors to the centroid squashed at this length (units of 4 A)
    """

    def __init__(self, c_atom: Mult, c_frag: Mult, c_conf: Mult, c_head: Mult, heads_atom: int = 4, heads_frag: int = 8, heads_conf: int = 16,
                 blocks_atom: int = 3, blocks_frag: int = 4, blocks_conf: int = 9, product_atom: int = 16, product_frag: int = 24, product_conf: int = 32,
                 rope_res: int = 9, rope_chain: int = 3, chain_codes: int = 16, centroid_length: float = 16.0, direction_length: float = 8.0) -> None:
        super().__init__()
        ma, mf, ms = dict(c_atom), dict(c_frag), dict(c_conf)
        att = dict(c_head=dict(c_head), rope_res=rope_res, rope_chain=rope_chain, chain_codes=chain_codes, direction_length=direction_length)
        stack = lambda n, m, heads, cp: Stack(Block, n, mult=m, heads=heads, c_product=cp, **att)
        self.noisy = NoisyFeatures(centroid_length)
        # the conditions of every scale (once per structure)
        self.cond_atom, self.cond_frag_atom, self.cond_conf_atom = NormLinear(scalars(ma), scalars(ma)), NormLinear(scalars(mf), scalars(ma), False), \
            NormLinear(scalars(ms), scalars(ma), False)
        self.cond_frag, self.cond_conf_frag = NormLinear(scalars(mf), scalars(mf)), NormLinear(scalars(ms), scalars(mf), False)
        self.cond_conf = NormLinear(scalars(ms), scalars(ms))
        self.linear_noisy_atom = TypedLinear(NOISY_ATOM, ma, bias=False)
        # the U
        self.atom_down = stack(blocks_atom, ma, heads_atom, product_atom)
        self.down_to_frag = Down(ma, mf, NOISY_FRAG)
        self.frag_down = stack(blocks_frag, mf, heads_frag, product_frag)
        self.down_to_conf = Down(mf, ms, NOISY_CONF)
        self.conf_stack = stack(blocks_conf, ms, heads_conf, product_conf)
        self.up_to_frag = Up(ms, mf)
        self.frag_up = stack(blocks_frag, mf, heads_frag, product_frag)
        self.up_to_atom = Up(mf, ma)
        self.atom_up = stack(blocks_atom, ma, heads_atom, product_atom)
        # the heads: one polar vector per atom
        self.head_norm = TypedRMSNorm()
        self.head_atom = GeometricProduct(ma, 8, {"1o": 1})
        self.head_frag = NormLinear({"1o": mf["1o"]}, {"1o": 1}, bias=False)
        self.head_conf = NormLinear({"1o": ms["1o"]}, {"1o": 1}, bias=False)

    def stacks(self):
        return [self.atom_down, self.frag_down, self.conf_stack, self.frag_up, self.atom_up]

    def forward(self, batch, x_in: torch.Tensor, t_in: torch.Tensor, conds: Dict[str, object]) -> torch.Tensor:
        """x_in [S, Na, 3]: the noisy coordinates (normalised), conds: the encoder's outputs -> F [S, Na, 3] (a polar vector per atom; 0 at the padding)"""
        b, c = batch, conds
        atom, pos, frag_pos, conf_pos, noisy, cond = self.inputs(x_in, b, c)
        atom = self.atom_down(atom, pos, c["atom_geo"])
        frag = self.down_frag(atom, cond, noisy, b)
        frag = self.frag_down(frag, frag_pos, c["frag_geo"])
        conf = self.down_conf(frag, cond, noisy, b)
        conf = self.conf_stack(conf, conf_pos, c["conf_geo"])
        frag = self.up_frag(frag, conf, b)
        frag = self.frag_up(frag, frag_pos, c["frag_geo"])
        atom = self.up_atom(atom, frag, b)
        atom = self.atom_up(atom, pos, c["atom_geo"])
        return self.heads(atom, frag, conf, b)

    # the parts between the stacks (methods: compiled as regions of their own while training, Pomelo.prepare_training)
    def inputs(self, x_in: torch.Tensor, b, c):
        """-> the atom stream, the positions of the atoms, fragments and conformers [S, N, 3], the noisy features and the projected conditions"""
        with full_precision(x_in.device.type):
            am = b["atom_mask"]
            x = x_in.to(torch.promote_types(x_in.dtype, torch.float32)) * GEOM * am[..., None]
            pos = (x - x.sum(1, keepdim=True) / am.sum(-1)[:, None, None]) * am[..., None]
            frag_pos = scatter_mean(pos, b["atom_to_fragment"], b["fragment_mask"].shape[-1], am)
            conf_pos = scatter_mean(pos, b["atom_to_conformer"], b["token_mask"].shape[-1], am)
            noisy = self.noisy(pos, frag_pos, conf_pos, b)
            ca, cf, cs = (_f32(kinds(s, c)) for s in ("atom", "frag", "conf"))
            cond_conf = self.cond_conf(cs)
            p_conf_frag = self.cond_conf_frag(cs)
            cond_frag = add(self.cond_frag(cf), {k: gather(v, b["fragment_to_conformer"]) for k, v in p_conf_frag.items()})
            cond_atom = add(add(self.cond_atom(ca), {k: gather(v, b["atom_to_fragment"]) for k, v in self.cond_frag_atom(cf).items()}),
                            {k: gather(v, b["atom_to_conformer"]) for k, v in self.cond_conf_atom(cs).items()})
            atom = add(self.linear_noisy_atom(kinds("atom", noisy)), cond_atom)
        return atom, pos, frag_pos, conf_pos, noisy, {**named("frag", cond_frag), **named("conf", cond_conf)}

    def down_frag(self, atom: Feats, cond, noisy, b) -> Feats:
        with full_precision(atom["0e"].device.type):
            return self.down_to_frag(atom, kinds("frag", cond), kinds("frag", noisy), b["atom_to_fragment"], b["atom_mask"], b["fragment_mask"].shape[-1])

    def down_conf(self, frag: Feats, cond, noisy, b) -> Feats:
        with full_precision(frag["0e"].device.type):
            return self.down_to_conf(frag, kinds("conf", cond), kinds("conf", noisy), b["fragment_to_conformer"], b["fragment_mask"], b["token_mask"].shape[-1])

    def up_frag(self, frag: Feats, conf: Feats, b) -> Feats:
        with full_precision(frag["0e"].device.type):
            return self.up_to_frag(frag, conf, b["fragment_to_conformer"])

    def up_atom(self, atom: Feats, frag: Feats, b) -> Feats:
        with full_precision(atom["0e"].device.type):
            return self.up_to_atom(atom, frag, b["atom_to_fragment"])

    def heads(self, atom: Feats, frag: Feats, conf: Feats, b) -> torch.Tensor:
        out = (self.head_atom(self.head_norm(atom))["1o"][..., 0] + gather(self.head_frag({"1o": frag["1o"]})["1o"][..., 0], b["atom_to_fragment"])
               + gather(self.head_conf({"1o": conf["1o"]})["1o"][..., 0], b["atom_to_conformer"]))
        return out * b["atom_mask"][..., None]
