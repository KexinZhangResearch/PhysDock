"""The decoder, per noisy sample: a U-Net of equivariant transformers over atoms, fragments and conformers (every attention global, with the distance of the noisy
sample; positions: the atoms, the centres of the fragments and of the conformers):

    atom = embed(noisy atom features, conditions)               atom_down   (atoms)
    frag = Down(atom) + conditions + noisy fragment features    frag_down   (fragments)
    conf = Down(frag) + conditions + noisy conformer features   conf_trunk  (conformers)
    frag = frag + Up(conf)                                      frag_up     (the skip: frag is the output of frag_down)
    atom = atom + Up(frag)                                      atom_up
    velocity = head(atom) + head(frag) + head(conf)             a polar vector per atom

The streams are pairs (s, v) of scalars and vectors (Pomelo.models.primitives.layers), in float32; the parts between the transformers run in float32 (they read
the per-structure conditions, whose gradients are the sums over the samples, and write the streams).

The noisy features (NoisyFeatures; each vector squashed):
  atoms      polar  x - conformer centre, x - fragment centre, x - bonded-neighbour mean, x - centroid; R_f (r - rigid-set centre), R_f (r - neighbour mean),
                    R_c (r - conformer centre): the references rotated into the sample by the Kabsch rotation R_f of the atom's fragment (on its rigid set: exact)
                    and R_c of its conformer (approximate for a flexible conformer);  axial  their cross products;
             odd    V_x the signed volume of the neighbour triple;  even  V_ref V_x, |x - fragment centre|, the Kabsch residuals of its fragment and conformer
  fragments  polar  centre - conformer centre, centre - centroid, the mean bond vector to the neighbouring fragments in the sample and in the reference (R_f),
                    member centre - rigid-set centre (R_f);  axial  cross products;  even  the Kabsch residual, |centre - conformer centre|, the bonds
  conformers polar  centre - centroid, the template (R_chain (template - chain centre), the directions to the chain neighbours);  axial  their cross product;
             even   the Kabsch residual
A conformer without a reference conformer (CCD entries without coordinates) has no rotation, no reference vectors and no residual.
"""
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from Pomelo.models.encoder import Conditions
from Pomelo.models.primitives import EquivariantLinear, EquivariantTransformer, GeometricProduct, Irreps, NormLinear, RMSNorm
from Pomelo.models.primitives.geometry import count, gather, kabsch, rotate, scatter_mean, scatter_sum, signed_volume, squash

GEOM = 4.0                      # the normalised coordinates (sigma_data = 16 Angstrom) times 4: positions in units of 4 Angstrom
NOISY_ATOM, NOISY_FRAG, NOISY_CONF = Irreps(4, 1, 7, 3), Irreps(3, 0, 5, 2), Irreps(1, 0, 4, 1)


class Noisy(NamedTuple):
    """the noisy features of the three scales: scalars [S, N, ...], vectors [S, N, 3, ...]"""
    atom_s: torch.Tensor
    atom_v: torch.Tensor
    frag_s: torch.Tensor
    frag_v: torch.Tensor
    conf_s: torch.Tensor
    conf_v: torch.Tensor


def _f32(*xs):
    return tuple(x.to(torch.promote_types(x.dtype, torch.float32)) if x is not None else None for x in xs)


class NoisyFeatures(nn.Module):
    """the geometric inputs of the three scales from the noisy positions (see the module docstring); no parameters, no gradient"""

    def __init__(self, centroid_length: float) -> None:
        super().__init__()
        self.centroid_length = centroid_length

    @torch.no_grad()
    def forward(self, pos, frag_pos, conf_pos, batch) -> Noisy:
        """pos [S, Na, 3], frag_pos [S, Nf, 3], conf_pos [S, Nc, 3] (units of 4 A)"""
        b = batch
        sq, cross = squash, (lambda u, w: torch.linalg.cross(u, w, dim=-1))
        sq1 = lambda r: sq(r[..., None], 1.0)[..., 0]
        am, fm, cm = b["atom_mask"], b["frag_mask"], b["conf_mask"]
        a2f, a2c, f2c = b["atom_to_frag"], b["atom_to_conf"], b["frag_to_conf"]
        nf, nc = fm.shape[-1], cm.shape[-1]
        has_ref = b["conf_has_ref"]
        # the fragments: Kabsch on the rigid sets (exact)
        rs_f, rs_m = b["rs_frag"], b["rs_mask"] * gather(has_ref, gather(f2c, b["rs_frag"]))
        r_f, yc, xc = kabsch(gather(pos, b["rs_atom"]), b["rs_ref"] / GEOM, rs_f, rs_m, nf)
        res_f = (scatter_sum((rotate(gather(r_f, rs_f), yc) - xc).square().sum(-1), rs_f, nf, rs_m) / count(rs_f, nf, rs_m).clamp(min=1)).sqrt()
        ra = gather(r_f, a2f)
        ref_f, ref_fn = rotate(ra, gather(yc, b["atom_rs"])), rotate(ra, b["ref_f_nbr"] / GEOM)
        # the conformers: Kabsch on all their atoms (approximate for a flexible conformer)
        cam = am * gather(has_ref, a2c)
        r_c, ycc, xcc = kabsch(pos, b["ref_conf"] / GEOM, a2c, cam, nc)
        ref_c = rotate(gather(r_c, a2c), ycc)
        res_c = (scatter_sum((ref_c - xcc).square().sum(-1), a2c, nc, cam) / count(a2c, nc, cam).clamp(min=1)).sqrt()
        # the bonded neighbours inside the conformers
        intra = b["edge_mask"] * (1 - b["edge_cross_conf"])
        nsum, ncnt = scatter_sum(gather(pos, b["edge_src"]), b["edge_dst"], pos.shape[1], intra), count(b["edge_dst"], pos.shape[1], intra)[..., None]
        u_nbr = sq(torch.where(ncnt > 0, pos - nsum / ncnt.clamp(min=1), torch.zeros_like(pos)), 1.0)
        u_conf, u_frag = sq(pos - gather(conf_pos, a2c), 1.0), sq(pos - gather(frag_pos, a2f), 1.0)
        rf, rfn, rcv = sq(ref_f, 2.0), sq(ref_fn, 1.0), sq(ref_c, 2.0)
        v_x = signed_volume(pos, b["nbr3"], b["has3"])
        ma = am[..., None]
        atom_s = torch.stack([b["v_ref"] * v_x, u_frag.norm(dim=-1), gather(sq1(res_f), a2f), gather(sq1(res_c), a2c), v_x], -1) * ma
        atom_v = torch.stack([u_conf, u_frag, u_nbr, sq(pos, self.centroid_length), rf, rfn, rcv,
                              cross(u_nbr, u_frag), cross(u_nbr, u_conf), cross(rfn, rf)], -1) * ma[..., None]
        # the fragments: the bonds to the neighbouring fragments, in the sample and in the reference of the fragment
        bi, bj, bm = b["bond_index"][..., 0], b["bond_index"][..., 1], b["bond_mask"]
        fi, fj, ci = gather(a2f, bi), gather(a2f, bj), gather(a2c, bi)
        bnd = bm * (fi != fj).to(bm.dtype)
        bref = bnd * (ci == gather(a2c, bj)).to(bm.dtype) * gather(has_ref, ci)
        d = gather(pos, bj) - gather(pos, bi)
        ref0, ref1 = rotate(gather(r_f, fi), b["bond_ref"][..., 0, :] / GEOM), rotate(gather(r_f, fj), b["bond_ref"][..., 1, :] / GEOM)
        n_b, n_r = count(fi, nf, bnd) + count(fj, nf, bnd), count(fi, nf, bref) + count(fj, nf, bref)
        ux = sq((scatter_sum(d, fi, nf, bnd) - scatter_sum(d, fj, nf, bnd)) / n_b.clamp(min=1)[..., None], 1.0)
        ur = sq((scatter_sum(ref0, fi, nf, bref) + scatter_sum(ref1, fj, nf, bref)) / n_r.clamp(min=1)[..., None], 1.0)
        u_fc, off = sq(frag_pos - gather(conf_pos, f2c), 1.0), sq(rotate(r_f, b["frag_ref_offset"] / GEOM), 1.0)
        mf = fm[..., None]
        frag_s = torch.stack([sq1(res_f), u_fc.norm(dim=-1), (n_b / 4).expand_as(res_f)], -1) * mf
        frag_v = torch.stack([u_fc, sq(frag_pos, self.centroid_length), ux, ur, off, cross(ux, ur), cross(u_fc, ur)], -1) * mf[..., None]
        # the conformers: the template, every chain rotated onto the conformer centres of the sample
        on, tp, chain = b["templ_on"], b["templ_pos"] / GEOM, b["asym_id"]
        r_t, t_c, _ = kabsch(conf_pos, tp, chain, on, nc)
        rt = gather(r_t, chain)
        step = lambda nxt: torch.where((nxt >= 0)[..., None], gather(tp, nxt.clamp(min=0)) - tp, torch.zeros_like(tp))
        vn, vp = sq(rotate(rt, step(b["templ_next"])), 1.0), sq(rotate(rt, step(b["templ_prev"])), 1.0)
        mt = on[..., None, None]
        conf_s = sq1(res_c)[..., None] * cm[..., None]
        conf_v = torch.stack([sq(conf_pos, self.centroid_length) * cm[..., None], sq(rotate(rt, t_c), self.centroid_length) * on[..., None],
                              vn * on[..., None], vp * on[..., None], cross(vn, vp) * on[..., None]], -1)
        return Noisy(atom_s, atom_v, frag_s, frag_v, conf_s, conf_v)


class Down(nn.Module):
    """the stream of a coarser scale: the mean over its members of linear(norm(fine)) (silu on the even channels) + its conditions + linear(noisy features)"""

    def __init__(self, c_fine: Irreps, c: Irreps, noisy: Irreps) -> None:
        super().__init__()
        self.c = c
        self.proj = NormLinear(c_fine, c)
        self.linear_cond = NormLinear(Irreps(c.even, c.odd), Irreps(c.even, c.odd))
        self.linear_noisy = EquivariantLinear(noisy, Irreps(c.even if noisy.even else 0, 0, c.polar if noisy.polar else 0, c.axial if noisy.axial else 0),
                                              bias=False)

    def forward(self, fine_s, fine_v, cond, noisy_s, noisy_v, member, fine_mask, n):
        s, v = self.proj(*_f32(fine_s, fine_v))
        s = torch.cat([F.silu(s[..., :self.c.even]), s[..., self.c.even:]], -1)
        s, v = scatter_mean(s, member, n, fine_mask), scatter_mean(v, member, n, fine_mask)
        ns, nv = self.linear_noisy(*_f32(noisy_s, noisy_v))
        s = s + self.linear_cond(*_f32(cond))[0]
        s = s + F.pad(ns, (0, s.shape[-1] - ns.shape[-1]))
        return s, v + nv


class Up(nn.Module):
    """fine += linear(norm(coarse)) of the coarse row of every fine row"""

    def __init__(self, c: Irreps, c_fine: Irreps) -> None:
        super().__init__()
        self.proj = NormLinear(c, c_fine)

    def forward(self, fine_s, fine_v, s, v, member):
        ds, dv = self.proj(*_f32(s, v))
        fine_s, fine_v = _f32(fine_s, fine_v)
        return fine_s + gather(ds, member), fine_v + gather(dv, member)


class Decoder(nn.Module):
    """see the module docstring: forward(batch, x, conditions) -> the velocity [S, Na, 3] (no time input).

    Args:
        c_atom, c_frag, c_conf: the channels of every kind of the three streams
        head: the channels of every kind in one attention head (every scale); heads_atom, heads_frag, heads_conf: the heads
        blocks_atom, blocks_frag: the blocks of the atom / fragment transformers on each side of the U; blocks_conf: of the conformer trunk
        product_atom, product_frag, product_conf: the channels of every product of the GeometricProduct of a block
        rope_res, rope_chain, chain_codes, direction_length: the attention (Pomelo.models.primitives.attention)
        centroid_length: the vectors to the centroid squashed at this length (units of 4 A)
    """

    def __init__(self, c_atom, c_frag, c_conf, head, heads_atom: int = 4, heads_frag: int = 8, heads_conf: int = 16, blocks_atom: int = 3,
                 blocks_frag: int = 4, blocks_conf: int = 9, product_atom: int = 16, product_frag: int = 24, product_conf: int = 32, rope_res: int = 9,
                 rope_chain: int = 3, chain_codes: int = 16, centroid_length: float = 16.0, direction_length: float = 8.0) -> None:
        super().__init__()
        ca, cf, cc = Irreps.of(c_atom), Irreps.of(c_frag), Irreps.of(c_conf)
        self.c_atom = ca
        att = dict(head=head, rope_res=rope_res, rope_chain=rope_chain, chain_codes=chain_codes, direction_length=direction_length)
        self.noisy = NoisyFeatures(centroid_length)
        # the atom stream: the noisy features + the conditions of the atom, its fragment and its conformer
        self.linear_noisy = EquivariantLinear(NOISY_ATOM, ca, bias=False)
        self.cond_atom = NormLinear(Irreps(ca.even, ca.odd), Irreps(ca.even, ca.odd))
        self.cond_frag = NormLinear(Irreps(cf.even, cf.odd), Irreps(ca.even, ca.odd), bias=False)
        self.cond_conf = NormLinear(Irreps(cc.even, cc.odd), Irreps(ca.even, ca.odd), bias=False)
        # the U
        self.atom_down = EquivariantTransformer(ca, heads_atom, c_product=product_atom, no_blocks=blocks_atom, **att)
        self.to_frag = Down(ca, cf, NOISY_FRAG)
        self.frag_down = EquivariantTransformer(cf, heads_frag, c_product=product_frag, no_blocks=blocks_frag, **att)
        self.to_conf = Down(cf, cc, NOISY_CONF)
        self.conf_trunk = EquivariantTransformer(cc, heads_conf, c_product=product_conf, no_blocks=blocks_conf, **att)
        self.conf_to_frag = Up(cc, cf)
        self.frag_up = EquivariantTransformer(cf, heads_frag, c_product=product_frag, no_blocks=blocks_frag, **att)
        self.frag_to_atom = Up(cf, ca)
        self.atom_up = EquivariantTransformer(ca, heads_atom, c_product=product_atom, no_blocks=blocks_atom, **att)
        # the velocity: one polar vector per atom from the atom stream (products) and the polar channels of its fragment and conformer
        self.head_norm = RMSNorm(ca)
        self.head_atom = GeometricProduct(ca, 8, Irreps(polar=1))
        self.head_frag = NormLinear(Irreps(polar=cf.polar), Irreps(polar=1), bias=False)
        self.head_conf = NormLinear(Irreps(polar=cc.polar), Irreps(polar=1), bias=False)
        self.c_frag, self.c_conf = cf, cc

    def transformers(self):
        return [self.atom_down, self.frag_down, self.conf_trunk, self.frag_up, self.atom_up]

    def forward(self, batch, x: torch.Tensor, cond: Conditions) -> torch.Tensor:
        """x [S, Na, 3] the noisy coordinates (normalised) -> the velocity [S, Na, 3] (0 at the padding)"""
        b = batch
        atom_s, atom_v, pos, frag_pos, conf_pos, noisy = self.embed(x, b, cond)
        atom_s, atom_v = self.atom_down(atom_s, atom_v, pos, cond.atom_geo)
        frag_s, frag_v = self.down_to_frag(atom_s, atom_v, cond, noisy, b)
        frag_s, frag_v = self.frag_down(frag_s, frag_v, frag_pos, cond.frag_geo)
        conf_s, conf_v = self.down_to_conf(frag_s, frag_v, cond, noisy, b)
        conf_s, conf_v = self.conf_trunk(conf_s, conf_v, conf_pos, cond.conf_geo)
        frag_s, frag_v = self.up_to_frag(frag_s, frag_v, conf_s, conf_v, b)
        frag_s, frag_v = self.frag_up(frag_s, frag_v, frag_pos, cond.frag_geo)
        atom_s, atom_v = self.up_to_atom(atom_s, atom_v, frag_s, frag_v, b)
        atom_s, atom_v = self.atom_up(atom_s, atom_v, pos, cond.atom_geo)
        return self.velocity(atom_s, atom_v, frag_v, conf_v, b)

    # the parts between the transformers (compiled as regions of their own while training, Pomelo.prepare_training)
    def embed(self, x, b, cond: Conditions):
        """-> the atom stream (s, v), the positions of the atoms, fragments and conformers [S, N, 3] (centred), the noisy features"""
        with torch.autocast(x.device.type, enabled=False):
            am = b["atom_mask"]
            x = x.to(torch.promote_types(x.dtype, torch.float32)) * GEOM * am[..., None]
            pos = (x - x.sum(1, keepdim=True) / am.sum(-1)[:, None, None]) * am[..., None]
            frag_pos = scatter_mean(pos, b["atom_to_frag"], b["frag_mask"].shape[-1], am)
            conf_pos = scatter_mean(pos, b["atom_to_conf"], b["conf_mask"].shape[-1], am)
            noisy = self.noisy(pos, frag_pos, conf_pos, b)
            s, v = self.linear_noisy(*_f32(noisy.atom_s, noisy.atom_v))
            c = self.cond_atom(*_f32(cond.atom))[0] + gather(self.cond_frag(*_f32(cond.frag))[0], b["atom_to_frag"]) \
                + gather(self.cond_conf(*_f32(cond.conf))[0], b["atom_to_conf"])
        return s + c, v, pos, frag_pos, conf_pos, noisy

    def down_to_frag(self, s, v, cond: Conditions, noisy: Noisy, b):
        with torch.autocast(s.device.type, enabled=False):
            return self.to_frag(s, v, cond.frag, noisy.frag_s, noisy.frag_v, b["atom_to_frag"], b["atom_mask"], b["frag_mask"].shape[-1])

    def down_to_conf(self, s, v, cond: Conditions, noisy: Noisy, b):
        with torch.autocast(s.device.type, enabled=False):
            return self.to_conf(s, v, cond.conf, noisy.conf_s, noisy.conf_v, b["frag_to_conf"], b["frag_mask"], b["conf_mask"].shape[-1])

    def up_to_frag(self, frag_s, frag_v, conf_s, conf_v, b):
        with torch.autocast(frag_s.device.type, enabled=False):
            return self.conf_to_frag(frag_s, frag_v, conf_s, conf_v, b["frag_to_conf"])

    def up_to_atom(self, atom_s, atom_v, frag_s, frag_v, b):
        with torch.autocast(atom_s.device.type, enabled=False):
            return self.frag_to_atom(atom_s, atom_v, frag_s, frag_v, b["atom_to_frag"])

    def velocity(self, atom_s, atom_v, frag_v, conf_v, b):
        out = self.head_atom(*self.head_norm(atom_s, atom_v))[1][..., 0]
        out = out + gather(self.head_frag(None, frag_v[..., :self.c_frag.polar])[1][..., 0], b["atom_to_frag"])
        out = out + gather(self.head_conf(None, conf_v[..., :self.c_conf.polar])[1][..., 0], b["atom_to_conf"])
        return out * b["atom_mask"][..., None]
