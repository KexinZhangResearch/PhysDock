"""The decoder, per noisy sample: a U-Net of equivariant transformers over atoms, fragments and conformers (every attention global, with the distance of the noisy
sample; positions: the atoms, the centres of the fragments and of the conformers):

    atom = embed(noisy atom features, conditions)               atom_down   (atoms)
    frag = Down(atom) + conditions + noisy fragment features    frag_down   (fragments)
    conf = Down(frag) + conditions + noisy conformer features   conf_trunk  (conformers)
    frag = frag + Up(conf)                                      frag_up     (the skip: frag is the output of frag_down)
    atom = atom + Up(frag)                                      atom_up
    velocity = head(atom) + head(frag) + head(conf)             a polar vector per atom

The streams are the four kinds (0e, 0o, 1o, 1e: Pomelo.models.primitives.layers), in float32; the parts between the transformers run in float32 (they read
the per-structure conditions, whose gradients are the sums over the samples, and write the streams).

The noisy features (NoisyFeatures; each vector squashed):
  atoms      1o     x - conformer centre, x - fragment centre, x - bonded-neighbour mean, x - centroid; R_f (r - rigid-set centre), R_f (r - neighbour mean),
                    R_c (r - conformer centre): the references rotated into the sample by the Kabsch rotation R_f of the atom's fragment (on its rigid set: exact)
                    and R_c of its conformer (approximate for a flexible conformer);  1e  their cross products;
             0o     V_x the signed volume of the neighbour triple;  0e  V_ref V_x, |x - fragment centre|, the Kabsch residuals of its fragment and conformer
  fragments  1o     centre - conformer centre, centre - centroid, the mean bond vector to the neighbouring fragments in the sample and in the reference (R_f),
                    member centre - rigid-set centre (R_f);  1e  cross products;  0e  the Kabsch residual, |centre - conformer centre|, the bonds
  conformers 1o     centre - centroid, the template (R_chain (template - chain centre), the directions to the chain neighbours);  1e  their cross product;
             0e     the Kabsch residual
A conformer without a reference conformer (CCD entries without coordinates) has no rotation, no reference vectors and no residual.
"""
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from Pomelo.models.encoder import Conditions
from Pomelo.models.primitives import EquivariantLinear, EquivariantTransformer, GeometricProduct, EquivariantNormLinear, EquivariantRMSNorm
from Pomelo.models.primitives.geometry import count, gather, kabsch, rotate, scatter_mean, scatter_sum, signed_volume, squash
from Pomelo.models.primitives.layers import f32

GEOM = 4.0                      # the normalised coordinates (sigma_data = 16 Angstrom) times 4: positions in units of 4 Angstrom
NOISY_ATOM = {"0e": 4, "0o": 1, "1o": 7, "1e": 3}
NOISY_FRAG = {"0e": 3, "1o": 5, "1e": 2}
NOISY_CONF = {"0e": 1, "1o": 4, "1e": 1}


class Noisy(NamedTuple):
    """the noisy features of the three scales [S, N, (3,) C] (the fragments and conformers have no 0o)"""
    atom_0e: torch.Tensor
    atom_0o: torch.Tensor
    atom_1o: torch.Tensor
    atom_1e: torch.Tensor
    frag_0e: torch.Tensor
    frag_1o: torch.Tensor
    frag_1e: torch.Tensor
    conf_0e: torch.Tensor
    conf_1o: torch.Tensor
    conf_1e: torch.Tensor


def float32(method):
    """a part of the decoder between the transformers in float32 under any autocast (it reads the per-structure conditions, whose gradients are the sums over
    the samples, and writes the streams); compiled, Pomelo.prepare_training switches autocast off around it as well (inside a compiled function the switch
    holds in the forward only)"""
    def region(self, *args):
        with torch.autocast("cuda", enabled=False):
            return method(self, *args)
    region.__name__ = method.__name__
    return region


def scalars(mult) -> dict:
    return {"0e": mult["0e"], "0o": mult["0o"]}


class NoisyFeatures(nn.Module):
    """the geometric inputs of the three scales from the noisy positions (see the module docstring); no parameters, no gradient"""

    def __init__(self, centroid_length: float) -> None:
        super().__init__()
        self.centroid_length = centroid_length

    @torch.no_grad()
    def forward(self, pos, frag_pos, conf_pos, b) -> Noisy:
        """pos [S, Na, 3], frag_pos [S, Nf, 3], conf_pos [S, Nc, 3] (units of 4 A)"""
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
        atom_0e = torch.stack([b["v_ref"] * v_x, u_frag.norm(dim=-1), gather(sq1(res_f), a2f), gather(sq1(res_c), a2c)], -1) * ma
        atom_1o = torch.stack([u_conf, u_frag, u_nbr, sq(pos, self.centroid_length), rf, rfn, rcv], -1) * ma[..., None]
        atom_1e = torch.stack([cross(u_nbr, u_frag), cross(u_nbr, u_conf), cross(rfn, rf)], -1) * ma[..., None]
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
        frag_0e = torch.stack([sq1(res_f), u_fc.norm(dim=-1), (n_b / 4).expand_as(res_f)], -1) * mf
        frag_1o = torch.stack([u_fc, sq(frag_pos, self.centroid_length), ux, ur, off], -1) * mf[..., None]
        frag_1e = torch.stack([cross(ux, ur), cross(u_fc, ur)], -1) * mf[..., None]
        # the conformers: the template, every chain rotated onto the conformer centres of the sample
        on, tp, chain = b["templ_on"], b["templ_pos"] / GEOM, b["asym_id"]
        r_t, t_c, _ = kabsch(conf_pos, tp, chain, on, nc)
        rt = gather(r_t, chain)
        step = lambda nxt: torch.where((nxt >= 0)[..., None], gather(tp, nxt.clamp(min=0)) - tp, torch.zeros_like(tp))
        vn, vp = sq(rotate(rt, step(b["templ_next"])), 1.0), sq(rotate(rt, step(b["templ_prev"])), 1.0)
        mt, mc = on[..., None], cm[..., None]
        conf_0e = sq1(res_c)[..., None] * mc
        conf_1o = torch.stack([sq(conf_pos, self.centroid_length) * mc, sq(rotate(rt, t_c), self.centroid_length) * mt, vn * mt, vp * mt], -1)
        conf_1e = (cross(vn, vp) * mt)[..., None]
        return Noisy(atom_0e, v_x[..., None] * ma, atom_1o, atom_1e, frag_0e, frag_1o, frag_1e, conf_0e, conf_1o, conf_1e)


class Down(nn.Module):
    """the stream of a coarser scale: the mean over its members of linear(norm(fine)) (silu on 0e) + its conditions (0e, 0o) + linear(its noisy features)"""

    def __init__(self, c_fine, c, noisy) -> None:
        super().__init__()
        self.proj = EquivariantNormLinear(c_fine, c)
        self.cond = EquivariantNormLinear(scalars(c), scalars(c))
        self.linear_noisy = EquivariantLinear(noisy, {"0e": c["0e"], "1o": c["1o"], "1e": c["1e"]})

    def forward(self, fine, cond_0e, cond_0o, noisy_0e, noisy_1o, noisy_1e, member, fine_mask, n):
        """fine: the four kinds of the finer stream; member [B, N_fine]: the row of every fine row -> the four kinds of this scale"""
        fine_0e, fine_0o, fine_1o, fine_1e = fine
        p0e, p0o, p1o, p1e = self.proj(f32(fine_0e), f32(fine_0o), f32(fine_1o), f32(fine_1e))
        x0e = scatter_mean(F.silu(p0e), member, n, fine_mask)
        x0o = scatter_mean(p0o, member, n, fine_mask)
        x1o = scatter_mean(p1o, member, n, fine_mask)
        x1e = scatter_mean(p1e, member, n, fine_mask)
        c0e, c0o, _, _ = self.cond(f32(cond_0e), f32(cond_0o))
        n0e, _, n1o, n1e = self.linear_noisy(f32(noisy_0e), None, f32(noisy_1o), f32(noisy_1e))
        return x0e + c0e + n0e, x0o + c0o, x1o + n1o, x1e + n1e


class Up(nn.Module):
    """fine += linear(norm(coarse)) of the coarse row of every fine row"""

    def __init__(self, c, c_fine) -> None:
        super().__init__()
        self.proj = EquivariantNormLinear(c, c_fine)

    def forward(self, fine, coarse, member):
        fine_0e, fine_0o, fine_1o, fine_1e = fine
        coarse_0e, coarse_0o, coarse_1o, coarse_1e = coarse
        d0e, d0o, d1o, d1e = self.proj(f32(coarse_0e), f32(coarse_0o), f32(coarse_1o), f32(coarse_1e))
        x0e = f32(fine_0e) + gather(d0e, member)
        x0o = f32(fine_0o) + gather(d0o, member)
        x1o = f32(fine_1o) + gather(d1o, member)
        x1e = f32(fine_1e) + gather(d1e, member)
        return x0e, x0o, x1o, x1e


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
        ca, cf, cc = dict(c_atom), dict(c_frag), dict(c_conf)
        att = dict(head=head, rope_res=rope_res, rope_chain=rope_chain, chain_codes=chain_codes, direction_length=direction_length)
        self.noisy = NoisyFeatures(centroid_length)
        # the atom stream: the noisy features + the conditions of the atom, its fragment and its conformer
        self.linear_noisy = EquivariantLinear(NOISY_ATOM, ca)
        self.cond_atom = EquivariantNormLinear(scalars(ca), scalars(ca))
        self.cond_frag = EquivariantNormLinear(scalars(cf), scalars(ca))
        self.cond_conf = EquivariantNormLinear(scalars(cc), scalars(ca))
        # the U
        self.atom_down = EquivariantTransformer(ca, heads_atom, width_product=product_atom, no_blocks=blocks_atom, **att)
        self.to_frag = Down(ca, cf, NOISY_FRAG)
        self.frag_down = EquivariantTransformer(cf, heads_frag, width_product=product_frag, no_blocks=blocks_frag, **att)
        self.to_conf = Down(cf, cc, NOISY_CONF)
        self.conf_trunk = EquivariantTransformer(cc, heads_conf, width_product=product_conf, no_blocks=blocks_conf, **att)
        self.conf_to_frag = Up(cc, cf)
        self.frag_up = EquivariantTransformer(cf, heads_frag, width_product=product_frag, no_blocks=blocks_frag, **att)
        self.frag_to_atom = Up(cf, ca)
        self.atom_up = EquivariantTransformer(ca, heads_atom, width_product=product_atom, no_blocks=blocks_atom, **att)
        # the velocity: one polar vector per atom from the atom stream (products) and the 1o channels of its fragment and conformer
        self.head_norm = EquivariantRMSNorm(ca)
        self.head_atom = GeometricProduct(ca, 8, {"1o": 1})
        self.head_frag = EquivariantNormLinear({"1o": cf["1o"]}, {"1o": 1})
        self.head_conf = EquivariantNormLinear({"1o": cc["1o"]}, {"1o": 1})

    def transformers(self):
        return [self.atom_down, self.frag_down, self.conf_trunk, self.frag_up, self.atom_up]

    def forward(self, batch, x: torch.Tensor, cond: Conditions) -> torch.Tensor:
        """x [S, Na, 3] the noisy coordinates (normalised) -> the velocity [S, Na, 3] (0 at the padding); every stream: its four kinds"""
        b = batch
        atom, pos, frag_pos, conf_pos, noisy = self.embed(x, b, cond)
        atom = self.atom_down(*atom, pos, cond.atom_geo)
        frag = self.down_to_frag(atom, cond, noisy, b)
        frag = self.frag_down(*frag, frag_pos, cond.frag_geo)
        conf = self.down_to_conf(frag, cond, noisy, b)
        conf = self.conf_trunk(*conf, conf_pos, cond.conf_geo)
        frag = self.up_to_frag(frag, conf, b)
        frag = self.frag_up(*frag, frag_pos, cond.frag_geo)
        atom = self.up_to_atom(atom, frag, b)
        atom = self.atom_up(*atom, pos, cond.atom_geo)
        return self.velocity(atom, frag[2], conf[2], b)

    # the parts between the transformers: float32 regions (compiled as regions of their own while training, Pomelo.prepare_training)
    @float32
    def embed(self, x, b, cond: Conditions):
        """-> the atom stream, the positions of the atoms, fragments and conformers [S, N, 3] (centred), the noisy features"""
        am = b["atom_mask"]
        x = f32(x) * GEOM * am[..., None]
        pos = (x - x.sum(1, keepdim=True) / am.sum(-1)[:, None, None]) * am[..., None]
        frag_pos = scatter_mean(pos, b["atom_to_frag"], b["frag_mask"].shape[-1], am)
        conf_pos = scatter_mean(pos, b["atom_to_conf"], b["conf_mask"].shape[-1], am)
        noisy = self.noisy(pos, frag_pos, conf_pos, b)
        x0e, x0o, x1o, x1e = self.linear_noisy(noisy.atom_0e, noisy.atom_0o, noisy.atom_1o, noisy.atom_1e)
        c0e, c0o, _, _ = self.cond_atom(f32(cond.atom_0e), f32(cond.atom_0o))
        f0e, f0o, _, _ = self.cond_frag(f32(cond.frag_0e), f32(cond.frag_0o))
        s0e, s0o, _, _ = self.cond_conf(f32(cond.conf_0e), f32(cond.conf_0o))
        a2f, a2c = b["atom_to_frag"], b["atom_to_conf"]
        x0e = x0e + c0e + gather(f0e, a2f) + gather(s0e, a2c)
        x0o = x0o + c0o + gather(f0o, a2f) + gather(s0o, a2c)
        return (x0e, x0o, x1o, x1e), pos, frag_pos, conf_pos, noisy

    @float32
    def down_to_frag(self, atom, cond: Conditions, noisy: Noisy, b):
        return self.to_frag(atom, cond.frag_0e, cond.frag_0o, noisy.frag_0e, noisy.frag_1o, noisy.frag_1e, b["atom_to_frag"], b["atom_mask"],
                            b["frag_mask"].shape[-1])

    @float32
    def down_to_conf(self, frag, cond: Conditions, noisy: Noisy, b):
        return self.to_conf(frag, cond.conf_0e, cond.conf_0o, noisy.conf_0e, noisy.conf_1o, noisy.conf_1e, b["frag_to_conf"], b["frag_mask"],
                            b["conf_mask"].shape[-1])

    @float32
    def up_to_frag(self, frag, conf, b):
        return self.conf_to_frag(frag, conf, b["frag_to_conf"])

    @float32
    def up_to_atom(self, atom, frag, b):
        return self.frag_to_atom(atom, frag, b["atom_to_frag"])

    @float32
    def velocity(self, atom, frag_1o, conf_1o, b):
        out = self.head_atom(*self.head_norm(*atom))[2][..., 0]
        out = out + gather(self.head_frag(None, None, frag_1o)[2][..., 0], b["atom_to_frag"])
        out = out + gather(self.head_conf(None, None, conf_1o)[2][..., 0], b["atom_to_conf"])
        return out * b["atom_mask"][..., None]
