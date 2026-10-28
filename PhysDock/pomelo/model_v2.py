"""Pomelo v2: the plain Pomelo (no AdaLN, no time input, Peri-LN; flow matching) on three nested scales, atoms a -> fragments f (the rigid groups of
PhysDock.data.rigid_groups) -> conformers s (residues, ligand molecules), with the features of PhysDock.data.multiscale (features.multiscale=true). There is no
token of the old kind: a ligand is one conformer, and every map goes atom -> fragment -> conformer.

  encoder (MultiscaleEncoder, once per structure, float32, no coordinates): the scalars (0e, 0o) of every scale
      atoms      a0e = linear(atom features, flags) -> message passing along the bonds (one map per bond feature);  a0o = v_ref * linear(a0e)
      fragments  f0e = linear(fragment features) + pool(silu(linear(a0e))) -> message passing along the bonds between fragments;  f0o = linear(pool(a0o))
      conformers s0e = linear(conformer features) + pool(silu(linear(f0e))) -> message passing along the bonds between conformers;  s0o = linear(pool(f0o))
      and the static geometry of the attentions of every scale: RoPE (residue index, chain) and the chain / entity codes of the conformers, inherited by their
      fragments and atoms; the key masks (the padding)
  decoder (MultiscaleDecoder, per noisy sample): a U-Net of plain DiTs, every attention global with the distance of the noisy sample (positions: the atoms, the
  centres of the fragments, the centres of the conformers)
      a = atom DiT(noisy atom vectors + conditions of a, f, s)
      f = fragment DiT(pool(a) + conditions of f, s + noisy fragment vectors)
      s = conformer DiT(pool(f) + conditions of s + noisy conformer vectors, the template)
      f = fragment DiT(f + unpool(s))           (the skip: the f of the down path)
      a = atom DiT(a + unpool(f))               (the skip: the a of the down path)
      out = head(a) + head(f)[atom -> fragment] + head(s)[atom -> conformer]   (a polar vector per atom)

The vector inputs (each squashed: bounded)
  atoms      1o  x - conformer centre, x - fragment centre, x - bonded-neighbour mean, x - centroid; R_f (r - rigid-set centre), R_f (r - bonded-neighbour mean),
                 R_c (r - conformer centre): the references rotated into the sample by the Kabsch rotation R_f of the atom's fragment (on its rigid set: exact) and
                 R_c of its conformer (all atoms: approximate for a flexible conformer)
             1e  their cross products;  0o  V_x the signed volume of the neighbour triple in the sample;  0e V_ref V_x, |x - fragment centre|, the Kabsch residuals
  fragments  1o  centre - conformer centre, centre - centroid, the mean bond vector to the neighbouring fragments in the sample and in the reference (R_f), the
                 member centre - rigid-set centre (R_f);  1e  cross products;  0e  the Kabsch residual, |centre - conformer centre|, the bonds to other fragments
  conformers 1o  centre - centroid, the template (R_chain (template - chain centre), the directions to the chain neighbours);  1e  their cross product;
             0e  the Kabsch residual of the conformer

    python scripts/train/train.py --config-name train_pomelo network=pomelo_v2 model=v2 features.multiscale=true val_features.multiscale=true
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from PhysDock.data.multiscale import N_ATOM_FEAT, N_BOND_FEAT, N_CONF_FEAT, N_FRAG_FEAT
from PhysDock.models.diffusion import build_diffuser
from PhysDock.pomelo.decoders import GEOM, _f32, _stream, broadcast, full_precision
from PhysDock.pomelo.model import Pomelo
from PhysDock.pomelo.primitives import geometry as G
from PhysDock.pomelo.primitives.alignment import kabsch, rotate
from PhysDock.pomelo.primitives.attentions import rope_angles
from PhysDock.pomelo.primitives.geometry import signed_volume
from PhysDock.pomelo.primitives.irreps import Feats, GeometricProduct, Mult, NormLinear, TypedLinear, TypedNorm, add
from PhysDock.pomelo.primitives.relations import chain_entity_codes
from PhysDock.pomelo.primitives.transformers import TypedDiT

N_ATOM_FLAGS, N_FRAG_FLAGS = 6, 3
REF_UNIT = 4.0                  # Angstrom: the references in the units of the decoder (GEOM: the normalised coordinates times 4)


def _f32t(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.promote_types(x.dtype, torch.float32))


def pool(p: torch.Tensor, h: Feats) -> Feats:
    """the mean over the members: p [M, N] (rows normalised), h {kind: [B, N, ...]} -> [B, M, ...]"""
    return {k: torch.einsum("mn,bn...->bm...", p, v) for k, v in h.items()}


def gather(h: Feats, idx: torch.Tensor) -> Feats:
    """every member reads its unit: h {kind: [B, M, ...]}, idx [N] -> [B, N, ...]"""
    return {k: v[:, idx] for k, v in h.items()}


def pool_matrix(idx: torch.Tensor, mask: torch.Tensor, n: int) -> torch.Tensor:
    """[n, N]: the mean over the real members of every unit"""
    p = F.one_hot(idx, n).T.to(mask.dtype) * mask[None]
    return p / p.sum(1, keepdim=True).clamp(min=1)


class EdgeMessagePassing(nn.Module):
    """rounds of h_i += in_graph_i * MLP(norm(sum over the edges j -> i of sum_k e_k W_k h_j)): one linear map per edge feature (R-GCN) on a sparse edge list;
    the last layer of every MLP starts at 0 (a no-op at the start)"""

    def __init__(self, dim: int, n_edge: int, rounds: int) -> None:
        super().__init__()
        self.n_edge = n_edge
        self.rounds = nn.ModuleList([nn.ModuleDict({"edge": nn.Linear(dim, n_edge * dim, bias=False), "norm": nn.LayerNorm(dim),
                                                    "up": nn.Linear(dim, 2 * dim, bias=False), "down": nn.Linear(dim, dim, bias=False)}) for _ in range(rounds)])
        for r in self.rounds:
            nn.init.zeros_(r["down"].weight)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, e: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """h [N, D], src / dst [E] (both directions of every edge), e [E, K], valid [E] -> h (changed at the nodes with an edge only)"""
        n = h.shape[0]
        w = e * valid[:, None]
        in_graph = (torch.zeros(n, dtype=h.dtype, device=h.device).index_add(0, dst, valid) > 0).to(h.dtype)[:, None]
        for r in self.rounds:
            m = (r["edge"](h)[src].unflatten(-1, (self.n_edge, -1)) * w[..., None]).sum(1)
            msg = torch.zeros_like(h).index_add(0, dst, m)
            u, g = r["up"](r["norm"](msg)).chunk(2, -1)
            h = h + in_graph * r["down"](F.silu(u) * g)
        return h


def geometry(valid: torch.Tensor, angles: torch.Tensor, ids: torch.Tensor, codes: torch.Tensor) -> Dict[str, torch.Tensor]:
    """the static geometry of a global attention over the rows of one scale (the padding at the end)"""
    n = valid.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=valid.device)
    return {"mask": valid[None].expand(n, n) | eye, "angles": angles, "n_valid": valid.sum().to(torch.int32).reshape(1), "ids": ids,
            "codes": codes * valid.to(codes.dtype)[:, None]}


class MultiscaleEncoder(nn.Module):
    """the features of PhysDock.data.multiscale -> the scalar conditions of the three scales and what the decoder reads (see the module docstring).

    Args:
        c_a, c_f, c_s: channels of every kind of the atom / fragment / conformer stream (their scalar kinds are the conditions)
        rounds_atom, rounds_fragment, rounds_conformer: rounds of message passing along the bonds / the bonds between fragments / between conformers
        rope_res, rope_chain: RoPE frequencies of the residue index / of the chain index
        chain_codes: size of the random orthonormal chain / entity codes (0: none)
    """

    def __init__(self, c_a: Mult, c_f: Mult, c_s: Mult, rounds_atom: int = 2, rounds_fragment: int = 2, rounds_conformer: int = 1, rope_res: int = 9,
                 rope_chain: int = 3, chain_codes: int = 16) -> None:
        super().__init__()
        ea, ef, es = c_a["0e"], c_f["0e"], c_s["0e"]
        self.rope_res, self.rope_chain, self.chain_codes = rope_res, rope_chain, chain_codes
        self.linear_atom = nn.Linear(N_ATOM_FEAT + N_ATOM_FLAGS, ea, bias=False)
        self.mp_atom = EdgeMessagePassing(ea, N_BOND_FEAT, rounds_atom)
        self.linear_v = nn.Linear(ea, c_a["0o"], bias=False)                                      # times V_ref: 0e -> 0o (no bias)
        self.linear_frag = nn.Linear(N_FRAG_FEAT + N_FRAG_FLAGS, ef, bias=False)
        self.linear_af, self.linear_afo = nn.Linear(ea, ef), nn.Linear(c_a["0o"], c_f["0o"], bias=False)
        self.mp_frag = EdgeMessagePassing(ef, N_BOND_FEAT, rounds_fragment)
        self.linear_conf = nn.Linear(N_CONF_FEAT, es, bias=False)
        self.linear_fs, self.linear_fso = nn.Linear(ef, es), nn.Linear(c_f["0o"], c_s["0o"], bias=False)
        self.mp_conf = EdgeMessagePassing(es, N_BOND_FEAT, rounds_conformer)

    def forward(self, b: Dict[str, torch.Tensor]) -> Dict[str, object]:
        dt = b["x_gt"].dtype
        am, fm, cm = b["atom_mask"].to(dt), b["fragment_mask"].to(dt), b["token_mask"].to(dt)
        na, nf, nc = am.shape[0], fm.shape[0], cm.shape[0]
        a2f, a2c, f2c = b["atom_to_fragment"], b["atom_to_conformer"], b["fragment_to_conformer"]
        p_fa, p_cf, p_ca = pool_matrix(a2f, am, nf), pool_matrix(f2c, fm, nc), pool_matrix(a2c, am, nc)
        bi, bj, bm = b["bond_index"][:, 0], b["bond_index"][:, 1], b["bond_mask"].to(dt)
        src, dst = torch.cat([bi, bj]), torch.cat([bj, bi])
        e, v = torch.cat([b["bond_feat"], b["bond_feat"]]).to(dt), torch.cat([bm, bm])
        n_nbr = torch.zeros(na, dtype=dt, device=am.device).index_add(0, dst, v * (a2c[src] == a2c[dst]).to(dt))
        flags_a = torch.stack([b["is_protein"][a2c], b["is_ligand"][a2c], b["is_pocket"][a2c], b["frag_feat"][a2f, 3], b["has3"], (n_nbr > 0).to(dt)], -1).to(dt)
        a0e = self.linear_atom(torch.cat([b["atom_feat"].to(dt), flags_a], -1)) * am[:, None]
        a0e = self.mp_atom(a0e, src, dst, e, v) * am[:, None]
        a0o = b["v_ref"].to(dt)[:, None] * self.linear_v(a0e)
        flags_f = torch.stack([b["is_protein"][f2c], b["is_ligand"][f2c], b["is_pocket"][f2c]], -1).to(dt)
        f0e = (self.linear_frag(torch.cat([b["frag_feat"].to(dt), flags_f], -1)) + p_fa @ F.silu(self.linear_af(a0e))) * fm[:, None]
        f0e = self.mp_frag(f0e, a2f[src], a2f[dst], e, v * (a2f[src] != a2f[dst]).to(dt)) * fm[:, None]
        f0o = self.linear_afo(p_fa @ a0o)
        s0e = (self.linear_conf(b["conf_feat"].to(dt)) + p_cf @ F.silu(self.linear_fs(f0e))) * cm[:, None]
        s0e = self.mp_conf(s0e, a2c[src], a2c[dst], e, v * (a2c[src] != a2c[dst]).to(dt)) * cm[:, None]
        s0o = self.linear_fso(p_cf @ f0o)
        angles = rope_angles(b["residue_index"], b["asym_id"], self.rope_res, self.rope_chain, dt)
        codes = chain_entity_codes(b, cm, self.chain_codes).to(dt) if self.chain_codes else torch.zeros(nc, 0, dtype=dt, device=am.device)
        ids = torch.stack([b["asym_id"], b["entity_id"]], -1).to(torch.int32)
        unit = 1.0 / REF_UNIT
        return {"a": {"0e": a0e, "0o": a0o}, "f": {"0e": f0e, "0o": f0o}, "s": {"0e": s0e, "0o": s0o},
                "atom_mask": am, "fragment_mask": fm, "token_mask": cm, "atom_to_fragment": a2f, "atom_to_conformer": a2c, "fragment_to_conformer": f2c,
                "p_fa": p_fa, "p_cf": p_cf, "p_ca": p_ca, "n_atoms": na,
                "rs_fragment": b["rs_fragment"], "rs_atom": b["rs_atom"], "rs_ref": b["rs_ref"].to(dt) * unit, "atom_rs": b["atom_rs"],
                "rs_mask": b["rs_mask"].to(dt) * b["conf_has_ref"].to(dt)[f2c[b["rs_fragment"]]],      # (no reference conformer: no rotation, no vectors, no residual)
                "ref_f_nbr": b["ref_f_nbr"].to(dt) * unit, "ref_conf": b["ref_conf"].to(dt) * unit, "frag_ref_offset": b["frag_ref_offset"].to(dt) * unit,
                "v_ref": b["v_ref"].to(dt), "conf_has_ref": b["conf_has_ref"].to(dt), "nbr3": b["nbr3"], "has3": b["has3"].to(dt) > 0,
                "bond_index": b["bond_index"], "bond_mask": bm, "bond_ref": b["bond_ref"].to(dt) * unit,
                "templ_pos": b["templ_pos"].to(dt) * unit, "templ_on": b["templ_on"] > 0, "templ_chain": b["asym_id"], "templ_next": b["templ_next"],
                "templ_prev": b["templ_prev"],
                "atom_geo": geometry(am > 0, angles[a2c], ids[a2c], codes[a2c]), "fragment_geo": geometry(fm > 0, angles[f2c], ids[f2c], codes[f2c]),
                "conformer_geo": geometry(cm > 0, angles, ids, codes)}


class MultiscaleDecoder(nn.Module):
    """the U-Net of plain DiTs over atoms, fragments and conformers (see the module docstring); PhysDock's decoder interface forward(batch, x_in, t_in, conds)
    (t_in ignored: no time input).

    Args:
        c_a, c_f, c_s: channels of every kind of the three streams
        c_head_atom, c_head_fragment, c_head_conformer: channels of every kind in one attention head; no_heads_*: heads
        no_blocks_atom, no_blocks_fragment: blocks of the atom / fragment DiT on each side of the U; no_blocks_conformer: blocks of the conformer DiT
        c_product_*: channels of every product of the GeometricProduct of a block
        hidden_align, rope_res, rope_chain, chain_codes, direction_length, zero_gates, peri_ln: the blocks (PhysDock.pomelo.primitives.transformers.TypedDiTBlock)
        centroid_length: the vectors to the centroid squashed at this length (units of 4 A)
    """

    def __init__(self, c_a: Mult, c_f: Mult, c_s: Mult, c_head_atom: Mult = None, c_head_fragment: Mult = None, c_head_conformer: Mult = None,
                 no_heads_atom: int = 4, no_heads_fragment: int = 8, no_heads_conformer: int = 16, no_blocks_atom: int = 3, no_blocks_fragment: int = 4,
                 no_blocks_conformer: int = 9, c_product_atom: int = 16, c_product_fragment: int = 24, c_product_conformer: int = 32, hidden_align: Mult = None,
                 rope_res: int = 9, rope_chain: int = 3, chain_codes: int = 16, centroid_length: float = 16.0, direction_length: float = 8.0,
                 zero_gates: bool = True, peri_ln: bool = True) -> None:
        super().__init__()
        ma, mf, ms = dict(c_a), dict(c_f), dict(c_s)
        self.centroid_length = centroid_length
        sa, sf, ss = ({k: m[k] for k in G.SCALAR_KINDS} for m in (ma, mf, ms))
        vec = lambda m: {k: m[k] for k in ("0e", "1o", "1e")}
        block = dict(c_t=1, rope_res=rope_res, rope_chain=rope_chain, direction_length=direction_length, chain_codes=chain_codes, hidden_align=hidden_align,
                     zero_gates=zero_gates, peri_ln=peri_ln, adaln=False)
        dit = lambda n, m, heads, cp, ch: TypedDiT(n, mult=m, no_heads=heads, c_product=cp, c_head=ch, **block)
        self.atom_down = dit(no_blocks_atom, ma, no_heads_atom, c_product_atom, c_head_atom)
        self.fragment_down = dit(no_blocks_fragment, mf, no_heads_fragment, c_product_fragment, c_head_fragment)
        self.conformer_dit = dit(no_blocks_conformer, ms, no_heads_conformer, c_product_conformer, c_head_conformer)
        self.fragment_up = dit(no_blocks_fragment, mf, no_heads_fragment, c_product_fragment, c_head_fragment)
        self.atom_up = dit(no_blocks_atom, ma, no_heads_atom, c_product_atom, c_head_atom)
        self.cond_a, self.cond_f_to_a, self.cond_s_to_a = NormLinear(sa, sa), NormLinear(sf, sa, bias=False), NormLinear(ss, sa, bias=False)
        self.cond_f, self.cond_s_to_f, self.cond_s = NormLinear(sf, sf), NormLinear(ss, sf, bias=False), NormLinear(ss, ss)
        self.linear_noisy_a = TypedLinear({"0e": 4, "0o": 1, "1o": 7, "1e": 3}, ma, bias=False)
        self.linear_noisy_f = TypedLinear({"0e": 3, "1o": 5, "1e": 2}, vec(mf), bias=False)
        self.linear_noisy_s = TypedLinear({"0e": 1, "1o": 4, "1e": 1}, vec(ms), bias=False)
        self.norm_af, self.linear_af = TypedNorm(ma), TypedLinear(ma, mf)                            # down: silu(linear(norm(a))) pooled (PhysDock's downscale)
        self.norm_fs, self.linear_fs = TypedNorm(mf), TypedLinear(mf, ms)
        self.linear_sf, self.linear_fa = NormLinear(ms, mf), NormLinear(mf, ma)                      # up: the coarse stream added to the fine one (the skip)
        self.product_r = GeometricProduct(ma, {"1o": 8}, channels=8)
        self.linear_r = TypedLinear({"1o": 8}, {"1o": 1}, bias=False)
        self.linear_r_f = NormLinear({"1o": mf["1o"]}, {"1o": 1}, bias=False)
        self.linear_r_s = NormLinear({"1o": ms["1o"]}, {"1o": 1}, bias=False)

    def condition(self, batch, conds):
        return conds

    def forward(self, batch, x_in: torch.Tensor, t_in: torch.Tensor, c: Dict[str, object]) -> torch.Tensor:
        """x_in [B, Na, 3]: the preconditioned noisy coordinates, c: the encoder's outputs -> F [B, Na, 3] (0 at the padding)"""
        a, pos, cf, cc, noisy_f, noisy_s, t = self.inputs(x_in, c)
        a = self.atom_down(a, pos, t, c["atom_geo"])
        f = self.to_fragments(a, noisy_f, c)
        f = self.fragment_down(f, cf, t, c["fragment_geo"])
        s = self.to_conformers(f, noisy_s, c)
        s = self.conformer_dit(s, cc, t, c["conformer_geo"])
        f = self.up_fragments(f, s, c)
        f = self.fragment_up(f, cf, t, c["fragment_geo"])
        a = self.up_atoms(a, f, c)
        a = self.atom_up(a, pos, t, c["atom_geo"])
        return self.heads(a, f, s, c, x_in.shape[1])

    # ------------------------------------------------------------------ the noisy features (float32, no gradient to the geometry)
    def noisy_features(self, pos: torch.Tensor, cf: torch.Tensor, cc: torch.Tensor, c):
        am, fm = c["atom_mask"], c["fragment_mask"]
        a2f, a2c, f2c = c["atom_to_fragment"], c["atom_to_conformer"], c["fragment_to_conformer"]
        nf, nc, b = fm.shape[0], c["token_mask"].shape[0], pos.shape[0]
        sq = lambda v, length=1.0: G.squash(v, length)
        # the fragments: Kabsch on the rigid sets
        rs_f, rs_m = c["rs_fragment"], c["rs_mask"]
        xe = pos[:, c["rs_atom"]]
        r_f, yc = kabsch(xe, c["rs_ref"], rs_f, rs_m, nf)
        cnt = torch.zeros(nf, dtype=pos.dtype, device=pos.device).index_add(0, rs_f, rs_m).clamp(min=1)
        cx = torch.zeros(b, nf, 3, dtype=pos.dtype, device=pos.device).index_add(1, rs_f, xe * rs_m[None, :, None]) / cnt[None, :, None]
        fit = rotate(r_f[:, rs_f], yc) - (xe - cx[:, rs_f])
        res_f = (torch.zeros(b, nf, dtype=pos.dtype, device=pos.device).index_add(1, rs_f, fit.square().sum(-1) * rs_m) / cnt).sqrt()
        ra = r_f[:, a2f]
        ref_f, ref_fn = rotate(ra, yc[c["atom_rs"]]), rotate(ra, c["ref_f_nbr"])
        # the conformers: Kabsch on all their atoms
        r_c, ycc = kabsch(pos, c["ref_conf"], a2c, am, nc)
        rc_a = r_c[:, a2c]
        cntc = torch.zeros(nc, dtype=pos.dtype, device=pos.device).index_add(0, a2c, am).clamp(min=1)
        fitc = rotate(rc_a, ycc) - (pos - cc[:, a2c])
        res_c = (torch.zeros(b, nc, dtype=pos.dtype, device=pos.device).index_add(1, a2c, fitc.square().sum(-1) * am) / cntc).sqrt() * c["conf_has_ref"]
        ref_c = rotate(rc_a, ycc)
        # the bonded neighbours inside the components
        bi, bj, bm = c["bond_index"][:, 0], c["bond_index"][:, 1], c["bond_mask"]
        intra = bm * (a2c[bi] == a2c[bj]).to(bm.dtype)
        src, dst, w = torch.cat([bi, bj]), torch.cat([bj, bi]), torch.cat([intra, intra])
        nsum = torch.zeros_like(pos).index_add(1, dst, pos[:, src] * w[None, :, None])
        ncnt = torch.zeros(pos.shape[1], dtype=pos.dtype, device=pos.device).index_add(0, dst, w)
        v_nbr = torch.where(ncnt[None, :, None] > 0, pos - nsum / ncnt.clamp(min=1)[None, :, None], torch.zeros_like(pos))
        u_conf, u_frag, u_nbr = sq(pos - cc[:, a2c]), sq(pos - cf[:, a2f]), sq(v_nbr)
        rf, rfn, rcv = sq(ref_f, 2.0), sq(ref_fn), sq(ref_c, 2.0)
        v_x = signed_volume(pos, c["nbr3"], c["has3"])
        cross = lambda u, v: torch.linalg.cross(u, v, dim=-1)
        ma = am[None, :, None]
        noisy_a = {"0e": torch.stack([c["v_ref"][None] * v_x, u_frag.norm(dim=-1), sq(res_f[..., None], 1.0)[..., 0][:, a2f], sq(res_c[..., None], 1.0)[..., 0][:, a2c]], -1) * ma,
                   "0o": v_x[..., None] * ma,
                   "1o": torch.stack([u_conf, u_frag, u_nbr, sq(pos, self.centroid_length), rf, rfn, rcv], -1) * ma[..., None],
                   "1e": torch.stack([cross(u_nbr, u_frag), cross(u_nbr, u_conf), cross(rfn, rf)], -1) * ma[..., None]}
        # the fragments: the bonds to the neighbouring fragments, in the sample and in the reference of the fragment
        bnd = bm * (a2f[bi] != a2f[bj]).to(bm.dtype)
        has_ref = bnd * (a2c[bi] == a2c[bj]).to(bm.dtype)
        d = pos[:, bj] - pos[:, bi]
        ref0, ref1 = rotate(r_f[:, a2f[bi]], c["bond_ref"][:, 0]), rotate(r_f[:, a2f[bj]], c["bond_ref"][:, 1])
        fi, fj = a2f[bi], a2f[bj]
        z3 = torch.zeros(b, nf, 3, dtype=pos.dtype, device=pos.device)
        out_x = z3.index_add(1, fi, d * bnd[None, :, None]).index_add(1, fj, -d * bnd[None, :, None])
        out_r = z3.index_add(1, fi, ref0 * has_ref[None, :, None]).index_add(1, fj, ref1 * has_ref[None, :, None])
        z1 = torch.zeros(nf, dtype=pos.dtype, device=pos.device)
        n_b, n_r = z1.index_add(0, fi, bnd).index_add(0, fj, bnd), z1.index_add(0, fi, has_ref).index_add(0, fj, has_ref)
        ux, ur = sq(out_x / n_b.clamp(min=1)[None, :, None]), sq(out_r / n_r.clamp(min=1)[None, :, None])
        u_fc, off = sq(cf - cc[:, f2c]), sq(rotate(r_f, c["frag_ref_offset"]))
        mf = fm[None, :, None]
        noisy_f = {"0e": torch.stack([sq(res_f[..., None], 1.0)[..., 0], u_fc.norm(dim=-1), (n_b / 4)[None].expand(b, -1)], -1) * mf,
                   "1o": torch.stack([u_fc, sq(cf, self.centroid_length), ux, ur, off], -1) * mf[..., None],
                   "1e": torch.stack([cross(ux, ur), cross(u_fc, ur)], -1) * mf[..., None]}
        # the conformers: the template, every chain rotated onto the conformer centres of the sample
        on, tp, chain = c["templ_on"], c["templ_pos"], c["templ_chain"]
        r_t, t_c = kabsch(cc, tp, chain, on, nc)
        rt = r_t[:, chain]
        step = lambda nxt: torch.where((nxt >= 0)[:, None], tp[nxt.clamp(min=0)] - tp, torch.zeros_like(tp))
        vc = sq(rotate(rt, t_c), self.centroid_length)
        vn, vp = sq(rotate(rt, step(c["templ_next"]))), sq(rotate(rt, step(c["templ_prev"])))
        mt, mc = on.to(pos.dtype)[None, :, None], c["token_mask"][None, :, None]
        noisy_s = {"0e": sq(res_c[..., None], 1.0) * mc, "1o": torch.stack([sq(cc, self.centroid_length) * mc, vc * mt, vn * mt, vp * mt], -1),
                   "1e": cross(vn, vp)[..., None] * mt[..., None]}
        return noisy_a, noisy_f, noisy_s

    # ------------------------------------------------------------------ the parts between the DiTs (compiled as regions of their own while training)
    def inputs(self, x_in: torch.Tensor, c):
        b = x_in.shape[0]
        am = c["atom_mask"].to(x_in.dtype)
        t = x_in.new_zeros(b, 1)                                                                     # (unused: no time input)
        with torch.autocast(x_in.device.type, enabled=False):
            xg = x_in.to(torch.promote_types(x_in.dtype, torch.float32)) * GEOM * am[None, :, None]
            pos = (xg - xg.sum(1, keepdim=True) / am.sum()) * am[None, :, None]
            cf, cc = torch.einsum("na,bax->bnx", c["p_fa"], pos), torch.einsum("na,bax->bnx", c["p_ca"], pos)
            noisy_a, noisy_f, noisy_s = self.noisy_features(pos, cf, cc, c)
        with full_precision(x_in.device.type):
            cond = add(add(self.cond_a(_f32(c["a"])), {k: v[c["atom_to_fragment"]] for k, v in self.cond_f_to_a(_f32(c["f"])).items()}),
                       {k: v[c["atom_to_conformer"]] for k, v in self.cond_s_to_a(_f32(c["s"])).items()})
            a = add(self.linear_noisy_a(noisy_a), broadcast(cond, b))
        return _stream(a), pos, cf, cc, noisy_f, noisy_s, t

    def to_fragments(self, a: Feats, noisy_f: Feats, c) -> Feats:
        with full_precision(a["0e"].device.type):
            h = self.linear_af(self.norm_af(_f32(a)))
            f = pool(_f32t(c["p_fa"]), {**h, "0e": F.silu(h["0e"])})
            cond = add(self.cond_f(_f32(c["f"])), {k: v[c["fragment_to_conformer"]] for k, v in self.cond_s_to_f(_f32(c["s"])).items()})
            return _stream(add(add(f, broadcast(cond, a["0e"].shape[0])), self.linear_noisy_f(_f32(noisy_f))))

    def to_conformers(self, f: Feats, noisy_s: Feats, c) -> Feats:
        with full_precision(f["0e"].device.type):
            h = self.linear_fs(self.norm_fs(_f32(f)))
            s = pool(_f32t(c["p_cf"]), {**h, "0e": F.silu(h["0e"])})
            return _stream(add(add(s, broadcast(self.cond_s(_f32(c["s"])), f["0e"].shape[0])), self.linear_noisy_s(_f32(noisy_s))))

    def up_fragments(self, f: Feats, s: Feats, c) -> Feats:
        with full_precision(f["0e"].device.type):
            return add(_f32(f), gather(self.linear_sf(_f32(s)), c["fragment_to_conformer"]))

    def up_atoms(self, a: Feats, f: Feats, c) -> Feats:
        with full_precision(a["0e"].device.type):
            return add(_f32(a), gather(self.linear_fa(_f32(f)), c["atom_to_fragment"]))

    def heads(self, a: Feats, f: Feats, s: Feats, c, na: int) -> torch.Tensor:
        am = c["atom_mask"].to(a["0e"].dtype)
        out = (self.linear_r(self.product_r(a))["1o"][..., 0] + self.linear_r_f({"1o": f["1o"]})["1o"][..., 0][:, c["atom_to_fragment"]]
               + self.linear_r_s({"1o": s["1o"]})["1o"][..., 0][:, c["atom_to_conformer"]])
        return (out * am[None, :, None])[:, :na]


class PomeloV2(Pomelo):
    """Pomelo on three scales (configs/pomelo/model/v2.yaml, network pomelo_v2): the interface, the diffuser (flow matching), the float32 encoder, the sampler and
    the training preparation of Pomelo with MultiscaleEncoder and MultiscaleDecoder"""

    REGIONS = ("inputs", "to_fragments", "to_conformers", "up_fragments", "up_atoms", "heads")
    ADAMW_PREFIXES = ("diffusion_conditioning.linear_atom.", "diffusion_conditioning.linear_frag.", "diffusion_conditioning.linear_conf.",
                      "dit.linear_noisy_a.", "dit.linear_noisy_f.", "dit.linear_noisy_s.",                      # the input projections of raw features
                      "dit.product_r.", "dit.linear_r.", "dit.linear_r_f.", "dit.linear_r_s.")                  # the output heads
    ADAMW_SUFFIXES = Pomelo.ADAMW_SUFFIXES

    def __init__(self, num_augmentation_sample: int, encoder, decoder, diffusion, sigma_data: float, backend: str = "torch", xm_k: int = 1) -> None:
        nn.Module.__init__(self)
        if backend not in ("torch", "triton"):
            raise ValueError(f"backend must be torch or triton, got {backend!r}")
        if num_augmentation_sample % xm_k:
            raise ValueError(f"num_augmentation_sample {num_augmentation_sample} is not a multiple of xm_k {xm_k}")
        if diffusion.get("type") != "linear":
            raise ValueError(f"Pomelo supports diffusion.type linear (flow matching) only, got {diffusion.get('type')!r}")
        self.num_augmentation_sample, self.sigma_data, self.xm_k = num_augmentation_sample, sigma_data, xm_k
        self.diffuser = build_diffuser(diffusion)
        self.diffusion_conditioning = MultiscaleEncoder(**encoder)
        self.dit = MultiscaleDecoder(**decoder)
        self.kernel_backend = backend
        if backend == "triton":
            self.set_attention_backend("triton", "triton")

    @staticmethod
    def adamw_parameter(name: str, p: torch.Tensor) -> bool:
        return name.startswith(PomeloV2.ADAMW_PREFIXES) or name.endswith(PomeloV2.ADAMW_SUFFIXES) or min(p.shape) < 16

    def blocks(self):
        d = self.dit
        return [*d.atom_down.blocks, *d.fragment_down.blocks, *d.conformer_dit.blocks, *d.fragment_up.blocks, *d.atom_up.blocks]

    def set_attention_backend(self, atom: str = "math", token: str = "math") -> None:
        """atom: the backend of the atom attentions; token: of the fragment and conformer attentions"""
        d = self.dit
        for block in [*d.atom_down.blocks, *d.atom_up.blocks]:
            block.attention.backend = atom
        for block in [*d.fragment_down.blocks, *d.conformer_dit.blocks, *d.fragment_up.blocks]:
            block.attention.backend = token

    @torch.no_grad()
    def stream_rms(self, conds) -> torch.Tensor:
        """[3] root mean square of the real entries of the 0e conditions of the atoms, the conformers and the fragments"""
        rms = lambda x, m: ((x.float() ** 2 * m[:, None]).sum() / (m.sum() * x.shape[-1])).sqrt()
        return torch.stack([rms(conds["a"]["0e"], conds["atom_mask"]), rms(conds["s"]["0e"], conds["token_mask"]), rms(conds["f"]["0e"], conds["fragment_mask"])])
