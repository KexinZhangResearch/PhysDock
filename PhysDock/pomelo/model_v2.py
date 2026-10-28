"""Pomelo v2: a looped encoder before the default (plain) decoder. The decoder is PhysDock.pomelo.decoders.AllAtomDecoder as in r6121_plain (smaller); what is new is
the encoder: after the per-atom / per-token embedding of ConditionEncoder, a loop transformer over the atom and the token streams refines the conditions, once per
structure (shared by all noisy samples, so its depth costs one structure, not num_augmentation_sample of them).

  LoopEncoder     a true loop: the same step (weights shared) applied `loops` times to the state (a, s), the embedding (a0, s0) injected again in every step;
                  the gradient through every step (no recycling, no stop-gradient; grad_loops: optionally only the last ones). No step index anywhere: the
                  update rule is the same at every step (time-homogeneous), so it can be iterated further than in training. loops_train [lo, hi]: the number
                  of steps of a training forward drawn uniformly from lo .. hi (a rule that has to work after any number of steps, not a fixed-depth net)
  one step        a += inject(a, a0); atom blocks; s += pool(a); s += inject(s, s0); token blocks; a += unpool(s)   (the atom / token layout of the decoder)
  the blocks      attention + SwiGLU transition, Peri-LN with zero-initialised gates (as the plain DiT blocks: every block starts as the identity)
  the attention   semi-local (SemiLocalAttention): a token sees the tokens of its own chain within `window` residues of it, and every token of the other chains
                  (a ligand, a chain of its own, sees every residue; every residue sees the ligands); an atom sees the atoms of those tokens. A dynamic sparse
                  mask: built per structure from the chain and residue ids, the tiles without a visible pair skipped (FlexAttention block mask)

The encoder has no coordinates (no noisy sample: the reference conformers and the template are in frames of their own), so its streams are the invariants of the
decoder's conditions: 0e scalars and 0o pseudoscalars (the hand of the reference conformers, v_ref). q . k over 0e and 0o (even), RoPE (residue index, chain) on the 0e
channels, the chain / entity codes in the logits, as the decoder's attention without the distance term and the vector kinds.

  python scripts/train/train.py --config-name train_pomelo model=v2
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from PhysDock.pomelo.model import Pomelo
from PhysDock.pomelo.primitives import geometry as G
from PhysDock.pomelo.primitives.attentions import apply_rope, head_norm, merge_heads, split_heads
from PhysDock.pomelo.primitives.irreps import Feats, Mult, TypedLinear, TypedNorm, add, linear_many
from PhysDock.pomelo.primitives.relations import code_columns
from PhysDock.pomelo.primitives.transformers import TypedTransition

SCALARS = G.SCALAR_KINDS
FLEX_BLOCK = 128                # FlexAttention: the tile of the block mask; the rows padded to a multiple of it
FLEX_OPTIONS = {"FLOAT32_PRECISION": "'ieee'"}               # the float32 products of the kernel in full float32: under TF32 its default ('tf32', both products)
                                                             # measured 1.5e-3 from float64 against 6e-4 of SDPA; 'ieee' 4.4e-4 (the rest: the TF32 projections), the same speed
_flex = torch.compile(flex_attention, dynamic=False)          # (FlexAttention is fused only compiled; eager it materialises the scores)


def semi_local_mask(chain: torch.Tensor, res: torch.Tensor, valid: torch.Tensor, window: int) -> torch.Tensor:
    """[N, N] bool, row i sees column j: j real, and j on another chain or within `window` residues of i on the same chain; every row sees itself (the padding
    rows too: no empty softmax)"""
    eye = torch.eye(chain.shape[0], dtype=torch.bool, device=chain.device)
    return valid[None] & ((chain[:, None] != chain[None]) | ((res[:, None] - res[None]).abs() <= window)) | eye


def semi_local_geo(chain: torch.Tensor, res: torch.Tensor, valid: torch.Tensor, window: int, angles: torch.Tensor, codes: torch.Tensor, backend: str):
    """the static geometry of a semi-local attention over N rows (atoms or tokens): the RoPE angles, the chain / entity codes, and the mask: dense [N, N] (torch)
    or a FlexAttention block mask over the rows padded to a multiple of FLEX_BLOCK (flex; the tiles without a visible pair are skipped)"""
    geo = {"angles": angles, "codes": codes}
    if backend == "torch":
        geo["mask"] = semi_local_mask(chain, res, valid, window)
        return geo
    n = chain.shape[0]
    npad = -(-n // FLEX_BLOCK) * FLEX_BLOCK
    pad = lambda x, v: torch.cat([x, x.new_full((npad - n,), v)]) if npad > n else x
    ch, rs, va = pad(chain.to(torch.int32), -1), pad(res.to(torch.int32), 0), pad(valid, False)

    def visible(b, h, q, kv):
        return (va[kv] & ((ch[q] != ch[kv]) | ((rs[q] - rs[kv]).abs() <= window))) | (q == kv)
    geo["block_mask"] = create_block_mask(visible, None, None, npad, npad, device=chain.device, BLOCK_SIZE=FLEX_BLOCK)
    geo["npad"] = npad
    return geo


class SemiLocalAttention(nn.Module):
    """attention of a stream of scalars (0e, 0o) under a semi-local mask (semi_local_geo): typed q, k, v (one matrix product per kind), the q / k norms of
    the decoder's attention (head_norm), RoPE on the 0e channels, the chain / entity codes in the logits, the output gated per channel by a sigmoid of the 0e
    channels. Every logit term is even (0e . 0e, 0o . 0o), so the weights are even and the values keep their kinds.

    Args:
        mult: channels of the stream (its scalar kinds are used)
        no_heads: heads
        c_head: {0e, 0o} channels of every kind in one head of q, k and v
        rope_res, rope_chain: RoPE frequencies of the residue index / of the chain index (2 (rope_res + rope_chain) <= c_head 0e)
        chain_codes: the size of the chain / entity codes (0: no code term)
    """

    def __init__(self, mult: Mult, no_heads: int, c_head: Mult, rope_res: int, rope_chain: int, chain_codes: int = 0) -> None:
        super().__init__()
        self.mult = {k: mult[k] for k in SCALARS}
        self.heads, self.hmult = no_heads, {k: c_head[k] for k in SCALARS}
        if 2 * (rope_res + rope_chain) > self.hmult["0e"]:
            raise ValueError("RoPE needs 2 * (rope_res + rope_chain) <= the 0e channels of a head")
        self.width = {k: c * no_heads for k, c in self.hmult.items()}                             # of q, k, v
        self.qkv = TypedLinear(self.mult, {k: 3 * c for k, c in self.width.items()})
        self.q_norm = nn.ParameterDict({k: nn.Parameter(torch.ones(c)) for k, c in self.hmult.items()})
        self.k_norm = nn.ParameterDict({k: nn.Parameter(torch.ones(c)) for k, c in self.hmult.items()})
        self.gate = nn.Linear(self.mult["0e"], sum(self.width.values()))
        self.out = TypedLinear(self.width, self.mult)
        self.scale = sum(self.hmult.values()) ** -0.5
        self.code_weight = nn.Parameter(torch.zeros(no_heads, 2)) if chain_codes else None        # w_h [same chain], w'_h [same entity]; 0 at the start
        self.backend = "flex"                         # "flex": FlexAttention with the block mask; "torch": SDPA (math) with the dense mask (the reference)

    def forward(self, x: Feats, geo: Dict[str, torch.Tensor]) -> Feats:
        """x {0e, 0o: [B, N, C]} (normalised), geo: semi_local_geo -> the update"""
        H = self.heads
        qkv, g = linear_many({k: x[k] for k in SCALARS}, [self.qkv, self.gate])
        parts = {k: t.split([self.width[k]] * 3, -1) for k, t in qkv.items()}
        part = lambda i: {k: split_heads(t[i], k, H) for k, t in parts.items()}                    # [B, N, H, d]
        q, k, v = head_norm(part(0), self.q_norm), head_norm(part(1), self.k_norm), part(2)
        q["0e"], k["0e"] = apply_rope(q["0e"], geo["angles"]), apply_rope(k["0e"], geo["angles"])
        flat = lambda h: torch.cat([h[kd] for kd in SCALARS], -1).transpose(1, 2)                  # [B, H, N, D], 0e first
        q, k, v = flat(q), flat(k), flat(v)
        if self.code_weight is not None:
            qc, kc = code_columns(geo["codes"], self.code_weight, self.scale, q.shape[0], q.dtype)
            q, k = torch.cat([q, qc], -1), torch.cat([k, kc], -1)
        o = self.attend(q, k, v, geo).transpose(1, 2)                                              # [B, N, H, D]
        heads, i = {}, 0
        for kd in SCALARS:
            heads[kd] = merge_heads(o[..., i:i + self.hmult[kd]], kd)
            i += self.hmult[kd]
        gates = torch.sigmoid(g["0e"]).split(list(self.width.values()), -1)
        return self.out({kd: heads[kd] * gt for kd, gt in zip(SCALARS, gates)})

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, geo) -> torch.Tensor:
        if self.backend == "torch":
            with sdpa_kernel([SDPBackend.MATH]):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=geo["mask"], scale=self.scale)
        n, dv, npad = q.shape[2], v.shape[-1], geo["npad"]
        pad = lambda x, d: F.pad(x, (0, d - x.shape[-1], 0, npad - n))                            # the rows to npad, v to the width of q (one head width)
        o = _flex(pad(q, q.shape[-1]), pad(k, k.shape[-1]), pad(v, q.shape[-1]), block_mask=geo["block_mask"], scale=self.scale,
                  kernel_options=FLEX_OPTIONS)
        return o[:, :, :n, :dv]


class Gated(nn.Module):
    """the residual update of the Peri-LN blocks: s += gamma * TypedNorm(u) (an RMS norm of every kind with a gain, gamma per channel, 0 at the start)"""

    def __init__(self, mult: Mult) -> None:
        super().__init__()
        self.norm = TypedNorm(mult, center_0e=False)
        self.gamma = nn.ParameterDict({k: nn.Parameter(torch.zeros(c)) for k, c in mult.items()})

    def forward(self, s: Feats, u: Feats) -> Feats:
        return add(s, {k: v * self.gamma[k] for k, v in self.norm(u).items()})


class LoopBlock(nn.Module):
    """s += gated(attention(norm(s))), s += gated(transition(norm(s))): the plain Peri-LN block of the decoder without the vector kinds, the products and the distance"""

    def __init__(self, mult: Mult, no_heads: int, c_head: Mult, rope_res: int, rope_chain: int, chain_codes: int = 0, hidden_align: Mult = None) -> None:
        super().__init__()
        self.mult = {k: mult[k] for k in SCALARS}
        self.attention = SemiLocalAttention(self.mult, no_heads, c_head, rope_res, rope_chain, chain_codes)
        self.transition = TypedTransition(self.mult, align=hidden_align)
        self.transition.norm = None
        self.norm_in = nn.ModuleList([TypedNorm(self.mult) for _ in range(2)])
        self.update = nn.ModuleList([Gated(self.mult) for _ in range(2)])

    def forward(self, s: Feats, geo) -> Feats:
        s = self.update[0](s, self.attention(self.norm_in[0](s), geo))
        return self.update[1](s, self.transition(self.norm_in[1](s), normed=True))


class Inject(nn.Module):
    """s += gated(W [norm(s), norm(e)]): the embedding e read again in every step of the loop (the state alone would forget the input)"""

    def __init__(self, mult: Mult) -> None:
        super().__init__()
        self.norm_s, self.norm_e = TypedNorm(mult), TypedNorm(mult)
        self.linear = TypedLinear({k: 2 * c for k, c in mult.items()}, mult)
        self.update = Gated(mult)

    def forward(self, s: Feats, e: Feats) -> Feats:
        ns, ne = self.norm_s(s), self.norm_e(e)
        return self.update(s, self.linear({k: torch.cat([ns[k], ne[k]], -1) for k in ns}))


class LoopEncoder(nn.Module):
    """the loop transformer over the atom and the token conditions (see the module docstring).

    Args:
        c_a, c_s: channels of the atom / token stream (the scalar kinds: the conditions of ConditionEncoder)
        loops: steps of the loop (the same weights in every step) outside training (validation, sampling; overridable at test time)
        loops_train: None: `loops` in training too; [lo, hi]: the steps of every training forward drawn uniformly from lo .. hi
        grad_loops: None: the gradient through every step; n: only through the last n (the first ones without a graph)
        no_blocks_atom, no_blocks_token: LoopBlocks of the atoms / of the tokens in one step
        no_heads_atom, no_heads_token, c_head: the attention heads, the {0e, 0o} channels of one head
        window: a row sees its own chain within this many residues (|residue index difference| <= window), and every other chain
        rope_res, rope_chain, chain_codes: as the decoder's attention
        hidden_align: TypedTransition align
        backend: "flex" (FlexAttention, the block-sparse mask) or "torch" (SDPA with the dense mask)
    """

    def __init__(self, c_a: Mult, c_s: Mult, loops: int = 4, loops_train=None, grad_loops: int = None, no_blocks_atom: int = 1, no_blocks_token: int = 2, no_heads_atom: int = 4,
                 no_heads_token: int = 16, c_head: Mult = None, window: int = 4, rope_res: int = 9, rope_chain: int = 3, chain_codes: int = 16,
                 hidden_align: Mult = None, backend: str = "flex") -> None:
        super().__init__()
        if backend not in ("flex", "torch"):
            raise ValueError(f"backend must be flex or torch, got {backend!r}")
        sa, ss = {k: c_a[k] for k in SCALARS}, {k: c_s[k] for k in SCALARS}
        c_head = dict(c_head or {"0e": 24, "0o": 8})
        self.loops, self.grad_loops, self.window, self.backend = loops, grad_loops, window, backend
        self.loops_train = tuple(loops_train) if loops_train is not None else None
        self.last_delta = None                  # the relative change of the token state in every step of the last forward (a diagnostic: does the loop settle?)
        block = dict(c_head=c_head, rope_res=rope_res, rope_chain=rope_chain, chain_codes=chain_codes, hidden_align=hidden_align)
        self.inject_a, self.inject_s = Inject(sa), Inject(ss)
        self.atom_blocks = nn.ModuleList([LoopBlock(sa, no_heads_atom, **block) for _ in range(no_blocks_atom)])
        self.token_blocks = nn.ModuleList([LoopBlock(ss, no_heads_token, **block) for _ in range(no_blocks_token)])
        self.norm_down, self.linear_down, self.update_down = TypedNorm(sa), TypedLinear(sa, ss), Gated(ss)        # atoms -> tokens: the mean over the token
        self.norm_up, self.linear_up, self.update_up = TypedNorm(ss), TypedLinear(ss, sa), Gated(sa)              # tokens -> atoms
        self.set_backend(backend)

    def set_backend(self, backend: str) -> None:
        self.backend = backend
        for block in [*self.atom_blocks, *self.token_blocks]:
            block.attention.backend = backend

    def geometry(self, b, c):
        """the semi-local masks of the atoms and of the tokens (the ids of every atom: those of its token)"""
        chain, res, tm, a2t = b["asym_id"], b["residue_index"], c["token_mask"] > 0, c["atom_to_token"]
        ga, gt = c["atom_geo"], c["token_geo"]
        return (semi_local_geo(chain[a2t], res[a2t], c["atom_mask"] > 0, self.window, ga["angles"], ga.get("codes"), self.backend),
                semi_local_geo(chain, res, tm, self.window, gt["angles"], gt.get("codes"), self.backend))

    def step(self, a: Feats, s: Feats, a0: Feats, s0: Feats, pool: torch.Tensor, a2t: torch.Tensor, geo_a, geo_t):
        """one step of the loop: the same weights every time"""
        a = self.inject_a(a, a0)
        for block in self.atom_blocks:
            a = block(a, geo_a)
        h = self.linear_down(self.norm_down(a))
        s = self.update_down(s, {k: torch.einsum("ta,ba...->bt...", pool, F.silu(v) if k == "0e" else v) for k, v in h.items()})
        s = self.inject_s(s, s0)
        for block in self.token_blocks:
            s = block(s, geo_t)
        a = self.update_up(a, {k: v[:, a2t] for k, v in self.linear_up(self.norm_up(s)).items()})
        return a, s

    def forward(self, b, c: Dict[str, object]) -> Dict[str, object]:
        """b: the features of the structure, c: the conditions of ConditionEncoder -> c with the atom / token conditions a, s refined by the loop"""
        geo_a, geo_t = self.geometry(b, c)
        a0, s0 = {k: c["a"][k][None] for k in SCALARS}, {k: c["s"][k][None] for k in SCALARS}
        a, s = a0, s0
        grad = torch.is_grad_enabled()
        n = self.loops
        if self.training and grad and self.loops_train is not None:
            n = int(torch.randint(self.loops_train[0], self.loops_train[1] + 1, ()))
        free = max(0, n - self.grad_loops) if self.grad_loops is not None else 0
        tm = c["token_mask"][None, :, None]
        delta = []
        for i in range(n):
            with torch.set_grad_enabled(grad and i >= free):
                s_prev = s["0e"]
                a, s = self.step(a, s, a0, s0, c["pool"], c["atom_to_token"], geo_a, geo_t)
            with torch.no_grad():
                delta.append(((s["0e"] - s_prev) * tm).norm() / (s["0e"] * tm).norm().clamp(min=1e-12))
        self.last_delta = torch.stack(delta) if delta else None
        am, tm = c["atom_mask"][:, None], c["token_mask"][:, None]
        return {**c, "a": {k: v[0] * am for k, v in a.items()}, "s": {k: v[0] * tm for k, v in s.items()}}


class PomeloV2(Pomelo):
    """Pomelo with the LoopEncoder after ConditionEncoder (configs/pomelo/model/v2.yaml: arch v2). The arguments of Pomelo, and loop_encoder: the arguments of
    LoopEncoder (its channels, RoPE and codes are the encoder's)"""

    def __init__(self, num_augmentation_sample: int, encoder, decoder, diffusion, sigma_data: float, loop_encoder=None, backend: str = "torch",
                 xm_k: int = 1) -> None:
        super().__init__(num_augmentation_sample, encoder, decoder, diffusion, sigma_data, backend=backend, xm_k=xm_k)
        shared = {k: encoder[k] for k in ("rope_res", "rope_chain", "chain_codes") if k in encoder}
        self.loop_encoder = LoopEncoder(c_a=encoder["c_a"], c_s=encoder["c_s"], **shared, **(loop_encoder or {}))

    def encode(self, batch):
        """ConditionEncoder, then the loop, in float32 (as Pomelo.encode: once per structure, its gradients the sums over the samples)"""
        with torch.autocast(batch["x_gt"].device.type, enabled=False):
            b = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() and v.dtype != torch.float64 else v for k, v in batch.items()}
            return self.loop_encoder(b, self.diffusion_conditioning(b))

    def diagnostics(self):
        """the loop of the last forward: its steps, the relative change of the token state in the first and in the last step (a loop that settles: the last
        change small)"""
        d = self.loop_encoder.last_delta
        return {} if d is None else {"loop_n": float(d.numel()), "loop_delta_first": d[0], "loop_delta_last": d[-1]}

    def prepare_training(self, compile: bool = True, checkpoint_blocks: bool = False, cuda_graphs: bool = False) -> None:
        """Pomelo's (the decoder's blocks and regions, ConditionEncoder), and the step of the loop compiled (one graph for every step; without CUDA graphs: the
        encoder runs in float32 with the block masks of the structure)"""
        super().prepare_training(compile=compile, checkpoint_blocks=checkpoint_blocks, cuda_graphs=cuda_graphs)
        if compile:
            eager, compiled = self.loop_encoder.step, torch.compile(self.loop_encoder.step, dynamic=False)
            self.loop_encoder.step = lambda *args: compiled(*args) if torch.is_grad_enabled() else eager(*args)


def build_pomelo(**model) -> Pomelo:
    """Pomelo (arch v1, the default) or PomeloV2 (arch v2) from the arguments of a model config"""
    arch = model.pop("arch", "v1")
    if arch == "v1":
        return Pomelo(**model)
    if arch == "v2":
        return PomeloV2(**model)
    raise ValueError(f"arch must be v1 or v2, got {arch!r}")
