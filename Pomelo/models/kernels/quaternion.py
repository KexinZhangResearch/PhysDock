"""The proper rotation of a Kabsch fit (Pomelo.models.primitives.geometry._quaternion_rotation) as one Triton kernel: one program per block of matrices, the 4 x 4
matrix of Horn's quaternion squared SQUARINGS times in registers (torch: 2 small batched matrix products and a normalisation per squaring, ~120 launches for
the fragments of a batch of noisy samples). Float32, no gradient (the rotations of the noisy features are functions of the inputs)."""
import torch
import triton
import triton.language as tl

from Pomelo.models.primitives.geometry import SQUARINGS

BLOCK = 128


@triton.jit
def _sq(a00, a01, a02, a03, a11, a12, a13, a22, a23, a33):
    """the square of a symmetric 4 x 4 matrix (its upper triangle), divided by its largest entry"""
    b00 = a00 * a00 + a01 * a01 + a02 * a02 + a03 * a03
    b01 = a00 * a01 + a01 * a11 + a02 * a12 + a03 * a13
    b02 = a00 * a02 + a01 * a12 + a02 * a22 + a03 * a23
    b03 = a00 * a03 + a01 * a13 + a02 * a23 + a03 * a33
    b11 = a01 * a01 + a11 * a11 + a12 * a12 + a13 * a13
    b12 = a01 * a02 + a11 * a12 + a12 * a22 + a13 * a23
    b13 = a01 * a03 + a11 * a13 + a12 * a23 + a13 * a33
    b22 = a02 * a02 + a12 * a12 + a22 * a22 + a23 * a23
    b23 = a02 * a03 + a12 * a13 + a22 * a23 + a23 * a33
    b33 = a03 * a03 + a13 * a13 + a23 * a23 + a33 * a33
    m = tl.maximum(tl.maximum(tl.maximum(tl.abs(b00), tl.abs(b01)), tl.maximum(tl.abs(b02), tl.abs(b03))),
                   tl.maximum(tl.maximum(tl.abs(b11), tl.abs(b12)), tl.maximum(tl.abs(b13), tl.abs(b22))))
    m = tl.maximum(m, tl.maximum(tl.abs(b23), tl.abs(b33)))
    r = 1.0 / tl.maximum(m, 1.1754943508222875e-38)
    return b00 * r, b01 * r, b02 * r, b03 * r, b11 * r, b12 * r, b13 * r, b22 * r, b23 * r, b33 * r


@triton.jit
def _rotation(H, R, M, SQUARINGS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    msk = i < M
    h = H + i.to(tl.int64) * 9
    sxx = tl.load(h + 0, mask=msk, other=0.0)
    sxy = tl.load(h + 1, mask=msk, other=0.0)
    sxz = tl.load(h + 2, mask=msk, other=0.0)
    syx = tl.load(h + 3, mask=msk, other=0.0)
    syy = tl.load(h + 4, mask=msk, other=0.0)
    syz = tl.load(h + 5, mask=msk, other=0.0)
    szx = tl.load(h + 6, mask=msk, other=0.0)
    szy = tl.load(h + 7, mask=msk, other=0.0)
    szz = tl.load(h + 8, mask=msk, other=0.0)
    n00 = sxx + syy + szz
    n01 = syz - szy
    n02 = szx - sxz
    n03 = sxy - syx
    n11 = sxx - syy - szz
    n12 = sxy + syx
    n13 = szx + sxz
    n22 = -sxx + syy - szz
    n23 = syz + szy
    n33 = -sxx - syy + szz
    fro = tl.sqrt(n00 * n00 + n11 * n11 + n22 * n22 + n33 * n33 + 2 * (n01 * n01 + n02 * n02 + n03 * n03 + n12 * n12 + n13 * n13 + n23 * n23))
    s = 1.0 / tl.maximum(fro, 1.1754943508222875e-38)
    a00 = n00 * s + 1.0
    a01 = n01 * s
    a02 = n02 * s
    a03 = n03 * s
    a11 = n11 * s + 1.0
    a12 = n12 * s
    a13 = n13 * s
    a22 = n22 * s + 1.0
    a23 = n23 * s
    a33 = n33 * s + 1.0
    for _ in tl.static_range(SQUARINGS):
        a00, a01, a02, a03, a11, a12, a13, a22, a23, a33 = _sq(a00, a01, a02, a03, a11, a12, a13, a22, a23, a33)
    # the column of the largest norm (the first of the largest, as torch's argmax)
    c0 = a00 * a00 + a01 * a01 + a02 * a02 + a03 * a03
    c1 = a01 * a01 + a11 * a11 + a12 * a12 + a13 * a13
    c2 = a02 * a02 + a12 * a12 + a22 * a22 + a23 * a23
    c3 = a03 * a03 + a13 * a13 + a23 * a23 + a33 * a33
    w = a00
    x = a01
    y = a02
    z = a03
    best = c0
    take = c1 > best
    w = tl.where(take, a01, w)
    x = tl.where(take, a11, x)
    y = tl.where(take, a12, y)
    z = tl.where(take, a13, z)
    best = tl.where(take, c1, best)
    take = c2 > best
    w = tl.where(take, a02, w)
    x = tl.where(take, a12, x)
    y = tl.where(take, a22, y)
    z = tl.where(take, a23, z)
    best = tl.where(take, c2, best)
    take = c3 > best
    w = tl.where(take, a03, w)
    x = tl.where(take, a13, x)
    y = tl.where(take, a23, y)
    z = tl.where(take, a33, z)
    inv = 1.0 / tl.maximum(tl.sqrt(w * w + x * x + y * y + z * z), 1.1754943508222875e-38)
    w = w * inv
    x = x * inv
    y = y * inv
    z = z * inv
    r = R + i.to(tl.int64) * 9
    tl.store(r + 0, w * w + x * x - y * y - z * z, mask=msk)
    tl.store(r + 1, 2 * (x * y - w * z), mask=msk)
    tl.store(r + 2, 2 * (x * z + w * y), mask=msk)
    tl.store(r + 3, 2 * (x * y + w * z), mask=msk)
    tl.store(r + 4, w * w - x * x + y * y - z * z, mask=msk)
    tl.store(r + 5, 2 * (y * z - w * x), mask=msk)
    tl.store(r + 6, 2 * (x * z - w * y), mask=msk)
    tl.store(r + 7, 2 * (y * z + w * x), mask=msk)
    tl.store(r + 8, w * w - x * x - y * y + z * z, mask=msk)


@torch.library.custom_op("pomelo::quaternion_rotation", mutates_args=())
def quaternion_rotation(h: torch.Tensor) -> torch.Tensor:
    """h [..., 3, 3] float32 -> the proper rotations [..., 3, 3] (Pomelo.models.primitives.geometry._quaternion_rotation)"""
    hc = h.contiguous()
    r = torch.empty_like(hc)
    m = hc.numel() // 9
    _rotation[(triton.cdiv(m, BLOCK),)](hc, r, m, SQUARINGS=SQUARINGS, BLOCK=BLOCK, num_warps=4)
    return r


@quaternion_rotation.register_fake
def _(h):
    return torch.empty_like(h)
