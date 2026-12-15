"""Compute cell embeddings with a fused Triton kernel.

The caller imports this module on demand. If the import fails and the
kernel is optional, the caller uses the PyTorch implementation.
"""

from __future__ import annotations

import inspect
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

__all__ = ["Prepared", "TileArguments", "launch", "prepare", "supports", "tile_arguments"]

#: Padded dot-product width for values, missing flags and a constant one for the bias.
_MISC = 16


def _pow2_at_least(n: int, floor: int = 16) -> int:
    p = floor
    while p < n:
        p *= 2
    return p


def supports(P: int, F: int, E: int) -> bool:
    """Check whether the fused kernel supports the given dimensions."""
    return 1 <= P and 2 * P + 1 <= _MISC and _pow2_at_least(E) <= 512 and F >= 1


class Prepared(NamedTuple):
    weights: torch.Tensor  # (4*FP + RK + 16, EP), fp16 or fp32
    phi: torch.Tensor  # (2, P, FP) float32: numerical bank, categorical bank
    labels: torch.Tensor  # float32 class table or two rows for scalar weight and bias
    E: int
    EP: int
    P: int
    FP: int
    RK: int
    regression: bool


def prepare(params: Any, mixed: bool) -> Prepared:
    E, P = params.value_weight.shape
    F = params.numeric_frequencies.shape[1]
    EP = _pow2_at_least(E)
    FP = _pow2_at_least(F)
    RK = _pow2_at_least(8 * P)
    device = params.value_weight.device
    rows = 4 * FP + RK + _MISC
    packed = torch.zeros((rows, EP), dtype=torch.float32, device=device)
    U_num = params.numeric_weight
    U_cat = params.categorical_weight
    packed[0:F, :E] = U_num[:, :F].t()
    packed[FP : FP + F, :E] = U_num[:, F:].t()
    packed[2 * FP : 2 * FP + F, :E] = U_cat[:, :F].t()
    packed[3 * FP : 3 * FP + F, :E] = U_cat[:, F:].t()
    base = 4 * FP
    packed[base : base + 8 * P, :E] = params.rank_weight.t()
    base += RK
    packed[base : base + P, :E] = params.value_weight.t()
    packed[base + P : base + 2 * P, :E] = params.missing_weight.t()
    packed[base + 2 * P, :E] = params.value_bias
    weights = packed.to(torch.float16) if mixed else packed
    phi = torch.zeros((2, P, FP), dtype=torch.float32, device=device)
    phi[0, :, :F] = params.numeric_frequencies
    phi[1, :, :F] = params.categorical_frequencies
    H = params.label_weight.shape[1]
    regression = H == 1
    if regression:
        labels = torch.zeros((2, EP), dtype=torch.float32, device=device)
        labels[0, :E] = params.label_weight[:, 0]
        labels[1, :E] = params.label_bias
    else:
        labels = torch.zeros((H, EP), dtype=torch.float32, device=device)
        torch.add(params.label_weight.t(), params.label_bias.unsqueeze(0), out=labels[:, :E])
    return Prepared(weights, phi, labels, int(E), EP, int(P), FP, RK, regression)


class TileArguments(NamedTuple):
    zone: torch.Tensor  # Z[:, Nc:, Nr+g0:, :]
    columns: torch.Tensor  # int32 column table from row g0
    flags: torch.Tensor  # uint8 (B, f)
    means: torch.Tensor  # (B, w, P)
    knots: torch.Tensor  # (B, w, P, K) knot values
    plane: int  # element distance knot value -> lower count -> upper count
    y: torch.Tensor | None
    w: int


def tile_arguments(
    *,
    Z: torch.Tensor,
    Nc: int,
    Nr: int,
    g0: int,
    w: int,
    column_table: torch.Tensor,
    flags: torch.Tensor,
    stats: Any,
    y: torch.Tensor | None,
) -> TileArguments:
    knots, lower, upper = stats.knots, stats.lower, stats.upper
    plane = lower.data_ptr() - knots.data_ptr()
    if (
        upper.data_ptr() - lower.data_ptr() != plane
        or lower.stride() != knots.stride()
        or upper.stride() != knots.stride()
        or plane % knots.element_size() != 0
    ):
        # Stack the planes so the kernel can use a single stride between them.
        stacked = torch.stack([knots, lower, upper])
        knots = stacked[0]
        plane = stacked.stride(0) * stacked.element_size()
    return TileArguments(
        zone=Z[:, Nc:, Nr + g0 :, :],
        columns=column_table[g0:],
        flags=flags,
        means=stats.means,
        knots=knots,
        plane=plane // knots.element_size(),
        y=y,
        w=w,
    )


@triton.jit
def _project(a, b, acc, HP: tl.constexpr):
    if HP:
        acc = tl.dot(a, b, acc, input_precision="ieee")
    else:
        acc = tl.dot(a.to(tl.float16), b, acc)
    return acc


# Keep unit-stride and pointer specialization. Older Triton releases lack
# the separate alignment switch and should still run the fused kernel.
_STRIDE_OPTIONS = (
    {"do_not_specialize_on_alignment": ["sxb", "sxr", "sfb", "smb", "skb", "skg", "skp", "skl"]}
    if "do_not_specialize_on_alignment" in inspect.signature(triton.jit).parameters
    else {}
)


@triton.jit(
    do_not_specialize=["w", "r0", "t", "K", "steps", "top", "labelled", "S_f"],
    **_STRIDE_OPTIONS,
)
def _cell_kernel(
    x_ptr, sxb, sxr, sxc,
    z_ptr, szb, szr, szg,
    col_ptr,
    flag_ptr, sfb, sfc,
    mean_ptr, smb, smg, smp,
    knot_ptr, skb, skg, skp, skk, skl,
    y_ptr, syb, syr,
    lab_ptr,
    w_ptr,
    phi_ptr,
    w, r0, t, K, steps, top, labelled, S_f,
    E: tl.constexpr, EP: tl.constexpr, P: tl.constexpr, FP: tl.constexpr,
    RK: tl.constexpr, MISC: tl.constexpr, BLOCK_M: tl.constexpr, HP: tl.constexpr,
    REGRESSION: tl.constexpr,
):
    pid = tl.program_id(0)
    pm = tl.program_id(1)
    b = pid // w
    gq = pid - b * w
    b64 = b.to(tl.int64)
    g64 = gq.to(tl.int64)

    offs = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    live = offs < t
    rows = (r0 + offs).to(tl.int64)

    fidx = tl.arange(0, FP)
    jr = tl.arange(0, RK)
    jm = tl.arange(0, MISC)
    eidx = tl.arange(0, EP)

    num_sin = tl.zeros((BLOCK_M, FP), tl.float32)
    num_cos = tl.zeros((BLOCK_M, FP), tl.float32)
    cat_sin = tl.zeros((BLOCK_M, FP), tl.float32)
    cat_cos = tl.zeros((BLOCK_M, FP), tl.float32)
    useq = tl.zeros((BLOCK_M, RK), tl.float32)
    misc = tl.zeros((BLOCK_M, MISC), tl.float32)

    for p in tl.static_range(P):
        col = tl.load(col_ptr + gq * P + p).to(tl.int64)
        flag = tl.load(flag_ptr + b64 * sfb + col * sfc).to(tl.int32)
        mean = tl.load(mean_ptr + b64 * smb + g64 * smg + p * smp)
        x = tl.load(x_ptr + b64 * sxb + rows * sxr + col * sxc, mask=live, other=0.0)
        is_nan = x != x
        finite = tl.abs(x) < float("inf")
        v = tl.where(finite, x, mean)

        kb = knot_ptr + b64 * skb + g64 * skg + p * skp
        a = tl.zeros((BLOCK_M,), tl.int32)
        for i in range(steps):
            step = top >> i
            idx = a + step
            ok = idx <= K
            e = tl.load(kb + (idx - 1).to(tl.int64) * skk, mask=ok & live, other=float("inf"))
            a = tl.where(ok & (e < v), idx, a)
        cur = tl.minimum(a, K - 1).to(tl.int64) * skk
        prev = tl.maximum(a - 1, 0).to(tl.int64) * skk
        e_cur = tl.load(kb + cur, mask=live, other=0.0)
        lo_cur = tl.load(kb + skl + cur, mask=live, other=0.0)
        hi_cur = tl.load(kb + 2 * skl + cur, mask=live, other=0.0)
        e_prev = tl.load(kb + prev, mask=live, other=0.0)
        hi_prev = tl.load(kb + 2 * skl + prev, mask=live, other=0.0)
        between = hi_prev + (v - e_prev) / (e_cur - e_prev) * (lo_cur - hi_prev)
        n = tl.where(a == 0, 0.0, tl.where(a == K, S_f, between))
        n = tl.where((a < K) & (e_cur == v), (lo_cur + hi_cur) * 0.5, n)
        u = n / S_f

        phi = tl.load(phi_ptr + flag * (P * FP) + p * FP + fidx)
        arg = v[:, None] * phi[None, :]
        sn = libdevice.sin(arg)
        cs = libdevice.cos(arg)
        bank = (tl.zeros((1, FP), tl.int32) + flag) != 0
        num_sin += tl.where(bank, 0.0, sn)
        num_cos += tl.where(bank, 0.0, cs)
        cat_sin += tl.where(bank, sn, 0.0)
        cat_cos += tl.where(bank, cs, 0.0)

        useq = tl.where((jr // 8 == p)[None, :], u[:, None], useq)
        misc = tl.where((jm == p)[None, :], v[:, None], misc)
        misc = tl.where((jm == P + p)[None, :], is_nan.to(tl.float32)[:, None], misc)

    misc = tl.where((jm == 2 * P)[None, :], 1.0, misc)

    kk = jr % 8
    harmonic = (kk % 4 + 1).to(tl.float32)
    rarg = useq * harmonic[None, :]
    rank_feat = tl.where((kk >= 4)[None, :], libdevice.cospi(rarg), libdevice.sinpi(rarg))

    wrow = w_ptr + eidx[None, :]
    acc = tl.zeros((BLOCK_M, EP), tl.float32)
    acc = _project(num_sin, tl.load(wrow + (fidx[:, None]) * EP), acc, HP)
    acc = _project(num_cos, tl.load(wrow + (FP + fidx[:, None]) * EP), acc, HP)
    acc = _project(cat_sin, tl.load(wrow + (2 * FP + fidx[:, None]) * EP), acc, HP)
    acc = _project(cat_cos, tl.load(wrow + (3 * FP + fidx[:, None]) * EP), acc, HP)
    acc = _project(rank_feat, tl.load(wrow + (4 * FP + jr[:, None]) * EP), acc, HP)
    acc = _project(misc, tl.load(wrow + (4 * FP + RK + jm[:, None]) * EP), acc, HP)

    with_label = live & (rows < labelled)
    yv = tl.load(y_ptr + b64 * syb + rows * syr, mask=with_label, other=0)
    if REGRESSION:
        label_weight = tl.load(lab_ptr + eidx)
        label_bias = tl.load(lab_ptr + EP + eidx)
        lab = yv[:, None].to(tl.float32) * label_weight[None, :] + label_bias[None, :]
        lab = tl.where(with_label[:, None], lab, 0.0)
    else:
        classes = yv.to(tl.int64)
        lab = tl.load(lab_ptr + classes[:, None] * EP + eidx[None, :], mask=with_label[:, None], other=0.0)
    acc += lab

    zp = z_ptr + b64 * szb + rows[:, None] * szr + g64 * szg + eidx[None, :]
    tl.store(zp, acc, mask=live[:, None] & (eidx < E)[None, :])


def _block_rows(EP: int) -> tuple[int, int]:
    if EP <= 128:
        return 64, 4
    if EP <= 256:
        return 64, 8
    return 32, 8


def launch(
    prepared: Prepared,
    args: TileArguments,
    *,
    X: torch.Tensor,
    B: int,
    r0: int,
    t: int,
    S: int,
    K: int,
    labelled: int,
    mixed: bool,
) -> None:
    w = args.w
    block_m, warps = _block_rows(prepared.EP)
    steps = K.bit_length()
    top = 1 << (steps - 1)
    knots = args.knots
    means = args.means
    zone = args.zone
    y = args.y
    if y is None:
        y = prepared.labels  # The kernel skips this pointer when labelled is zero.
        y_strides = (0, 0)
        labelled = 0
    else:
        y_strides = (y.stride(0), y.stride(1))
    grid = (B * w, triton.cdiv(t, block_m))
    _cell_kernel[grid](
        X, X.stride(0), X.stride(1), X.stride(2),
        zone, zone.stride(0), zone.stride(1), zone.stride(2),
        args.columns,
        args.flags, args.flags.stride(0), args.flags.stride(1),
        means, means.stride(0), means.stride(1), means.stride(2),
        knots, knots.stride(0), knots.stride(1), knots.stride(2), knots.stride(3), args.plane,
        y, y_strides[0], y_strides[1],
        prepared.labels,
        prepared.weights,
        prepared.phi,
        w, r0, t, K, steps, top, labelled, float(S),
        E=prepared.E, EP=prepared.EP, P=prepared.P, FP=prepared.FP,
        RK=prepared.RK, MISC=_MISC, BLOCK_M=block_m, HP=not mixed, REGRESSION=prepared.regression,
        num_warps=warps,
        enable_fp_fusion=False,
    )
