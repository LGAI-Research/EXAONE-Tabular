"""Accelerator kernels for attention blocks.

A row descriptor addresses a strided tensor of shape ``batch + [T, K]``.
It combines the batch axes into at most three axes with strides
``(s0, s1, s2)`` and stores the token stride ``sT``. For a run starting at
batch element ``start``, row ``r`` refers to token ``r % T`` of batch element
``start + r // T``.

The kernels take sizes and strides at runtime so they can reuse compiled
code across batch shapes and token counts.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

try:  # pragma: no cover - availability depends on the environment
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

__all__ = [
    "FUSED_WIDTHS",
    "HAVE_TRITON",
    "MAX_ROW",
    "PROJ_ROTARY",
    "RowDesc",
    "fused_ok",
    "heads",
    "log_tokens",
    "post",
    "project",
    "residual_add",
    "residual_norm",
    "row_desc",
    "row_norm",
]

#: largest row length handled by the one-pass row kernels
MAX_ROW = 16384


class RowDesc(NamedTuple):
    """Strides and dimensions for indexing rows of a ``batch + [T, K]`` tensor."""

    tensor: torch.Tensor
    d1: int
    d2: int
    s0: int
    s1: int
    s2: int
    tokens: int
    s_tok: int
    align: int


def row_desc(t: torch.Tensor, nbatch: int) -> RowDesc | None:
    """Build a row descriptor for ``t`` with ``nbatch`` batch axes.

    Return ``None`` if the last axis has multiple elements with a nonunit
    stride or the batch axes cannot be combined into at most three axes.
    """
    if t.stride(-1) != 1 and t.shape[-1] > 1:
        return None
    sizes: list[int] = []
    strides: list[int] = []
    for size, stride in zip(t.shape[:nbatch], t.stride()[:nbatch]):
        if size == 1:
            continue
        if sizes and strides[-1] == stride * size:
            sizes[-1] *= size
            strides[-1] = stride
        else:
            sizes.append(size)
            strides.append(stride)
    if len(sizes) > 3:
        return None
    while len(sizes) < 3:
        sizes.insert(0, 1)
        strides.insert(0, 0)
    s_tok = t.stride(-2)
    align = 16
    for v in (strides[0], strides[1], strides[2], s_tok):
        if v % 16:
            align = 1
            break
    return RowDesc(t, sizes[1], sizes[2], strides[0], strides[1], strides[2], t.shape[-2], s_tok, align)


if HAVE_TRITON:

    @triton.jit
    def _row_offsets(rows, start, d1, d2, n_tok, s0, s1, s2, s_tok, ALIGN: tl.constexpr):
        tok = rows % n_tok
        b = start + rows // n_tok
        i2 = b % d2
        b = b // d2
        i1 = b % d1
        i0 = b // d1
        off = i0 * s0 + i1 * s1 + i2 * s2 + tok * s_tok
        if ALIGN > 1:
            off = tl.multiple_of(off, ALIGN)
        return off

    _ROW_ARGS = ["start", "d1", "d2", "n_tok", "s0", "s1", "s2", "s_tok", "n_rows"]

    @triton.jit(do_not_specialize=_ROW_ARGS)
    def _norm_kernel(
        src, start, d1, d2, n_tok, s0, s1, s2, s_tok,
        dst, gain, n_rows, eps,
        K: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr,
        HAS_GAIN: tl.constexpr, ALIGN: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        rmask = rows < n_rows
        off = _row_offsets(rows, start.to(tl.int64), d1, d2, n_tok, s0.to(tl.int64),
                           s1.to(tl.int64), s2.to(tl.int64), s_tok.to(tl.int64), ALIGN)
        cols = tl.arange(0, BLOCK_K)
        cmask = cols < K
        mask = rmask[:, None] & cmask[None, :]
        x = tl.load(src + off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(x * x, axis=1) / K
        inv = 1.0 / tl.sqrt_rn(ms + eps)
        y = x * inv[:, None]
        if HAS_GAIN:
            g = tl.load(gain + cols, mask=cmask, other=0.0).to(tl.float32)
            y = y * g[None, :]
        tl.store(dst + rows[:, None] * K + cols[None, :], y.to(dst.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=_ROW_ARGS + ["o_start", "o_d1", "o_d2", "o_s0", "o_s1", "o_s2", "o_tok"])
    def _resid_norm_kernel(
        src, start, d1, d2, n_tok, s0, s1, s2, s_tok,
        upd,
        dst, o_start, o_d1, o_d2, o_s0, o_s1, o_s2, o_tok,
        hn, bias, n_rows, eps,
        K: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr,
        WRITE_NORM: tl.constexpr, HAS_BIAS: tl.constexpr, ALIGN: tl.constexpr, O_ALIGN: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        rmask = rows < n_rows
        off = _row_offsets(rows, start.to(tl.int64), d1, d2, n_tok, s0.to(tl.int64),
                           s1.to(tl.int64), s2.to(tl.int64), s_tok.to(tl.int64), ALIGN)
        o_off = _row_offsets(rows, o_start.to(tl.int64), o_d1, o_d2, n_tok, o_s0.to(tl.int64),
                             o_s1.to(tl.int64), o_s2.to(tl.int64), o_tok.to(tl.int64), O_ALIGN)
        cols = tl.arange(0, BLOCK_K)
        cmask = cols < K
        mask = rmask[:, None] & cmask[None, :]
        x = tl.load(src + off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        a = tl.load(upd + rows[:, None] * K + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        h = x + a
        if HAS_BIAS:
            h_out = (h + tl.load(bias + cols, mask=cmask, other=0.0).to(tl.float32)[None, :])
        else:
            h_out = h
        tl.store(dst + o_off[:, None] + cols[None, :], h_out.to(dst.dtype.element_ty), mask=mask)
        if WRITE_NORM:
            ms = tl.sum(h * h, axis=1) / K
            inv = 1.0 / tl.sqrt_rn(ms + eps)
            tl.store(hn + rows[:, None] * K + cols[None, :], (h * inv[:, None]).to(hn.dtype.element_ty),
                     mask=mask)

    @triton.jit(do_not_specialize=_ROW_ARGS)
    def _add_kernel(
        dst, start, d1, d2, n_tok, s0, s1, s2, s_tok,
        upd, n_rows,
        K: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr, ALIGN: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        rmask = rows < n_rows
        off = _row_offsets(rows, start.to(tl.int64), d1, d2, n_tok, s0.to(tl.int64),
                           s1.to(tl.int64), s2.to(tl.int64), s_tok.to(tl.int64), ALIGN)
        cols = tl.arange(0, BLOCK_K)
        cmask = cols < K
        mask = rmask[:, None] & cmask[None, :]
        ptr = dst + off[:, None] + cols[None, :]
        y = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(upd + rows[:, None] * K + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        tl.store(ptr, (y + d).to(dst.dtype.element_ty), mask=mask)

    @triton.jit
    def _tanh(x):
        return 1.0 - 2.0 / (1.0 + tl.exp(2.0 * x))

    @triton.jit
    def _head_math(u1, u2, rows, n_tok, hh, jj, coef, log_s, theta, w1, b1, w2, b2, eps,
                   H: tl.constexpr, HALF: tl.constexpr, BH: tl.constexpr, BHALF: tl.constexpr,
                   BR: tl.constexpr, ROTARY: tl.constexpr, SCALE: tl.constexpr,
                   HID: tl.constexpr, IEEE: tl.constexpr):
        if ROTARY:
            th = tl.load(theta + jj, mask=jj < HALF, other=0.0)
            pos = (rows % n_tok).to(tl.float32)
            ang = pos[:, None, None] * th[None, None, :]
            cs = tl.cos(ang)
            sn = tl.sin(ang)
            r1 = u1 * cs - u2 * sn
            r2 = u2 * cs + u1 * sn
            u1 = r1
            u2 = r2
        ss = tl.sum(u1 * u1, axis=2) + tl.sum(u2 * u2, axis=2)
        inv = 1.0 / tl.sqrt_rn(ss / (2 * HALF) + eps)
        u1 = u1 * inv[:, :, None]
        u2 = u2 * inv[:, :, None]
        if SCALE >= 1:
            a = tl.load(coef + hh, mask=hh < H, other=0.0).to(tl.float32) * log_s
            if SCALE == 2:
                M: tl.constexpr = BR * BH
                a1 = tl.reshape(u1, (M, BHALF))
                a2 = tl.reshape(u2, (M, BHALF))
                kk = tl.arange(0, HID)
                jm = jj < HALF
                w1a = tl.load(w1 + kk[None, :] * (2 * HALF) + jj[:, None], mask=jm[:, None], other=0.0)
                w1b = tl.load(w1 + kk[None, :] * (2 * HALF) + HALF + jj[:, None], mask=jm[:, None], other=0.0)
                w2a = tl.load(w2 + jj[None, :] * HID + kk[:, None], mask=jm[None, :], other=0.0)
                w2b = tl.load(w2 + (jj[None, :] + HALF) * HID + kk[:, None], mask=jm[None, :], other=0.0)
                bias1 = tl.load(b1 + kk).to(tl.float32)
                bias2a = tl.load(b2 + jj, mask=jm, other=0.0).to(tl.float32)
                bias2b = tl.load(b2 + HALF + jj, mask=jm, other=0.0).to(tl.float32)
                if IEEE:
                    hid = tl.dot(a1, w1a.to(tl.float32), input_precision="ieee")
                    hid += tl.dot(a2, w1b.to(tl.float32), input_precision="ieee")
                else:
                    hid = tl.dot(a1.to(tl.float16), w1a.to(tl.float16))
                    hid += tl.dot(a2.to(tl.float16), w1b.to(tl.float16))
                hid = hid + bias1[None, :]
                hid = 0.5 * hid * (1.0 + tl.math.erf(hid * 0.7071067811865476))
                if IEEE:
                    g1 = tl.dot(hid, w2a.to(tl.float32), input_precision="ieee")
                    g2 = tl.dot(hid, w2b.to(tl.float32), input_precision="ieee")
                else:
                    hid16 = hid.to(tl.float16)
                    g1 = tl.dot(hid16, w2a.to(tl.float16))
                    g2 = tl.dot(hid16, w2b.to(tl.float16))
                g1 = _tanh(g1 + bias2a[None, :]) + 1.0
                g2 = _tanh(g2 + bias2b[None, :]) + 1.0
                u1 = u1 * a[None, :, None] * tl.reshape(g1, (BR, BH, BHALF))
                u2 = u2 * a[None, :, None] * tl.reshape(g2, (BR, BH, BHALF))
            else:
                u1 = u1 * a[None, :, None]
                u2 = u2 * a[None, :, None]
        return u1, u2

    @triton.jit(do_not_specialize=["ld_in", "col_in", "ld_out", "col_out", "n_rows", "n_tok"])
    def _heads_kernel(
        src, ld_in, col_in, dst, ld_out, col_out, n_rows, n_tok,
        coef, log_s, theta, w1, b1, w2, b2, eps,
        H: tl.constexpr, HALF: tl.constexpr, BH: tl.constexpr, BHALF: tl.constexpr,
        BLOCK_R: tl.constexpr, ROTARY: tl.constexpr, SCALE: tl.constexpr,
        HID: tl.constexpr, IEEE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        hh = tl.arange(0, BH)
        jj = tl.arange(0, BHALF)
        mask = (rows < n_rows)[:, None, None] & (hh < H)[None, :, None] & (jj < HALF)[None, None, :]
        cofs = hh[None, :, None] * (2 * HALF) + jj[None, None, :]
        p_in = src + rows[:, None, None] * ld_in + col_in + cofs
        u1 = tl.load(p_in, mask=mask, other=0.0).to(tl.float32)
        u2 = tl.load(p_in + HALF, mask=mask, other=0.0).to(tl.float32)
        u1, u2 = _head_math(u1, u2, rows, n_tok, hh, jj, coef, log_s, theta, w1, b1, w2, b2, eps,
                            H, HALF, BH, BHALF, BLOCK_R, ROTARY, SCALE, HID, IEEE)
        p_out = dst + rows[:, None, None] * ld_out + col_out + cofs
        tl.store(p_out, u1.to(dst.dtype.element_ty), mask=mask)
        tl.store(p_out + HALF, u2.to(dst.dtype.element_ty), mask=mask)


if HAVE_TRITON:

    @triton.jit(do_not_specialize=_ROW_ARGS + ["o_start", "o_d1", "o_d2", "o_s0", "o_s1", "o_s2", "o_tok"])
    def _post_kernel(
        src, start, d1, d2, n_tok, s0, s1, s2, s_tok,
        att, wo_t, bo, wu_t, bu, wd_t, bd,
        dst, o_start, o_d1, o_d2, o_s0, o_s1, o_s2, o_tok,
        n_rows, eps,
        C: tl.constexpr, HID: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, BH: tl.constexpr,
        ALIGN: tl.constexpr, O_ALIGN: tl.constexpr,
    ):
        """y = h + Wd gelu(Wu norm(h) + bu) + bd with h = x + Wo att + bo (gains folded)."""
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BM + tl.arange(0, BM).to(tl.int64)
        rmask = rows < n_rows
        cols = tl.arange(0, C)
        acc = tl.zeros((BM, C), dtype=tl.float32)
        for k0 in range(0, C, BK):
            kk = k0 + tl.arange(0, BK)
            a = tl.load(att + rows[:, None] * C + kk[None, :], mask=rmask[:, None], other=0.0)
            w = tl.load(wo_t + kk[:, None] * C + cols[None, :])
            acc = tl.dot(a, w, acc)
        off = _row_offsets(rows, start.to(tl.int64), d1, d2, n_tok, s0.to(tl.int64),
                           s1.to(tl.int64), s2.to(tl.int64), s_tok.to(tl.int64), ALIGN)
        x = tl.load(src + off[:, None] + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        h = acc + tl.load(bo + cols).to(tl.float32)[None, :] + x
        inv = 1.0 / tl.sqrt_rn(tl.sum(h * h, axis=1) / C + eps)
        hn = (h * inv[:, None]).to(tl.float16)
        acc = h
        for j0 in range(0, HID, BH):
            jj = j0 + tl.arange(0, BH)
            wu = tl.load(wu_t + cols[:, None] * HID + jj[None, :])
            t = tl.dot(hn, wu) + tl.load(bu + jj).to(tl.float32)[None, :]
            t = 0.5 * t * (1.0 + tl.math.erf(t * 0.7071067811865476))
            wd = tl.load(wd_t + jj[:, None] * C + cols[None, :])
            acc = tl.dot(t.to(tl.float16), wd, acc)
        acc = acc + tl.load(bd + cols).to(tl.float32)[None, :]
        o_off = _row_offsets(rows, o_start.to(tl.int64), o_d1, o_d2, n_tok, o_s0.to(tl.int64),
                             o_s1.to(tl.int64), o_s2.to(tl.int64), o_tok.to(tl.int64), O_ALIGN)
        tl.store(dst + o_off[:, None] + cols[None, :], acc.to(dst.dtype.element_ty), mask=rmask[:, None])


    @triton.jit(do_not_specialize=_ROW_ARGS + ["q_ld", "q_col", "k_ld", "k_col", "v_ld", "v_col"])
    def _proj_kernel(
        src, start, d1, d2, n_tok, s0, s1, s2, s_tok, n_rows, eps0, eps1,
        wq, bq, q_out, q_ld, q_col,
        wk, bk, k_out, k_ld, k_col,
        wv, bv, v_out, v_ld, v_col,
        coef, log_s, theta, g1w, g1b, g2w, g2b,
        C: tl.constexpr, H: tl.constexpr, HALF: tl.constexpr, BM: tl.constexpr,
        G: tl.constexpr, VB: tl.constexpr, DO_Q: tl.constexpr, DO_K: tl.constexpr, DO_V: tl.constexpr,
        ROTARY: tl.constexpr, SCALE: tl.constexpr, HID: tl.constexpr, ALIGN: tl.constexpr,
    ):
        """Fused input normalisation, projections and per-head preparation (half compute).

        Weights are the half copies in checkpoint orientation (outputs x inputs) with the
        gains folded in; biases single precision.
        """
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BM + tl.arange(0, BM).to(tl.int64)
        rmask = rows < n_rows
        off = _row_offsets(rows, start.to(tl.int64), d1, d2, n_tok, s0.to(tl.int64),
                           s1.to(tl.int64), s2.to(tl.int64), s_tok.to(tl.int64), ALIGN)
        cols = tl.arange(0, C)
        x = tl.load(src + off[:, None] + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        inv = 1.0 / tl.sqrt_rn(tl.sum(x * x, axis=1) / C + eps0)
        u = (x * inv[:, None]).to(tl.float16)
        jj = tl.arange(0, HALF)
        gg = tl.arange(0, G)
        nn = tl.arange(0, G * HALF)
        smask = rmask[:, None, None]
        for grp in tl.static_range(H // G):
            hh = grp * G + gg
            r1 = (grp * G + nn // HALF) * (2 * HALF) + nn % HALF
            hofs = hh[None, :, None] * (2 * HALF) + jj[None, None, :]
            if DO_Q:
                w = tl.load(wq + r1[None, :] * C + cols[:, None])
                q1 = tl.dot(u, w) + tl.load(bq + r1).to(tl.float32)[None, :]
                w = tl.load(wq + (r1[None, :] + HALF) * C + cols[:, None])
                q2 = tl.dot(u, w) + tl.load(bq + r1 + HALF).to(tl.float32)[None, :]
                q1, q2 = _head_math(tl.reshape(q1, (BM, G, HALF)), tl.reshape(q2, (BM, G, HALF)),
                                    rows, n_tok, hh, jj, coef, log_s, theta, g1w, g1b, g2w, g2b, eps1,
                                    H, HALF, G, HALF, BM, ROTARY, SCALE, HID, False)
                p = q_out + rows[:, None, None] * q_ld + q_col + hofs
                tl.store(p, q1.to(q_out.dtype.element_ty), mask=smask)
                tl.store(p + HALF, q2.to(q_out.dtype.element_ty), mask=smask)
            if DO_K:
                w = tl.load(wk + r1[None, :] * C + cols[:, None])
                k1 = tl.dot(u, w) + tl.load(bk + r1).to(tl.float32)[None, :]
                w = tl.load(wk + (r1[None, :] + HALF) * C + cols[:, None])
                k2 = tl.dot(u, w) + tl.load(bk + r1 + HALF).to(tl.float32)[None, :]
                k1, k2 = _head_math(tl.reshape(k1, (BM, G, HALF)), tl.reshape(k2, (BM, G, HALF)),
                                    rows, n_tok, hh, jj, coef, log_s, theta, g1w, g1b, g2w, g2b, eps1,
                                    H, HALF, G, HALF, BM, ROTARY, 0, HID, False)
                p = k_out + rows[:, None, None] * k_ld + k_col + hofs
                tl.store(p, k1.to(k_out.dtype.element_ty), mask=smask)
                tl.store(p + HALF, k2.to(k_out.dtype.element_ty), mask=smask)
        if DO_V:
            vv = tl.arange(0, VB)
            for vc in tl.static_range(C // VB):
                oc = vc * VB + vv
                w = tl.load(wv + oc[None, :] * C + cols[:, None])
                v = tl.dot(u, w) + tl.load(bv + oc).to(tl.float32)[None, :]
                tl.store(v_out + rows[:, None] * v_ld + v_col + oc[None, :], v.to(v_out.dtype.element_ty),
                         mask=rmask[:, None])


#: widths handled by the fused post-attention and projection kernels (half compute)
FUSED_WIDTHS = (256,)
POST_CONFIG = {"BM": 64, "BK": 128, "BH": 64, "num_warps": 8, "num_stages": 1}
PROJ_CONFIG = {"BM": 32, "G": 2, "VB": 64, "num_warps": 4, "num_stages": 1}
#: Enable the fused projection for blocks that use rotary embeddings.
PROJ_ROTARY = False


def post(
    src: RowDesc,
    start: int,
    att: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    dst: RowDesc,
    n_rows: int,
    eps: float,
) -> None:
    """Fuse the output projection, both residual sums and the feed-forward layer.

    ``weights`` pairs each transposed half-precision matrix with its bias in
    output, up-projection and down-projection order.
    """
    c_w = att.shape[-1]
    wo_t, bo, wu_t, bu, wd_t, bd = weights
    cfg = POST_CONFIG
    grid = (triton.cdiv(n_rows, cfg["BM"]),)
    _post_kernel[grid](
        src.tensor, start, src.d1, src.d2, src.tokens, src.s0, src.s1, src.s2, src.s_tok,
        att, wo_t, bo, wu_t, bu, wd_t, bd,
        dst.tensor, start, dst.d1, dst.d2, dst.s0, dst.s1, dst.s2, dst.s_tok,
        n_rows, eps,
        C=c_w, HID=2 * c_w, BM=cfg["BM"], BK=cfg["BK"], BH=cfg["BH"],
        ALIGN=src.align, O_ALIGN=dst.align, num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )


def fused_ok(width: int, heads_: int) -> bool:
    """Whether the fused kernels cover a block of this shape (half compute)."""
    half = width // heads_ // 2
    return width in FUSED_WIDTHS and heads_ == _next_pow2(heads_) and half >= 16 \
        and half == _next_pow2(half) and width // heads_ % 2 == 0


Seg = tuple  # (weight half [C, C], bias f32 [C], out buffer, ld, col)


def project(
    src: RowDesc,
    start: int,
    n_rows: int,
    q: Seg | None,
    k: Seg | None,
    v: Seg | None,
    heads_: int,
    *,
    rotary: bool,
    scale: int,
    coef: torch.Tensor | None,
    log_s: float,
    theta: torch.Tensor | None,
    gate: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    eps0: float,
    eps1: float,
) -> None:
    """Fused ``norm -> projection -> per-head preparation`` for the selected outputs."""
    c_w = src.tensor.shape[-1]
    half = c_w // heads_ // 2
    cfg = PROJ_CONFIG
    any_seg = q or k or v
    assert any_seg is not None
    dummy = any_seg[2]
    q_ = q or (dummy, dummy, dummy, 0, 0)
    k_ = k or (dummy, dummy, dummy, 0, 0)
    v_ = v or (dummy, dummy, dummy, 0, 0)
    g1w, g1b, g2w, g2b = gate if gate is not None else (dummy, dummy, dummy, dummy)
    grid = (triton.cdiv(n_rows, cfg["BM"]),)
    _proj_kernel[grid](
        src.tensor, start, src.d1, src.d2, src.tokens, src.s0, src.s1, src.s2, src.s_tok,
        n_rows, eps0, eps1,
        *q_, *k_, *v_,
        coef if coef is not None else dummy, log_s, theta if theta is not None else dummy,
        g1w, g1b, g2w, g2b,
        C=c_w, H=heads_, HALF=half, BM=cfg["BM"], G=min(cfg["G"], heads_), VB=cfg["VB"],
        DO_Q=q is not None, DO_K=k is not None, DO_V=v is not None,
        ROTARY=rotary, SCALE=scale, HID=64, ALIGN=src.align,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )


def _next_pow2(v: int) -> int:
    return 1 << max(0, (v - 1).bit_length())


def _row_block(k: int, elem_target: int = 4096) -> tuple[int, int, int]:
    """(BLOCK_K, BLOCK_R, num_warps) for rows of length ``k``."""
    block_k = _next_pow2(k)
    block_r = max(1, min(64, elem_target // block_k))
    warps = 4 if block_k * block_r <= 4096 else 8
    return block_k, block_r, warps


def row_norm(
    src: RowDesc,
    start: int,
    n_rows: int,
    dst: torch.Tensor,
    gain: torch.Tensor | None,
    eps: float,
) -> None:
    """Apply RMS normalization with optional gain and write the rows to dense ``dst``."""
    k = dst.shape[-1]
    block_k, block_r, warps = _row_block(k)
    grid = (triton.cdiv(n_rows, block_r),)
    _norm_kernel[grid](
        src.tensor, start, src.d1, src.d2, src.tokens, src.s0, src.s1, src.s2, src.s_tok,
        dst, gain if gain is not None else dst, n_rows, eps,
        K=k, BLOCK_K=block_k, BLOCK_R=block_r, HAS_GAIN=gain is not None, ALIGN=src.align,
        num_warps=warps,
    )


def residual_norm(
    src: RowDesc,
    start: int,
    upd: torch.Tensor,
    dst: RowDesc,
    d_start: int,
    n_rows: int,
    hn: torch.Tensor | None,
    eps: float,
    bias: torch.Tensor | None = None,
) -> None:
    """Write the residual sum plus optional bias to ``dst``.

    If supplied, ``hn`` receives the normalized sum before the bias is added.
    """
    k = upd.shape[-1]
    block_k, block_r, warps = _row_block(k)
    grid = (triton.cdiv(n_rows, block_r),)
    _resid_norm_kernel[grid](
        src.tensor, start, src.d1, src.d2, src.tokens, src.s0, src.s1, src.s2, src.s_tok,
        upd,
        dst.tensor, d_start, dst.d1, dst.d2, dst.s0, dst.s1, dst.s2, dst.s_tok,
        hn if hn is not None else upd, bias if bias is not None else upd, n_rows, eps,
        K=k, BLOCK_K=block_k, BLOCK_R=block_r, WRITE_NORM=hn is not None, HAS_BIAS=bias is not None,
        ALIGN=src.align, O_ALIGN=dst.align, num_warps=warps,
    )


def residual_add(dst: RowDesc, start: int, upd: torch.Tensor, n_rows: int) -> None:
    """``dst[r] += upd[r]`` in place."""
    k = upd.shape[-1]
    block_k, block_r, warps = _row_block(k)
    grid = (triton.cdiv(n_rows, block_r),)
    _add_kernel[grid](
        dst.tensor, start, dst.d1, dst.d2, dst.tokens, dst.s0, dst.s1, dst.s2, dst.s_tok,
        upd, n_rows, K=k, BLOCK_K=block_k, BLOCK_R=block_r, ALIGN=dst.align, num_warps=warps,
    )


def heads(
    src: torch.Tensor,
    ld_in: int,
    col_in: int,
    dst: torch.Tensor,
    ld_out: int,
    col_out: int,
    n_rows: int,
    n_tok: int,
    heads_: int,
    head_width: int,
    *,
    rotary: bool,
    scale: int,
    coef: torch.Tensor | None,
    log_s: float,
    theta: torch.Tensor | None,
    gate: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    eps: float,
) -> None:
    """Per-head preparation of ``n_rows`` rows: rotation, normalisation, query scaling.

    Head ``h`` of row ``r`` is read at ``src[r * ld_in + col_in + h * c ...]`` and
    written at ``dst[r * ld_out + col_out + h * c ...]`` (may be the same memory).
    ``scale``: 0 none, 1 log, 2 gated log.
    """
    half = head_width // 2
    bhalf = _next_pow2(half)
    if scale == 2:
        bhalf = max(bhalf, 16)
    bh = _next_pow2(heads_)
    per_row = bh * bhalf
    block_r = max(1, min(64, 1024 // per_row))
    if scale == 2:
        block_r = max(block_r, -(-16 // bh))
        block_r = min(block_r, max(1, 128 // bh)) if bh < 128 else block_r
        block_r = _next_pow2(block_r)
    ieee = src.dtype == torch.float32
    grid = (triton.cdiv(n_rows, block_r),)
    w1, b1, w2, b2 = gate if gate is not None else (src, src, src, src)
    _heads_kernel[grid](
        src, ld_in, col_in, dst, ld_out, col_out, n_rows, n_tok,
        coef if coef is not None else src, log_s, theta if theta is not None else src,
        w1, b1, w2, b2, eps,
        H=heads_, HALF=half, BH=bh, BHALF=bhalf, BLOCK_R=block_r, ROTARY=rotary, SCALE=scale,
        HID=64, IEEE=ieee, num_warps=4,
    )


def log_tokens(s: int) -> float:
    """``ln(max(S, 1))``."""
    return math.log(max(s, 1))
