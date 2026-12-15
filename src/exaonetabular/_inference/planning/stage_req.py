"""Estimate forward pass memory and the layout of cached context records."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import NamedTuple

import torch

from exaonetabular._inference.common import AttentionSite, BoundModel, HardwareFacts, RecordLike, StageDims
from exaonetabular._inference.planning import intsearch as _intsearch
from exaonetabular._inference.planning import peak as _peak
from exaonetabular._inference.planning.budget import Requirement

__all__ = [
    "FieldPlacement",
    "FieldSpec",
    "PackedLayout",
    "attention_bound",
    "attention_bound_of",
    "cell_work_bytes",
    "field_specs",
    "packed_layout",
    "record_layer_sizes",
    "replay_workspace",
    "residual_bytes",
    "stage_requirement",
    "statistics_work_bytes",
    "transfer_buffer_capacities",
]

_RANK_CAP = 8192

_index = operator.index


def _as_int(name: str, value: object) -> int:
    """Convert an integer argument to a built-in integer and reject booleans."""
    if type(value) is int:
        return value
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    try:
        return _index(value)  # type: ignore[arg-type]
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {value!r}") from None


def _as_count(name: str, value: object) -> int:
    """Validate and return a positive integer."""
    v = value if type(value) is int else _as_int(name, value)
    if v < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return v


def _as_nonneg(name: str, value: object) -> int:
    """Validate and return a non-negative integer."""
    v = value if type(value) is int else _as_int(name, value)
    if v < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return v


class _Derived:
    """Reusable memory estimates and size factors derived from model dimensions."""

    __slots__ = (
        "col_coef",
        "col_max_even",
        "col_max_odd",
        "cols_first2",
        "cols_last2",
        "cols_max3",
        "d",
        "e_col",
        "e_icl",
        "groups_all",
        "groups_head",
        "h_a",
        "h_b",
        "h_row",
        "last_desc",
        "m1",
        "o",
        "p",
        "proj_coef",
        "t_col",
        "t_row",
        "v_max",
        "w",
    )

    def __init__(self, dims: StageDims) -> None:
        w = _index(dims.embed_width)
        e_col = _index(dims.column_element_size)
        self.w = w
        self.d = _index(dims.row_width)
        self.t_col = _index(dims.column_extra)
        self.t_row = _index(dims.row_tokens)
        self.p = _index(dims.group_size)
        self.o = _index(dims.head_outputs)
        self.e_col = e_col
        self.e_icl = _index(dims.context_element_size)
        self.h_a = _index(dims.gather_heads)
        self.h_b = _index(dims.spread_heads)
        self.h_row = _index(dims.row_heads)
        self.proj_coef = 32 * self.t_row * w + 12 * self.d

        layers = dims.column_layers
        if not layers:
            raise ValueError("the model description has no column-row block (C >= 1)")
        self.m1 = _index(layers[0][0])
        coef = [2 * _index(m) * _index(k) * e_col for m, k in layers]
        coef[-1] += w * e_col
        self.col_coef = tuple(coef)
        C = len(coef)
        # Replay starts with the cell layer, so the first column layer occupies the second position.
        self.col_max_odd = max(coef[1::2], default=0)  # odd positions 3, 5, ...
        self.col_max_even = max(coef[0::2])  # even positions 2, 4, ...
        self.cols_first2 = sum(coef[:2])
        self.cols_max3 = max((coef[i] + coef[i + 1] + coef[i + 2] for i in range(C - 2)), default=0)
        self.cols_last2 = sum(coef[-2:]) if C >= 2 else None

        blocks = tuple(dims.context_blocks)
        if not blocks:
            raise ValueError("the model description has no in-context layer (L >= 1)")
        self.v_max = max(_index(b.V) for b in blocks)
        self.groups_all = tuple(dict.fromkeys(tuple(b) for b in blocks))
        self.groups_head = tuple(dict.fromkeys(tuple(b) for b in blocks[:-1]))
        self.last_desc = tuple(blocks[-1])


_DERIVED: dict[int, tuple[StageDims, _Derived]] = {}
_DERIVED_LIMIT = 64


def _derived(dims: StageDims) -> _Derived:
    hit = _DERIVED.get(id(dims))
    if hit is not None and hit[0] is dims:
        return hit[1]
    value = _Derived(dims)
    if len(_DERIVED) >= _DERIVED_LIMIT:
        _DERIVED.clear()
    _DERIVED[id(dims)] = (dims, value)
    return value


def _seg(x: int) -> int:
    return _intsearch.segment_bytes(x)


def residual_bytes(dims: StageDims, b: int, r: int, g: int) -> int:
    """Return the bytes needed for the float32 residual tensor, including extra rows and tokens."""
    return (
        4
        * _as_int("b", b)
        * (_as_int("r", r) + _index(dims.column_extra))
        * (_as_int("g", g) + _index(dims.row_tokens))
        * _index(dims.embed_width)
    )


def cell_work_bytes(dims: StageDims, n: int, r: int) -> int:
    """Estimate the cell embedding workspace in bytes for a batch of feature groups and rows."""
    return (
        _as_int("n", n)
        * _as_int("r", r)
        * (1024 * _index(dims.group_size) + 40 * _index(dims.embed_width))
    )


def statistics_work_bytes(dims: StageDims, n: int, S: int) -> int:
    """Estimate the workspace in bytes for computing statistics over the context rows."""
    return 192 * _as_int("n", n) * _index(dims.group_size) * _as_int("S", S)


def attention_bound(b: int, q: int, s: int, x: int, h: int) -> int:
    """Return an upper bound in bytes on the attention workspace for a batch."""
    if type(b) is int and type(q) is int and type(s) is int and type(x) is int and type(h) is int:
        if b < 0 or q < 0 or s < 0 or x < 0 or h < 0:
            raise ValueError(f"attention_bound arguments must be >= 0, got {(b, q, s, x, h)!r}")
    else:
        b = _as_nonneg("b", b)
        q = _as_nonneg("q", q)
        s = _as_nonneg("s", s)
        x = _as_nonneg("x", x)
        h = _as_nonneg("h", h)
    return b * (128 * (q + s) * x + 12 * q * s * h)


def attention_bound_of(
    dims: StageDims,
    site: AttentionSite,
    x: int,
    q: int,
    s: int,
    *,
    layer: int = 0,
) -> int:
    """Bound the attention workspace for one item using the head count at the given site."""
    if site is AttentionSite.COLUMN_GATHER:
        h = dims.gather_heads
    elif site is AttentionSite.COLUMN_SPREAD:
        h = dims.spread_heads
    elif site is AttentionSite.ROW:
        h = dims.row_heads
    elif site is AttentionSite.CONTEXT:
        h = dims.context_blocks[_as_int("layer", layer)].H
    else:
        raise ValueError(f"unknown attention site {site!r}")
    return attention_bound(1, q, s, x, _index(h))


def _cell_entry(p: int, S: int, F: int) -> int:
    return F * (p * (4 + 12 * (S if S < _RANK_CAP else _RANK_CAP)) + 1)


def record_layer_sizes(dims: StageDims, S: int, F: int) -> list[int]:
    """Return the byte sizes of the cell, column and context layers in replay order."""
    S = _as_int("S", S)
    F = _as_int("F", F)
    dv = _derived(dims)
    sizes = [_cell_entry(dv.p, S, F)]
    sizes.extend(F * c for c in dv.col_coef)
    k = 2 * S * dv.e_icl
    sizes.extend(k * _index(blk.V) for blk in dims.context_blocks)
    return sizes


class FieldSpec(NamedTuple):
    """Shape, data type and storage requirements of one field in a stored layer."""

    #: Size of a single element in bytes.
    element_size: int
    #: Total bytes for this field in one record.
    nbytes: int
    #: Shape for a single record, with a leading dimension of one.
    shape: tuple[int, ...]
    dtype: torch.dtype


class FieldPlacement(NamedTuple):
    offset: int
    length: int
    #: Shape with the number of records as its leading dimension.
    shape: tuple[int, ...]
    dtype: torch.dtype


class PackedLayout(NamedTuple):
    placements: tuple[FieldPlacement, ...]
    #: Total bytes for the packed layer, including alignment padding.
    total: int


def field_specs(fields: Sequence[torch.Tensor]) -> tuple[FieldSpec, ...]:
    """Describe the host tensors of one stored layer as :class:`FieldSpec` values."""
    out = []
    for t in fields:
        u = int(t.element_size())
        out.append(FieldSpec(u, int(t.numel()) * u, tuple(int(e) for e in t.shape), t.dtype))
    return tuple(out)


def packed_layout(fields: Sequence[FieldSpec], n: int) -> PackedLayout:
    """Pack one layer across records, aligning each field to its element size."""
    n = _as_int("n", n)
    placements = []
    end = 0
    for f in fields:
        u = _index(f.element_size)
        start = -(-end // u) * u if end else 0
        length = n * _index(f.nbytes)
        shape = (n, *tuple(f.shape)[1:])
        placements.append(FieldPlacement(start, length, shape, f.dtype))
        end = start + length
    return PackedLayout(tuple(placements), end)


def _group_layer_size(tensors: Sequence[torch.Tensor], n: int) -> int:
    end = 0
    for t in tensors:
        u = t.itemsize
        if end:
            end = -(-end // u) * u
        end += n * t.nbytes
    return end


def replay_workspace(records: Sequence[RecordLike]) -> int:
    """Return the combined size in bytes of the two alternating layer buffers used for replay."""
    n = len(records)
    odd = 0  # layers 1, 3, 5, ... (1-based)
    even = 0  # layers 2, 4, 6, ...
    for i, (_, tensors) in enumerate(records[0].layers):
        g = _group_layer_size(tensors, n)
        if i & 1:
            if g > even:
                even = g
        elif g > odd:
            odd = g
    return odd + even


def transfer_buffer_capacities(
    prefix_sizes: Sequence[int],
    context_sizes: Sequence[int],
    capture: bool,
) -> tuple[int, ...]:
    """Return transfer buffer capacities in bytes for a single buffer or two during capture."""
    T = _index(max(context_sizes))
    if not capture:
        return (T,)
    z = [*prefix_sizes, *context_sizes]
    first = max(T, _index(max(z[0::2], default=0)))
    second = max(T, _index(max(z[1::2], default=0)))
    return (first, second)


def _peaks(
    groups: tuple[tuple[int, ...], ...],
    B: int,
    n: int,
    S: int,
    hw: HardwareFacts,
    joint: bool,
) -> tuple[int, int]:
    """Find the largest attention and projection memory estimates across context blocks."""
    a_max = 0
    v_max = 0
    P = hw.P
    L = hw.L
    block_peak = _peak.block_peak
    for desc in groups:
        rec = block_peak(B, n, S, *desc, P, L, joint)
        a = rec.peak_bytes
        v = rec.projection_peak_bytes
        if a > a_max:
            a_max = a
        if v > v_max:
            v_max = v
    return a_max, v_max


def stage_requirement(
    model: BoundModel,
    S: int,
    Q: int,
    F: int,
    B: int,
    *,
    capture: bool = False,
    hardware: HardwareFacts | None = None,
) -> Requirement:
    """Estimate peak device memory across all stages of one forward pass."""
    S = _as_count("S", S)
    Q = _as_count("Q", Q)
    F = _as_count("F", F)
    B = _as_count("B", B)
    dv = _derived(model.dims)

    w = dv.w
    d = dv.d
    t_col = dv.t_col
    R = S + Q

    base = 4 * B * (R + t_col) * (F + dv.t_row) * w
    sig = 192 * B * dv.p * S
    kap = B * (1024 * dv.p + 40 * w)
    P_cell = 8 * B * S * w + (sig if sig > kap else kap)
    m1 = dv.m1
    s_a = S + t_col
    q_b = R + t_col
    a_gather = 128 * (m1 + s_a) * w + 12 * m1 * s_a * dv.h_a
    a_spread = 128 * (q_b + m1) * w + 12 * q_b * m1 * dv.h_b
    P_col = 8 * B * F * w * m1 + (a_gather if a_gather > a_spread else a_spread)
    g_row = F + dv.t_row
    P_row = 256 * g_row * w + 12 * g_row * g_row * dv.h_row
    P_proj = R * B * dv.proj_coef
    P = base + max(P_cell, P_col, P_row, P_proj)

    J = 4 * B * R * d
    h1 = 20 * B * S * d
    h2 = 4 * B * Q * dv.o + 16 * B * (3 * d + dv.o)
    H = h1 if h1 > h2 else h2

    hw = hardware if hardware is not None else _peak.read_hardware_facts(model.device)
    A1, V = _peaks(dv.groups_all, B, 1, S, hw, False)

    T = 2 * B * S * dv.v_max * dv.e_icl
    common = max(V, A1, H)

    if not capture:
        K = _seg(T)
        first = J + K + common
        if first <= P:
            # The earlier stages already dominate the peak, so evaluating the joint route cannot lower it.
            return Requirement(P, 0)
        A_whole, _ = _peaks(dv.groups_head, B, R, S, hw, True)
        a_last, _ = _peaks((dv.last_desc,), B, Q, S, hw, True)
        if a_last > A_whole:
            A_whole = a_last
        second = J + (A_whole if A_whole > H else H)
        return Requirement(max(P, first if first < second else second), 0)

    cell = B * _cell_entry(dv.p, S, F)
    BF = B * F
    odd_pre = BF * dv.col_max_odd
    if cell > odd_pre:
        odd_pre = cell
    even_pre = BF * dv.col_max_even
    K = _seg(T if T > odd_pre else odd_pre) + _seg(T if T > even_pre else even_pre)
    g_first = cell + BF * dv.cols_first2
    g_rest = BF * dv.cols_max3
    G = g_first if g_first > g_rest else g_rest
    Z = cell + BF * dv.col_coef[-1] if dv.cols_last2 is None else BF * dv.cols_last2
    left = P + (G if G > K else K)
    right = J + K + common + Z
    return Requirement(left if left > right else right, 0)
