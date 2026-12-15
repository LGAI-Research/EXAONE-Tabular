"""Embed numerical features, categorical features and context labels."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import torch

from exaonetabular._inference.common import (
    BudgetLike,
    ChunkAction,
    Guard,
    RecordSink,
    Stage,
    Summary,
    SummaryKey,
    TokenState,
)
from exaonetabular._inference.model.params import CellParameters
from exaonetabular._inference.planning.budget import Requirement, work_tile_limit
from exaonetabular._inference.planning.intsearch import balanced_count

__all__ = ["ROW_TILE_CAP", "CellStatistics", "embed"]

ROW_TILE_CAP: int = 2048

_KNOT_CAP = 8192
_RESIDUAL_BYTES = 4
_LABEL_COEFF = 8
_GROUP_TABLE_COEFF = 128
_STAT_COEFF = 192
_CELL_POSITION_COEFF = 1024
_CELL_EMBED_COEFF = 40

#: Kernel use: ``None`` = not decided yet, ``False`` = unavailable / failed.
_kernel_state: dict[str, Any] = {"module": None, "usable": None}


class CellStatistics(NamedTuple):
    """Stored column statistics of a unit batch, on the device.

    Field order = field order of the cell layer of a context record.
    """

    #: float32 ``(B, f, 1, P)``
    means: torch.Tensor
    #: float32 ``(B, 3, f, P, Kn)``
    ranks: torch.Tensor
    #: bool ``(B, f)``
    flags: torch.Tensor


def _group_columns(f: int, P: int) -> list[list[int]]:
    """``col(g, i) = (g + 2**i) mod f`` for every group ``g`` and position ``i``."""
    offsets = [pow(2, i, f) for i in range(P)]
    return [[(g + o) % f for o in offsets] for g in range(f)]


def _c_stat(n: int, P: int, S: int) -> int:
    return _STAT_COEFF * n * P * S


def _c_cell(n: int, t: int, P: int, E: int) -> int:
    return n * t * (_CELL_POSITION_COEFF * P + _CELL_EMBED_COEFF * E)


def _note(summary: Summary, point: str, figure: int) -> None:
    summary[SummaryKey.GUARD] = point
    summary[SummaryKey.REQUIRED_BYTES] = figure


def _note_tile(summary: Summary, point: str, value: int) -> None:
    tiles = summary.get(SummaryKey.LARGEST_TILES)
    if tiles is None:
        tiles = {}
        summary[SummaryKey.LARGEST_TILES] = tiles
    previous = tiles.get(point)
    tiles[point] = value if previous is None else max(previous, value)


def _test(budget: BudgetLike, summary: Summary, figure: int, point: str) -> None:
    _note(summary, point, figure)
    budget.for_execution().guard(Requirement(figure), point)


def _fit(budget: BudgetLike, summary: Summary, n: int, per_item: int, point: str) -> int:
    _note(summary, point, per_item)
    result = int(budget.count(n, lambda m: Requirement(m * per_item), point))
    _note_tile(summary, point, result)
    return result


def _knot_positions(values: torch.Tensor, S: int, K: int) -> torch.Tensor:
    N = values.shape[0]
    device = values.device
    if K == 1:
        return torch.zeros((N, 1), dtype=torch.int64, device=device)
    j = torch.arange(K, device=device, dtype=torch.float32)
    # dense[i]: index of the distinct value of v_i among the distinct values
    fresh = values[:, 1:] != values[:, :-1]
    dense = torch.zeros((N, S), dtype=torch.int32, device=device)
    torch.cumsum(fresh, dim=1, dtype=torch.int32, out=dense[:, 1:])
    del fresh
    distinct = dense[:, -1].to(torch.int64) + 1
    # q rounded to single precision; division of exact integers in double
    # precision followed by rounding to single precision is the correctly
    # rounded single-precision quotient (operands below 2**24).
    q_a = ((distinct - 1).to(torch.float64) / float(K - 1)).to(torch.float32)
    t_a = torch.round(j.unsqueeze(0) * q_a.unsqueeze(1)).to(torch.int32)
    positions = torch.searchsorted(dense, t_a, side="left")
    del dense, t_a
    if K < S:  # regime B possible (then K == 8192)
        q_b = torch.full((), (S - 1) / (K - 1), dtype=torch.float32, device=device)
        r_b = torch.round(j * q_b).to(torch.int64)
        positions = torch.where(distinct.unsqueeze(1) > K, r_b.unsqueeze(0), positions)
    return positions


def _column_tables(
    columns: torch.Tensor,
    S: int,
    K: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and rank table of every row of ``columns``.

    ``columns``: float32 ``(N, S)`` context values (contiguous).
    Returns ``means`` float32 ``(N,)`` and ``table`` float32 ``(3, N, K)``.
    """
    finite = torch.isfinite(columns)
    count = finite.sum(dim=1)
    total = torch.where(finite, columns, 0.0).sum(dim=1, dtype=torch.float64)
    means = torch.where(count > 0, total / count.clamp(min=1), 0.0).to(torch.float32)
    del total, count
    imputed = torch.where(finite, columns, means.unsqueeze(1))
    del finite
    ordered = torch.sort(imputed, dim=1).values
    del imputed
    positions = _knot_positions(ordered, S, K)
    N = columns.shape[0]
    table = torch.empty((3, N, K), dtype=torch.float32, device=columns.device)
    knots = torch.gather(ordered, 1, positions, out=table[0])
    del positions
    table[1].copy_(torch.searchsorted(ordered, knots, side="left"))
    table[2].copy_(torch.searchsorted(ordered, knots, side="right"))
    return means, table


def _tile_statistics(
    X: torch.Tensor,
    S: int,
    groups: list[list[int]],
    g0: int,
    w: int,
    K: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Statistics of groups ``g0 .. g0+w-1`` in the record layout.

    Returns ``means`` ``(B, w, 1, P)`` and ``ranks`` ``(3, B*w, P, K)``.
    """
    B, _, f = X.shape
    P = len(groups[0])
    pairs = [c for g in range(g0, g0 + w) for c in groups[g]]
    distinct = sorted(set(pairs))
    where = {c: i for i, c in enumerate(distinct)}
    U = len(distinct)
    device = X.device
    context = X[:, :S, :]
    columns = torch.empty((B, U, S), dtype=torch.float32, device=device)
    if U == f:
        columns.copy_(context.transpose(1, 2))
    else:
        index = torch.tensor(distinct, dtype=torch.int64, device=device)
        columns.copy_(context.index_select(2, index).transpose(1, 2))
        del index
    means_u, table = _column_tables(columns.view(B * U, S), S, K)
    del columns
    spread = torch.tensor([where[c] for c in pairs], dtype=torch.int64, device=device)
    means = means_u.view(B, U).index_select(1, spread).view(B, w, 1, P)
    ranks = table.view(3, B, U, K).index_select(2, spread).view(3, B * w, P, K)
    return means, ranks


# parameters prepared for the cell computation


class _Dims(NamedTuple):
    Nc: int
    Nr: int
    E: int
    P: int
    F: int
    H: int


def _dims(params: CellParameters) -> _Dims:
    Nc, E = params.column_tokens.shape
    Nr = params.row_tokens.shape[0]
    P = params.value_weight.shape[1]
    F = params.numeric_frequencies.shape[1]
    H = params.label_weight.shape[1]
    return _Dims(int(Nc), int(Nr), int(E), int(P), int(F), int(H))


def _torch_weights(params: CellParameters, d: _Dims, dtype: torch.dtype) -> torch.Tensor:
    """Stacked transposed projections ``(4F + 8P + 2P + 1, E)`` for the tensor-library path.

    Feature order: numerical sine sums, numerical cosine sums, categorical sine
    sums, categorical cosine sums, rank features, values, missing flags and
    a constant one for the value bias.
    """
    F, E = d.F, d.E
    U_num = params.numeric_weight
    U_cat = params.categorical_weight
    rows = [
        U_num[:, :F].t(),
        U_num[:, F:].t(),
        U_cat[:, :F].t(),
        U_cat[:, F:].t(),
        params.rank_weight.t(),
        params.value_weight.t(),
        params.missing_weight.t(),
        params.value_bias.reshape(1, E),
    ]
    return torch.cat([r.to(torch.float32) for r in rows], dim=0).to(dtype)


def _label_table(params: CellParameters, width: int) -> torch.Tensor:
    """``Wy[:, k] + by`` for every class ``k``: float32 ``(H, width)`` (zero padded)."""
    H = params.label_weight.shape[1]
    E = params.label_weight.shape[0]
    table = torch.zeros((H, width), dtype=torch.float32, device=params.label_weight.device)
    torch.add(params.label_weight.t(), params.label_bias.unsqueeze(0), out=table[:, :E])
    return table


# cells: tensor-library path


class _TileStats(NamedTuple):
    """Statistics of the current group tile as ``(B, w, P[, K])`` views."""

    means: torch.Tensor  # (B, w, P)
    knots: torch.Tensor  # (B, w, P, K)
    lower: torch.Tensor  # (B, w, P, K)
    upper: torch.Tensor  # (B, w, P, K)


def _cells_torch(
    *,
    X: torch.Tensor,
    zone: torch.Tensor,
    r0: int,
    t: int,
    S: int,
    labelled: int,
    columns: torch.Tensor,
    cat: torch.Tensor,
    stats: _TileStats,
    flat: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    labels: torch.Tensor | None,
    y: torch.Tensor | None,
    params: CellParameters,
    d: _Dims,
    mixed: bool,
) -> None:
    B = X.shape[0]
    P = d.P
    w = cat.shape[1]
    K = flat[0].shape[1]
    raw = X[:, r0 : r0 + t, :].index_select(2, columns).view(B, t, w, P)
    missing = torch.isnan(raw)
    v = torch.where(torch.isfinite(raw), raw, stats.means.unsqueeze(1))
    del raw
    vv = v.permute(0, 2, 3, 1).reshape(B * w * P, t).contiguous()
    knots, lower, upper = flat
    a = torch.searchsorted(knots, vv, side="left")
    a_cur = a.clamp(max=K - 1)
    a_prev = (a - 1).clamp(min=0)
    e_cur = knots.gather(1, a_cur)
    e_prev = knots.gather(1, a_prev)
    lo_cur = lower.gather(1, a_cur)
    hi_cur = upper.gather(1, a_cur)
    hi_prev = upper.gather(1, a_prev)
    between = hi_prev + (vv - e_prev) / (e_cur - e_prev) * (lo_cur - hi_prev)
    n = torch.where(
        (a < K) & (e_cur == vv),
        (lo_cur + hi_cur) * 0.5,
        torch.where(a == 0, 0.0, torch.where(a == K, float(S), between)),
    )
    del a, a_cur, a_prev, e_cur, e_prev, lo_cur, hi_cur, hi_prev, between, vv
    u = (n / float(S)).view(B, w, P, t).permute(0, 3, 1, 2)  # (B, t, w, P)
    del n
    phi = torch.where(
        cat.unsqueeze(-1),
        params.categorical_frequencies.to(torch.float32),
        params.numeric_frequencies.to(torch.float32),
    )  # (B, w, P, F)
    arg = v.unsqueeze(-1) * phi.unsqueeze(1)  # (B, t, w, P, F)
    sines = torch.sin(arg)
    cosines = torch.cos(arg)
    del arg
    is_cat = cat.unsqueeze(1).unsqueeze(-1)
    zero = torch.zeros((), dtype=torch.float32, device=X.device)
    parts = [
        torch.where(is_cat, zero, sines).sum(dim=3),
        torch.where(is_cat, zero, cosines).sum(dim=3),
        torch.where(is_cat, sines, zero).sum(dim=3),
        torch.where(is_cat, cosines, zero).sum(dim=3),
    ]
    del sines, cosines
    harmonics = torch.arange(1, 5, device=X.device, dtype=torch.float32) * math.pi
    rarg = u.unsqueeze(-1) * harmonics  # (B, t, w, P, 4)
    parts.append(torch.cat([torch.sin(rarg), torch.cos(rarg)], dim=-1).reshape(B, t, w, 8 * P))
    del rarg, u
    parts.append(v)
    parts.append(missing.to(torch.float32))
    parts.append(torch.ones_like(v[..., :1]))
    del v, missing
    features = torch.cat(parts, dim=-1)
    del parts
    if mixed:
        projected = torch.matmul(features.to(torch.float16), weights)
    else:
        precision = torch.get_float32_matmul_precision()
        if precision != "highest":
            torch.set_float32_matmul_precision("highest")
        try:
            projected = torch.matmul(features, weights)
        finally:
            if precision != "highest":
                torch.set_float32_matmul_precision(precision)
    del features
    with_labels = min(t, max(0, labelled - r0))
    if with_labels > 0 and y is not None:
        targets = y[:, r0 : r0 + with_labels]
        if d.H == 1:
            lab = targets.to(torch.float32).unsqueeze(-1) * params.label_weight[:, 0] + params.label_bias
        else:
            assert labels is not None
            lab = labels.index_select(0, targets.reshape(-1).to(torch.int64))
        lab = lab.view(B, with_labels, 1, d.E)
        torch.add(projected[:, :with_labels], lab, out=zone[:, :with_labels])
        if with_labels < t:
            zone[:, with_labels:].copy_(projected[:, with_labels:])
    else:
        zone.copy_(projected)


# cells: fused kernel path


def _kernel_for(X: torch.Tensor, d: _Dims, *, required: bool) -> Any:
    """Select the fused kernel when the device and model dimensions allow it."""
    if X.device.type != "cuda":
        return None
    if _kernel_state["usable"] is None:
        try:
            from exaonetabular._inference.model import _cells_triton as module
        except Exception:  # noqa: BLE001 - optional compiler
            if required:
                raise
            module = None
        _kernel_state["module"] = module
        _kernel_state["usable"] = module is not None
    module = _kernel_state["module"]
    return module if _kernel_state["usable"] and module.supports(d.P, d.F, d.E) else None


class _CellWriter:
    """Write cell embeddings to the residual buffer one tile at a time.

    If an optional fused kernel fails to compile or launch, use PyTorch
    for the rest of the process. Out-of-memory errors and failures of a
    required kernel propagate to the caller.
    """

    def __init__(
        self,
        params: CellParameters,
        d: _Dims,
        X: torch.Tensor,
        Z: torch.Tensor,
        y: torch.Tensor | None,
        S: int,
        labelled: int,
        mixed: bool,
        column_table: torch.Tensor,
        *,
        require_kernel: bool,
    ) -> None:
        self.params = params
        self.d = d
        self.X = X
        self.Z = Z
        self.y = y
        self.S = S
        self.labelled = labelled
        self.mixed = mixed
        self.column_table = column_table
        self.require_kernel = require_kernel
        self.kernel = _kernel_for(X, d, required=require_kernel)
        self.prepared: Any = None
        self.weights: torch.Tensor | None = None
        self.labels: torch.Tensor | None = None
        if self.kernel is not None:
            self.prepared = self.kernel.prepare(params, mixed)
        elif require_kernel:
            raise RuntimeError("The Triton cell kernel is unavailable for this input")
        else:
            self._prepare_torch()
        self._tile: Any = None
        self._torch_tile: Any = None

    def _prepare_torch(self) -> None:
        self.weights = _torch_weights(self.params, self.d, torch.float16 if self.mixed else torch.float32)
        if self.y is not None and self.d.H != 1:
            self.labels = _label_table(self.params, self.d.E)

    def begin_tile(self, g0: int, w: int, cat_flags: torch.Tensor, stats: _TileStats) -> None:
        self.g0 = g0
        self.w = w
        self.cat_flags = cat_flags
        self.stats = stats
        if self.kernel is not None:
            flags_u8 = cat_flags.view(torch.uint8) if cat_flags.dtype == torch.bool else cat_flags.to(torch.uint8)
            self._tile = self.kernel.tile_arguments(
                Z=self.Z, Nc=self.d.Nc, Nr=self.d.Nr, g0=g0, w=w,
                column_table=self.column_table, flags=flags_u8, stats=stats, y=self.y,
            )
        else:
            self._begin_torch_tile()

    def _begin_torch_tile(self) -> None:
        B = self.X.shape[0]
        P = self.d.P
        w = self.w
        stats = self.stats
        K = stats.knots.shape[-1]
        columns = self.column_table[self.g0 : self.g0 + w].reshape(-1).to(torch.int64)
        cat = self.cat_flags.to(torch.bool).index_select(1, columns).view(B, w, P)
        flat = (
            stats.knots.reshape(B * w * P, K),
            stats.lower.reshape(B * w * P, K),
            stats.upper.reshape(B * w * P, K),
        )
        self._torch_tile = (columns, cat, flat)

    def write(self, r0: int, t: int) -> None:
        if self.kernel is not None:
            try:
                self.kernel.launch(
                    self.prepared, self._tile, X=self.X, B=self.X.shape[0], r0=r0, t=t,
                    S=self.S, K=int(self.stats.knots.shape[-1]), labelled=self.labelled,
                    mixed=self.mixed,
                )
                return
            except torch.OutOfMemoryError:
                raise
            except Exception:  # noqa: BLE001 - kernel compiler / launcher failure
                if self.require_kernel:
                    raise
                _kernel_state["usable"] = False
                self.kernel = None
                self.prepared = None
                self._tile = None
                self._prepare_torch()
                self._begin_torch_tile()
        d = self.d
        columns, cat, flat = self._torch_tile
        zone = self.Z[:, d.Nc + r0 : d.Nc + r0 + t, d.Nr + self.g0 : d.Nr + self.g0 + self.w, :]
        assert self.weights is not None
        _cells_torch(
            X=self.X, zone=zone, r0=r0, t=t, S=self.S, labelled=self.labelled,
            columns=columns, cat=cat, stats=self.stats, flat=flat, weights=self.weights,
            labels=self.labels, y=self.y, params=self.params, d=d, mixed=self.mixed,
        )

    def end_tile(self) -> None:
        self._tile = None
        self._torch_tile = None
        self.stats = None  # type: ignore[assignment]
        self.cat_flags = None  # type: ignore[assignment]


# entry point


def _check_inputs(
    X: torch.Tensor,
    y: torch.Tensor | None,
    flags: torch.Tensor | None,
    context_size: int,
    action: ChunkAction,
    stored: CellStatistics | None,
    sink: RecordSink | None,
    row_cap: int,
    group_factor: float,
) -> None:
    if not isinstance(action, ChunkAction):
        raise TypeError(f"action must be a ChunkAction, got {action!r}")
    if type(context_size) is not int or context_size < 1:
        raise ValueError(f"context_size must be a positive int, got {context_size!r}")
    if not isinstance(X, torch.Tensor) or X.dim() != 3:
        raise ValueError("X must be a three-dimensional tensor")
    if type(row_cap) is not int or row_cap < 0:
        raise ValueError(f"row_cap must be a non-negative int, got {row_cap!r}")
    if isinstance(group_factor, bool) or not isinstance(group_factor, (int, float)):
        raise ValueError(f"group_factor must be a number, got {group_factor!r}")
    if not (group_factor > 0 and math.isfinite(group_factor)):
        raise ValueError(f"group_factor must be positive and finite, got {group_factor!r}")
    if action is ChunkAction.REPLAY:
        if stored is None:
            raise ValueError(f"stored statistics are required for {action.value}")
    elif flags is None:
        raise ValueError(f"flags are required for {action.value}")
    if action is not ChunkAction.REPLAY and y is None:
        raise ValueError(f"labels are required for {action.value}")
    if action is ChunkAction.BUILD and sink is None:
        raise ValueError("a record sink is required for build")
    if action is not ChunkAction.REPLAY and X.shape[1] <= context_size:
        raise ValueError("X must hold the context rows followed by at least one query row")


def embed(
    params: CellParameters,
    X: torch.Tensor,
    y: torch.Tensor | None,
    flags: torch.Tensor | None,
    context_size: int,
    *,
    action: ChunkAction,
    budget: BudgetLike,
    mixed: bool = True,
    summary: Summary | None = None,
    stored: CellStatistics | None = None,
    sink: RecordSink | None = None,
    work_tile_bytes: int | None = None,
    row_cap: int = ROW_TILE_CAP,
    group_factor: float = 1.0,
    require_kernel: bool = False,
) -> TokenState:
    """Embed one batch of context and query rows as column and row tokens.

    With require_kernel, report kernel failures without disabling future attempts.
    """
    if type(mixed) is not bool:
        raise ValueError(f"mixed must be a bool, got {mixed!r}")
    _check_inputs(X, y, flags, context_size, action, stored, sink, row_cap, group_factor)
    if summary is None:
        summary = {}
    summary[SummaryKey.STAGE] = Stage.CELL

    d = _dims(params)
    B, T, f = (int(s) for s in X.shape)
    S = context_size
    P, E = d.P, d.E
    replay = action is ChunkAction.REPLAY
    labelled = 0 if replay else S
    device = X.device

    with torch.no_grad():
        # Residual buffer
        _test(budget, summary, _RESIDUAL_BYTES * B * (T + d.Nc) * (f + d.Nr) * E, Guard.CELL_RESIDUAL)
        Z = torch.empty((B, d.Nc + T, d.Nr + f, E), dtype=torch.float32, device=device)
        Z[:, : d.Nc, : d.Nr, :].zero_()
        Z[:, : d.Nc, d.Nr :, :].copy_(params.column_tokens.view(1, d.Nc, 1, E).expand(B, d.Nc, f, E))
        Z[:, d.Nc :, : d.Nr, :].copy_(params.row_tokens.view(1, 1, d.Nr, E).expand(B, T, d.Nr, E))

        # Label embeddings and group column table
        _test(budget, summary, _LABEL_COEFF * B * labelled * E + _GROUP_TABLE_COEFF * f, Guard.CELL_LABELS)
        groups = _group_columns(f, P)
        column_table = torch.tensor(groups, dtype=torch.int32, device=device)
        cells = _CellWriter(
            params, d, X, Z, y if not replay else None, S, labelled, mixed, column_table,
            require_kernel=require_kernel,
        )

        if replay:
            assert stored is not None
            cat_flags = stored.flags
        else:
            cat_flags = flags
        assert cat_flags is not None

        # Group tile
        c_group = max(_c_stat(B, P, S), _c_cell(B, 1, P, E))
        limit = work_tile_limit(device) if work_tile_bytes is None else int(work_tile_bytes)
        scaled = limit if group_factor == 1 else math.floor(limit * group_factor)
        nominal = max(scaled // c_group, 1)
        asked = balanced_count(f, nominal)
        Gt = _fit(budget, summary, asked, c_group, Guard.CELL_GROUP_TILE)

        K = min(_KNOT_CAP, S) if not replay else int(stored.ranks.shape[-1])  # type: ignore[union-attr]
        row_limit = min(T, row_cap) if row_cap > 0 else T
        for g0 in range(0, f, Gt):
            w = min(Gt, f - g0)
            if not replay:
                # Statistics of the tile
                _test(budget, summary, _c_stat(B * w, P, S), Guard.CELL_STATISTICS)
                means, ranks = _tile_statistics(X, S, groups, g0, w, K)
                if action is ChunkAction.BUILD:
                    assert sink is not None
                    sink.store_cell_tile(g0, cat_flags, means, ranks)
                planes = ranks.view(3, B, w, P, K)
                stats = _TileStats(means.view(B, w, P), planes[0], planes[1], planes[2])
                del means, ranks, planes
            else:
                assert stored is not None
                stats = _TileStats(
                    stored.means[:, g0 : g0 + w, 0, :],
                    stored.ranks[:, 0, g0 : g0 + w],
                    stored.ranks[:, 1, g0 : g0 + w],
                    stored.ranks[:, 2, g0 : g0 + w],
                )

            # Row tile of this group tile
            Rt = _fit(budget, summary, row_limit, _c_cell(B * w, 1, P, E), Guard.CELL_ROW_TILE)
            cells.begin_tile(g0, w, cat_flags, stats)
            del stats
            for r0 in range(0, T, Rt):
                t = min(Rt, T - r0)
                # Cells of the row tile
                _test(budget, summary, _c_cell(B * w, t, P, E), Guard.CELL_ROWS)
                cells.write(r0, t)
            cells.end_tile()
    return TokenState(Z, d.Nc, d.Nr)
