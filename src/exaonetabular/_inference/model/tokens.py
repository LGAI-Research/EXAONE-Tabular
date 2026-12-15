"""Column stage and row stage."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from exaonetabular._inference.common import (
    BudgetLike,
    ChunkAction,
    Counters,
    Guard,
    LayerId,
    LayerKind,
    RecordSink,
    Stage,
    Summary,
    SummaryKey,
    TokenState,
    stage_label,
)
from exaonetabular._inference.model.attention import StoredEntry
from exaonetabular._inference.model.params import TokenParameters
from exaonetabular._inference.planning import budget as _budget

__all__ = ["column_step", "row_projection", "row_step"]

_C_LIN = 128
_C_ATT = 12
_C_HOLD = 8
_C_SC = 16
_C_PT = 32
_C_PO = 12
_C_HALF = 15
_C_SINGLE = 8
_N_MAX = 65535
#: single-precision machine epsilon (2 ** -23)
_EPS_N = float(torch.finfo(torch.float32).eps)


# requirements, limits and summary bookkeeping


def _per_item(lq: int, lk: int, width: int, heads: int) -> int:
    return _C_LIN * (lq + lk) * width + _C_ATT * lq * lk * heads


def _auto_limit(c_dev: int, lq: int, lk: int, mixed: bool, width: int) -> int:
    if mixed:
        denominator = _C_HALF * max(lq, lk) * 2 * width
    else:
        denominator = _C_SINGLE * max(lq, lk) * 4 * width
    return min(max(c_dev // denominator, 1), _N_MAX)


def _upper(items: int, auto: int, factor: float) -> int:
    limit = auto if factor == 1.0 else max(int(math.floor(auto * factor)), 1)
    return min(items, limit, _N_MAX)


def _tile_bytes(work_tile_bytes: int | None, device: torch.device) -> int:
    if work_tile_bytes is not None:
        return int(work_tile_bytes)
    return int(_budget.work_tile_limit(device))


def _test(budget: BudgetLike, summary: Summary | None, stage: str, nbytes: int) -> None:
    """Check the memory budget for one operation."""
    if summary is not None:
        summary[SummaryKey.GUARD] = stage
        summary[SummaryKey.REQUIRED_BYTES] = nbytes
    budget.for_execution().guard(_budget.Requirement(nbytes), stage)


def _select(
    budget: BudgetLike,
    summary: Summary | None,
    stage: str,
    upper: int,
    fixed: int,
    per: int,
) -> int:
    """Tile selection: largest feasible ``v <= upper`` for ``fixed + v * per``."""
    if summary is not None:
        summary[SummaryKey.GUARD] = stage
        summary[SummaryKey.REQUIRED_BYTES] = fixed + per
    requirement = _budget.Requirement
    tile = budget.count(upper, lambda m: requirement(fixed + m * per), stage)
    if summary is not None:
        tiles = summary.get(SummaryKey.LARGEST_TILES)
        if tiles is None:
            tiles = summary[SummaryKey.LARGEST_TILES] = {}
        if tile > tiles.get(stage, 0):
            tiles[stage] = tile
    return tile


def _precision_scope(device: torch.device, mixed: bool) -> torch.autocast:
    """Automatic casting to half precision when ``mixed``; explicitly off otherwise."""
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=mixed)


def _count_from_records(summary: Summary | None, batch: int) -> None:
    """``B`` forward-unit layers served from records."""
    if summary is None:
        return
    counters = summary.get(SummaryKey.COUNTERS)
    if counters is None:
        counters = summary[SummaryKey.COUNTERS] = {}
    key = Counters.COLUMN_LAYERS_FROM_RECORDS
    counters[key] = counters.get(key, 0) + batch


def _check_stored(
    stored: Sequence[torch.Tensor] | None,
    final: bool,
    batch: int,
    groups: int,
    vectors: int,
    width: int,
    dtype: torch.dtype,
) -> None:
    needed = 3 if final else 2
    if stored is None or len(stored) < needed:
        raise ValueError(
            f"stored column record layer needs {needed} fields, got "
            f"{None if stored is None else len(stored)}"
        )
    for index, field in enumerate(stored):
        if not isinstance(field, torch.Tensor):
            raise ValueError(f"stored field {index} is not a tensor")
        if field.dtype != dtype:
            raise ValueError(
                f"stored field {index} has number format {field.dtype}, the column stage "
                f"runs in {dtype}; a record is never converted"
            )
    for index in (0, 1):
        field = stored[index]
        if (
            field.dim() != 5
            or tuple(field.shape[:3]) != (batch, groups, vectors)
            or field.shape[3] * field.shape[4] != width
        ):
            raise ValueError(
                f"stored field {index} has shape {tuple(field.shape)}, expected "
                f"({batch}, {groups}, {vectors}, heads, {width} // heads)"
            )
    if final and tuple(stored[2].shape) != (batch, groups, width):
        raise ValueError(
            f"stored scale vector has shape {tuple(stored[2].shape)}, "
            f"expected ({batch}, {groups}, {width})"
        )


# column step


def column_step(
    params: TokenParameters,
    state: TokenState,
    context_size: int,
    layer: int,
    *,
    mode: ChunkAction,
    budget: BudgetLike,
    mixed: bool = True,
    summary: Summary | None = None,
    sink: RecordSink | None = None,
    stored: Sequence[torch.Tensor] | None = None,
    work_tile_bytes: int | None = None,
    gather_factor: float = 1.0,
    spread_factor: float = 1.0,
) -> None:
    """Update column tokens in place for one layer."""
    if summary is not None:
        summary[SummaryKey.STAGE] = stage_label(Stage.COLUMN, layer)

    buffer = state.buffer
    headers = state.column_extra
    row_tokens = state.row_tokens
    batch, length, extent, width = buffer.shape
    groups = extent - row_tokens
    column_layer = params.column_layers[layer]
    final = layer == len(params.column_layers) - 1
    vectors = column_layer.summary_vectors.shape[0]
    stage_dtype = torch.float16 if mixed else torch.float32

    replay = mode is ChunkAction.REPLAY
    build = mode is ChunkAction.BUILD
    if not (replay or build or mode is ChunkAction.DIRECT):
        raise ValueError(f"unknown column-step mode {mode!r}")
    if replay:
        _check_stored(stored, final, batch, groups, vectors, width, stage_dtype)
        _count_from_records(summary, batch)

    items = batch * groups
    c_dev = _tile_bytes(work_tile_bytes, buffer.device)
    # (B, G, H + n, W): column sequence of every (b, g), a view of the buffer
    columns = buffer[:, :, row_tokens:, :].transpose(1, 2)

    scope = _precision_scope(buffer.device, mixed)
    spread = column_layer.spread
    entry: StoredEntry | None = None
    if replay:
        assert stored is not None
        upper = _upper(items, _auto_limit(c_dev, length, vectors, mixed, width), spread_factor)
        per = _per_item(length, vectors, width, spread.heads)
        tile = _select(budget, summary, Guard.COLUMN_SPREAD, upper, 0, per)
        with scope:
            spread.evaluate(
                columns, StoredEntry(stored[0], stored[1]), tile_limit=tile, out=columns
            )
    else:
        prefix = headers + int(context_size)
        gather = column_layer.gather
        upper = _upper(items, _auto_limit(c_dev, vectors, prefix, mixed, width), gather_factor)
        fixed = _C_HOLD * batch * groups * vectors * width
        per = _per_item(vectors, prefix, width, gather.heads)
        tile = _select(budget, summary, Guard.COLUMN_GATHER, upper, fixed, per)
        with scope:
            queries_shared = column_layer.summary_vectors.expand(batch, groups, vectors, width)
            summary_result = gather.evaluate(
                queries_shared, columns[:, :, :prefix, :], tile_limit=tile
            )
        upper = _upper(items, _auto_limit(c_dev, length, vectors, mixed, width), spread_factor)
        per = _per_item(length, vectors, width, spread.heads)
        tile = _select(budget, summary, Guard.COLUMN_SPREAD, upper, 0, per)
        with scope:
            if build:
                _, entry = spread.evaluate(
                    columns, summary_result, tile_limit=tile, out=columns, want_entry=True
                )
            else:
                spread.evaluate(columns, summary_result, tile_limit=tile, out=columns)
        del summary_result

    scale: torch.Tensor | None = None
    if final:
        _test(budget, summary, Guard.COLUMN_SCALE, _C_SC * items * (headers + 1) * width)
        if replay:
            assert stored is not None
            scale = stored[2]
        else:
            header_vector = columns[:, :, :headers, :].reshape(batch, groups, headers * width)
            with scope:
                scale = torch.nn.functional.linear(
                    header_vector, params.scale_weight, params.scale_bias
                )
            del header_vector
        factor = scale.to(torch.float32) + 1.0
        columns[:, :, headers:, :].mul_(factor.unsqueeze(2))
        del factor

    if build:
        assert entry is not None
        keys = entry.key.reshape(batch, groups, *entry.key.shape[-3:])
        values = entry.value.reshape(batch, groups, *entry.value.shape[-3:])
        fields: tuple[torch.Tensor, ...] = (keys, values)
        if final:
            assert scale is not None
            fields = fields + (scale,)
        if sink is not None:
            sink.store_layer(LayerId(LayerKind.COLUMN, layer), fields)


# row step


def row_step(
    params: TokenParameters,
    state: TokenState,
    layer: int,
    *,
    budget: BudgetLike,
    mixed: bool = True,
    summary: Summary | None = None,
    work_tile_bytes: int | None = None,
    factor: float = 1.0,
) -> None:
    """Update row tokens in place for one layer."""
    if summary is not None:
        summary[SummaryKey.STAGE] = stage_label(Stage.ROW, layer)
    buffer = state.buffer
    headers = state.column_extra
    tokens = state.row_tokens
    batch, length, extent, width = buffer.shape
    rows = length - headers
    block = params.row_blocks[layer]
    final = layer == len(params.row_blocks) - 1
    c_dev = _tile_bytes(work_tile_bytes, buffer.device)
    query_len = tokens if final else extent
    stage = Guard.ROW_FINAL if final else Guard.ROW_BLOCK
    upper = _upper(batch * rows, _auto_limit(c_dev, query_len, extent, mixed, width), factor)
    tile = _select(
        budget, summary, stage, upper, 0, _per_item(query_len, extent, width, block.heads)
    )
    # (B, n, T + G, W): row sequence of every (b, r), a view of the buffer
    sequences = buffer[:, headers:, :, :]
    with _precision_scope(buffer.device, mixed):
        if final:
            summaries = sequences[:, :, :tokens, :]
            block.evaluate(summaries, sequences, tile_limit=tile, out=summaries)
        else:
            block.evaluate(sequences, None, tile_limit=tile, out=sequences)


# row projection


def _note_refusal(summary: Summary, nbytes: int, error: BaseException) -> None:
    """Record a memory budget failure during row projection."""
    attempt = summary.get(SummaryKey.ATTEMPT, 0)
    notes = summary.get(SummaryKey.ROW_PROJECTION_REFUSALS)
    if notes is None:
        notes = summary[SummaryKey.ROW_PROJECTION_REFUSALS] = {}
    message = str(error)
    note = notes.get(attempt)
    if note is None:
        notes[attempt] = {
            "count": 1,
            "first_bytes": nbytes,
            "first_message": message,
            "last_bytes": nbytes,
            "last_message": message,
        }
    else:
        note["count"] = note.get("count", 0) + 1
        note["last_bytes"] = nbytes
        note["last_message"] = message


def row_projection(
    params: TokenParameters,
    state: TokenState,
    rows: tuple[int, int],
    *,
    budget: BudgetLike,
    mixed: bool = True,
    summary: Summary | None = None,
) -> torch.Tensor:
    """Project a contiguous slice of row tokens to the context width."""
    del mixed
    if summary is not None:
        summary[SummaryKey.STAGE] = Stage.ROW_PROJECTION
    buffer = state.buffer
    headers = state.column_extra
    tokens = state.row_tokens
    batch, _, _, width = buffer.shape
    start, stop = int(rows[0]), int(rows[1])
    count = stop - start
    out_width = tokens * width
    nbytes = count * batch * (_C_PT * tokens * width + _C_PO * out_width)
    try:
        _test(budget, summary, Guard.ROW_PROJECTION, nbytes)
    except Exception as error:
        if summary is not None and (
            isinstance(error, _budget.ResourceError)
            or getattr(error, "stage", None) == Guard.ROW_PROJECTION
        ):
            _note_refusal(summary, nbytes, error)
        raise
    # (B, rows, T, W) row summary tokens of the range, a view of the buffer
    summaries = buffer[:, headers + start : headers + stop, :tokens, :]
    gain = params.row_gain.to(torch.float32)
    with torch.autocast(device_type=buffer.device.type, enabled=False):
        # rho * u / sqrt(mean(u^2) + eps_n), single precision, a new tensor
        result = torch.nn.functional.rms_norm(summaries, (width,), weight=gain, eps=_EPS_N)
    return result.reshape(batch, count, out_width)
