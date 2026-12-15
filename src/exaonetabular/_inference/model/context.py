"""In-context stage and output head."""

from __future__ import annotations

import enum
import re
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import torch
import torch.nn.functional as F

from exaonetabular._inference.common import (
    BASIS_DEVICE_EXECUTION,
    PEAK_MODEL_STRICT,
    BudgetLike,
    Counters,
    Guard,
    HardwareFacts,
    LayerId,
    LayerKind,
    RecordSink,
    Stage,
    Summary,
    SummaryKey,
    TransferBuffers,
    UnitBatchState,
    stage_label,
)
from exaonetabular._inference.model.attention import StoredEntry, strict_kernel
from exaonetabular._inference.model.params import ContextParameters
from exaonetabular._inference.planning.budget import Requirement, ResourceError, context_budget
from exaonetabular._inference.planning.peak import block_peak_for, min_query_projection

__all__ = [
    "ContextPass",
    "enter_stage",
    "full_pass",
    "output_head",
    "replay_block",
]

#: The sub-batch size provider: receives the row tensor, returns ``L``.
SubBatchProvider = Callable[[torch.Tensor], int]

_EPS_WIDE = 2.0**-23
_LABEL_COEFF = 20
_HEAD_OUTPUT_COEFF = 4
_HEAD_ROW_COEFF = 16
_HEAD_WIDTH_FACTOR = 3

_OutOfMemory: type[BaseException] = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
_FAILURES = (ResourceError, _OutOfMemory)

_REQUEST_SIZE = re.compile(
    r"tried\s+to\s+allocate\s*([0-9][0-9,]*(?:\.[0-9]*)?|\.[0-9]+)\s+(bytes|byte|kib|mib|gib|tib)",
    re.IGNORECASE,
)
_UNIT_POWER = {"byte": 0, "bytes": 0, "kib": 1, "mib": 2, "gib": 3, "tib": 4}


@dataclass(kw_only=True)
class ContextPass:
    """Mutable state for the context stage of a forward pass."""

    budget: BudgetLike | None
    unit_batch: UnitBatchState | None
    #: Select the sub-batch size from the projected rows.
    provider: SubBatchProvider
    #: record sink, present exactly on a build pass
    sink: RecordSink | None = None
    buffers: TransferBuffers | None = None
    summary: Summary | None = None
    #: ``False``: the high-precision setting
    mixed: bool = True
    hardware: HardwareFacts | None = None

    #: ``L`` of this pass; ``None`` until :func:`enter_stage` has completed
    sub_batch: int | None = None
    anchored: BudgetLike | None = None


# summary helpers


def _summary_of(ctx: ContextPass) -> Summary:
    summary = ctx.summary
    return {} if summary is None else summary


def _sub_mapping(summary: Summary, key: str) -> MutableMapping[str, Any]:
    sub = summary.get(key)
    if sub is None:
        sub = {}
        summary[key] = sub
    return sub


def _count(summary: Summary, name: str, amount: int = 1) -> None:
    counters = _sub_mapping(summary, SummaryKey.COUNTERS)
    counters[name] = counters.get(name, 0) + amount


def _raise_tile(summary: Summary, name: str, value: int) -> None:
    tiles = _sub_mapping(summary, SummaryKey.LARGEST_TILES)
    previous = tiles.get(name)
    if previous is None or value > previous:
        tiles[name] = value


class _KernelTally:
    """Count completed attention kernel calls in the request summary."""

    __slots__ = ("_summary",)

    def __init__(self, summary: Summary) -> None:
        self._summary = summary

    def increment(self) -> None:
        _count(self._summary, Counters.STRICT_KERNEL_CALLS)


def _plain(value: Any) -> Any:
    """Extract the underlying value from an enum or another object with a value attribute."""
    return value.value if isinstance(value, enum.Enum) else getattr(value, "value", value)


def _check_consistent(ctx: ContextPass, sub_batch: int) -> None:
    record = ctx.unit_batch
    ref = record.first_sub_batch if record.first_sub_batch is not None else record.sub_batch
    if sub_batch != ref or record.sub_batch != ref:
        raise AssertionError(
            f"inconsistent sub-batch size: pass {sub_batch}, first {record.first_sub_batch}, "
            f"agreed {record.sub_batch}"
        )


def _pass_sub_batch(ctx: ContextPass) -> int:
    value = ctx.sub_batch
    if type(value) is not int or value < 1:
        raise ValueError(f"the pass has no valid sub-batch size (got {value!r}); call enter_stage first")
    return value


def _ordinary_guard(ctx: ContextPass, summary: Summary, guard: str, amount: int) -> None:
    summary[SummaryKey.GUARD] = guard
    summary[SummaryKey.REQUIRED_BYTES] = amount
    budget = ctx.budget
    if budget is not None:
        context_budget(budget, guard).guard(Requirement(amount), guard)


def _attention_guard(
    ctx: ContextPass,
    summary: Summary,
    guard: str,
    amount: int,
    minimum: Callable[[], int],
) -> None:
    summary[SummaryKey.GUARD] = guard
    summary[SummaryKey.REQUIRED_BYTES] = amount
    budget = ctx.budget
    if budget is None:
        return
    anchored = ctx.anchored
    if anchored is None:
        budget.guard(Requirement(amount), guard)
        return
    reading = anchored.read()
    if anchored.fits(Requirement(amount), reading):
        return
    lower = minimum()
    required, available, basis = anchored.fallback(lower, amount, reading)
    summary[SummaryKey.REQUIRED_BYTES] = required
    summary[SummaryKey.AVAILABLE_BYTES] = available
    summary[SummaryKey.ATTENTION_UPPER_BYTES] = amount
    summary[SummaryKey.ATTENTION_MINIMUM_BYTES] = lower
    summary[SummaryKey.BASIS] = _plain(basis)
    if required > available:
        raise ResourceError(guard, required, 0, available, available)
    _count(summary, Counters.ANCHORED_RECHECKS)


def _stated_request(error: BaseException) -> tuple[str, int, bool] | None:
    match = _REQUEST_SIZE.search(str(error))
    if match is None:
        return None
    amount, unit = match.group(1), match.group(2)
    size = Fraction(amount.replace(",", "")) * (1024 ** _UNIT_POWER[unit.lower()])
    return f"{amount} {unit}", int(size), unit.lower() in ("byte", "bytes")


def _write_request(summary: Summary, stated: tuple[str, int, bool]) -> None:
    summary[SummaryKey.REQUEST_SIZE_TEXT] = stated[0]
    summary[SummaryKey.REQUEST_SIZE_BYTES] = stated[1]
    summary[SummaryKey.REQUEST_SIZE_IN_BYTES] = stated[2]
    summary[SummaryKey.REQUIRED_BYTES] = stated[1]


def _evaluation_failed(
    params: ContextParameters,
    ctx: ContextPass,
    summary: Summary,
    error: BaseException,
    index: int,
    batch: int,
    rows: int,
    context_rows: int,
    direct: bool,
) -> None:
    """Record a block evaluation failure in the request summary."""
    peak = block_peak_for(params, index, batch, rows, context_rows, direct, hardware=ctx.hardware)
    summary[SummaryKey.PEAK_MODEL] = PEAK_MODEL_STRICT
    summary[SummaryKey.LIMITING_PHASE] = int(peak.limiting_phase)
    summary[SummaryKey.WORKSPACE_BYTES] = peak.kernel_workspace_bytes
    summary[SummaryKey.REQUIRED_BYTES] = peak.peak_bytes
    summary[SummaryKey.ATTENTION_UPPER_BYTES] = peak.peak_bytes
    summary[SummaryKey.ATTENTION_MINIMUM_BYTES] = min_query_projection(params, index, rows)
    if isinstance(error, _OutOfMemory):
        summary[SummaryKey.BASIS] = BASIS_DEVICE_EXECUTION
        stated = _stated_request(error)
        if stated is not None:
            _write_request(summary, stated)


# numeric helpers


def _norm(x: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """Apply RMS normalization in single precision."""
    if x.dtype != torch.float32:
        x = x.float()
    return F.rms_norm(x, (x.shape[-1],), weight=gain, eps=_EPS_WIDE)


def _gelu_(x: torch.Tensor) -> torch.Tensor:
    """Apply exact GELU in place when PyTorch supports it."""
    inplace = getattr(torch.ops.aten, "gelu_", None)
    if inplace is not None:
        return inplace(x)
    return F.gelu(x)


def _head_scores(params: ContextParameters, x: torch.Tensor, mixed: bool) -> torch.Tensor:
    """Score the rows in the configured computation dtype."""
    z = _norm(x, params.final_gain)
    if mixed:
        half = torch.float16
        hidden = F.linear(_norm(z, params.head_gain).to(half), params.head_hidden_in.to(half))
        hidden = _gelu_(hidden)
        z.add_(F.linear(hidden, params.head_hidden_out.to(half)))
        del hidden
        return F.linear(z.to(half), params.head_output_weight.to(half), params.head_output_bias.to(half))
    hidden = _gelu_(F.linear(_norm(z, params.head_gain), params.head_hidden_in))
    z.add_(F.linear(hidden, params.head_hidden_out))
    del hidden
    return F.linear(z, params.head_output_weight, params.head_output_bias)


def _computation_dtype(ctx: ContextPass) -> torch.dtype:
    return torch.float16 if ctx.mixed else torch.float32


def _block_scope(ctx: ContextPass, summary: Summary, sub_batch: int) -> Any:
    """Configure the attention backend and failure reporting for this block."""
    return strict_kernel(
        sink=summary,
        counter=_KernelTally(summary),
        sub_batch=sub_batch,
        high_precision=not ctx.mixed,
    )


def _autocast(ctx: ContextPass, device: torch.device) -> Any:
    """Select the autocast mode for the current context pass."""
    if ctx.mixed:
        return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=True)
    return torch.autocast(device_type=device.type, enabled=False)


# stage entry


def enter_stage(params: ContextParameters, rows: torch.Tensor, ctx: ContextPass) -> int:
    """Select and record the sub-batch size for context attention."""
    summary = _summary_of(ctx)
    summary[SummaryKey.STAGE] = Stage.CONTEXT_ENTRY
    ctx.sub_batch = None
    ctx.anchored = None
    sink, buffers = ctx.sink, ctx.buffers
    if sink is not None and buffers is not None:
        buffers.note_record_sizes(sink.records)
    value = ctx.provider(rows)
    if type(value) is not int or value < 1:
        raise ValueError(f"the sub-batch size provider returned {value!r}, not an integer >= 1")
    record = ctx.unit_batch
    if record is None:
        raise ValueError("stage entry needs a unit-batch record")
    ctx.sub_batch = value
    if record.first_sub_batch is None:
        record.first_sub_batch = value
    _check_consistent(ctx, value)
    budget = ctx.budget
    if budget is not None and record.reference_total is not None:
        ctx.anchored = budget.grant(record.reference_total)
    return value


# full pass


def _compute_entry(
    ctx: ContextPass,
    block: Any,
    context: torch.Tensor,
    batch: int,
    context_rows: int,
) -> tuple[StoredEntry, bool]:
    """Return the projected context and whether it occupies a transfer buffer."""
    dtype = _computation_dtype(ctx)
    buffers = ctx.buffers
    with _autocast(ctx, context.device):
        if buffers is not None and buffers.has_buffers:
            heads = block.heads
            shape = (batch, context_rows, heads, block.width // heads)
            keys, values = buffers.next_destinations(shape, dtype)
            block.project_context(context, key_out=keys, value_out=values)
            return StoredEntry(keys, values), True
        keys, values = block.project_context(context)
    if keys.dtype != dtype or not keys.is_contiguous():
        keys = keys.to(dtype).contiguous()
    if values.dtype != dtype or not values.is_contiguous():
        values = values.to(dtype).contiguous()
    return StoredEntry(keys, values), False


def _sub_batches(
    params: ContextParameters,
    ctx: ContextPass,
    summary: Summary,
    index: int,
    block: Any,
    span: torch.Tensor,
    entry: StoredEntry,
    sub_batch: int,
    context_rows: int,
) -> None:
    """Update consecutive tiles of rows against cached keys and values."""
    count = span.shape[1]
    batch = span.shape[0]
    with _block_scope(ctx, summary, sub_batch), _autocast(ctx, span.device):
        for start in range(0, count, sub_batch):
            stop = min(start + sub_batch, count)
            piece = span[:, start:stop]
            _check_consistent(ctx, sub_batch)
            try:
                block.evaluate(piece, entry, out=piece)
            except _FAILURES as error:
                _evaluation_failed(
                    params, ctx, summary, error, index, batch, stop - start, context_rows, False
                )
                raise


def _sub_batch_guard(
    params: ContextParameters,
    ctx: ContextPass,
    summary: Summary,
    index: int,
    batch: int,
    count: int,
    context_rows: int,
    sub_batch: int,
) -> None:
    rows = min(sub_batch, count)
    peak = block_peak_for(params, index, batch, rows, context_rows, False, hardware=ctx.hardware)
    _attention_guard(
        ctx,
        summary,
        Guard.CONTEXT_SUB_BATCH,
        peak.peak_bytes,
        lambda: min_query_projection(params, index, rows),
    )
    _raise_tile(summary, Guard.CONTEXT_SUB_BATCH, rows)


def _direct(
    params: ContextParameters,
    ctx: ContextPass,
    summary: Summary,
    index: int,
    block: Any,
    span: torch.Tensor,
    context: torch.Tensor,
    sub_batch: int,
) -> None:
    batch, count = span.shape[0], span.shape[1]
    context_rows = context.shape[1]
    peak = block_peak_for(params, index, batch, count, context_rows, True, hardware=ctx.hardware)
    _attention_guard(
        ctx,
        summary,
        Guard.CONTEXT_DIRECT,
        peak.peak_bytes,
        lambda: min_query_projection(params, index, count),
    )
    _check_consistent(ctx, sub_batch)
    with _block_scope(ctx, summary, sub_batch), _autocast(ctx, span.device):
        try:
            block.evaluate(span, context, out=span)
        except _FAILURES as error:
            _evaluation_failed(params, ctx, summary, error, index, batch, count, context_rows, True)
            raise
    _raise_tile(summary, Guard.CONTEXT_SUB_BATCH, count)


def full_pass(
    params: ContextParameters,
    rows: torch.Tensor,
    labels: torch.Tensor,
    ctx: ContextPass,
) -> torch.Tensor:
    """Embed context labels, run the context blocks, and score the queries."""
    summary = _summary_of(ctx)
    sub_batch = _pass_sub_batch(ctx)
    if rows.dim() != 3 or labels.dim() != 2 or labels.shape[0] != rows.shape[0]:
        raise ValueError(
            f"rows must be (B, S + Q, W) and labels (B, S); got {tuple(rows.shape)} and {tuple(labels.shape)}"
        )
    batch, total, width = rows.shape
    context_rows = labels.shape[1]
    if not 1 <= context_rows < total:
        raise ValueError(f"need 1 <= S < S + Q, got S = {context_rows} for {total} rows")
    blocks = params.blocks
    last = len(blocks) - 1
    sink = ctx.sink
    device = rows.device

    summary[SummaryKey.STAGE] = Stage.CONTEXT_LABEL
    _ordinary_guard(ctx, summary, Guard.CONTEXT_LABEL, _LABEL_COEFF * batch * context_rows * width)
    with _autocast(ctx, device):
        if params.label_weight.shape[1] == 1:
            targets = labels.to(device=device, dtype=torch.float32).unsqueeze(-1)
            embedded = torch.addcmul(params.label_bias, targets, params.label_weight[:, 0])
        else:
            table = (params.label_weight.t() + params.label_bias).to(rows.dtype)
            embedded = F.embedding(labels.to(device=device, dtype=torch.long), table)
            del table
        rows[:, :context_rows].add_(embedded)
        del embedded

    context = rows[:, :context_rows]
    for index, block in enumerate(blocks):
        summary[SummaryKey.STAGE] = stage_label(Stage.CONTEXT, index)
        _check_consistent(ctx, sub_batch)
        span = rows if index < last else rows[:, context_rows:]
        count = span.shape[1]
        if sink is None and count <= sub_batch:
            _direct(params, ctx, summary, index, block, span, context, sub_batch)
            continue

        projection = block_peak_for(params, index, batch, 1, context_rows, False, hardware=ctx.hardware)
        _ordinary_guard(ctx, summary, Guard.CONTEXT_PROJECTION, projection.projection_peak_bytes)
        entry, in_buffer = _compute_entry(ctx, block, context, batch, context_rows)
        _count(summary, Counters.KV_PROJECTIONS, batch)
        if sink is not None:
            token = sink.store_layer(LayerId(LayerKind.CONTEXT, index), entry)
            if in_buffer:
                ctx.buffers.note_copy(token)  # type: ignore[union-attr]
        _check_consistent(ctx, sub_batch)
        _sub_batch_guard(params, ctx, summary, index, batch, count, context_rows, sub_batch)
        _sub_batches(params, ctx, summary, index, block, span, entry, sub_batch, context_rows)
        del entry

    return _head(params, rows[:, context_rows:], ctx, summary)


# replay of one block


def replay_block(
    params: ContextParameters,
    index: int,
    rows: torch.Tensor,
    entry: StoredEntry,
    ctx: ContextPass,
) -> torch.Tensor:
    """Update query rows using the cached state of one context block."""
    summary = _summary_of(ctx)
    sub_batch = _pass_sub_batch(ctx)
    block = params.blocks[index]
    batch, count = rows.shape[0], rows.shape[1]
    context_rows = entry[0].shape[-3]
    summary[SummaryKey.STAGE] = stage_label(Stage.CONTEXT, index)
    _check_consistent(ctx, sub_batch)
    _sub_batch_guard(params, ctx, summary, index, batch, count, context_rows, sub_batch)
    if not isinstance(entry, StoredEntry):
        entry = StoredEntry(entry[0], entry[1])
    _sub_batches(params, ctx, summary, index, block, rows, entry, sub_batch, context_rows)
    return rows


# output head


def _head(
    params: ContextParameters,
    rows: torch.Tensor,
    ctx: ContextPass,
    summary: Summary,
) -> torch.Tensor:
    summary[SummaryKey.STAGE] = Stage.HEAD
    batch, count, width = rows.shape
    outputs = params.head_output_weight.shape[0]
    per_row = _HEAD_ROW_COEFF * batch * (_HEAD_WIDTH_FACTOR * width + outputs)
    budget = ctx.budget
    if budget is None or budget.fits(Requirement(per_row * count), budget.read()):
        with _autocast(ctx, rows.device):
            return _head_scores(params, rows, ctx.mixed)
    _ordinary_guard(ctx, summary, Guard.HEAD_OUTPUT, _HEAD_OUTPUT_COEFF * batch * count * outputs)
    scores = torch.empty((batch, count, outputs), dtype=_computation_dtype(ctx), device=rows.device)
    summary[SummaryKey.GUARD] = Guard.HEAD_PIECE
    summary[SummaryKey.REQUIRED_BYTES] = per_row
    piece = budget.count(count, lambda m: Requirement(per_row * m), Guard.HEAD_PIECE)
    _raise_tile(summary, Guard.HEAD_PIECE, piece)
    with _autocast(ctx, rows.device):
        for start in range(0, count, piece):
            stop = min(start + piece, count)
            scores[:, start:stop] = _head_scores(params, rows[:, start:stop], ctx.mixed)
    return scores


def output_head(params: ContextParameters, rows: torch.Tensor, ctx: ContextPass) -> torch.Tensor:
    """Score query rows as class logits or regression quantiles."""
    return _head(params, rows, ctx, _summary_of(ctx))
