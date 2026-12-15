"""Run model stages and manage cached context records.

A direct pass processes context and query rows together. A build pass also
stores state for reuse. Replay processes query rows against stored state.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Hashable, Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from exaonetabular._inference import timing
from exaonetabular._inference.common import (
    BudgetLike,
    ChunkAction,
    Counters,
    FailureKey,
    Guard,
    HardwareFacts,
    LayerId,
    LayerKind,
    Stage,
    Summary,
    SummaryKey,
    TransferBuffers,
    UnitBatchState,
    stage_label,
)
from exaonetabular._inference.model import cells as _cells
from exaonetabular._inference.model import context as _context
from exaonetabular._inference.model import records as _records
from exaonetabular._inference.model import tokens as _tokens
from exaonetabular._inference.model.attention import StoredEntry
from exaonetabular._inference.model.params import PassModel
from exaonetabular._inference.model.records import ContextRecord
from exaonetabular._inference.planning import budget as _budget

if TYPE_CHECKING:  # pragma: no cover
    from exaonetabular._inference.planning.plan import PassSettings

__all__ = ["PassResult", "PassRunner", "TileSource"]

#: Tile-selection callback: receives the projected rows ``(B, rows, D)``, returns ``L``.
TileSource = Callable[[torch.Tensor], int]

_OUT_OF_MEMORY: type[BaseException] = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError

# Memory checks for context attention and its tile selection.
_ANCHORABLE_GUARDS = frozenset((Guard.CONTEXT_DIRECT, Guard.CONTEXT_SUB_BATCH))
_ATTENTION_GUARDS = frozenset((Guard.CONTEXT_DIRECT, Guard.CONTEXT_SUB_BATCH, Guard.CONTEXT_ENTRY))

_ATTENTION_ITEMS = (
    SummaryKey.ATTENTION_UPPER_BYTES,
    SummaryKey.ATTENTION_MINIMUM_BYTES,
    SummaryKey.REQUEST_SIZE_TEXT,
    SummaryKey.REQUEST_SIZE_BYTES,
    SummaryKey.REQUEST_SIZE_IN_BYTES,
    SummaryKey.BASIS,
)


_REQUEST_PHRASE = re.compile(r"tried to allocate", re.IGNORECASE)
_REQUEST_AMOUNT = re.compile(
    r"(?<![0-9A-Za-z.,])([0-9][0-9,]*(?:\.[0-9]+)?)[ \t]+(bytes|byte|kib|mib|gib|tib)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_UNIT_BYTES = {
    "byte": 1,
    "bytes": 1,
    "kib": 1 << 10,
    "mib": 1 << 20,
    "gib": 1 << 30,
    "tib": 1 << 40,
}


def _stated_size(message: str) -> tuple[str, int, bool] | None:
    """``(stated text, value in bytes, stated in bytes)`` of the requested size, or ``None``."""
    phrase = _REQUEST_PHRASE.search(message)
    if phrase is None:
        return None
    match = _REQUEST_AMOUNT.search(message, phrase.end())
    if match is None:
        return None
    amount, unit = match.group(1), match.group(2)
    try:
        value = Decimal(amount.replace(",", ""))
    except InvalidOperation:  # pragma: no cover - the pattern admits only decimal text
        return None
    multiple = _UNIT_BYTES[unit.lower()]
    return f"{amount} {unit}", int(value * multiple), multiple == 1


class PassResult(NamedTuple):
    """Prediction scores and any context records captured during a forward pass."""

    #: ``(B, q, C)`` on the device; half precision by default, single in high-precision mode
    scores: torch.Tensor
    #: build pass: the ``B`` context records in the order of the unit keys; else ``None``
    records: tuple[ContextRecord, ...] | None = None


def _bump(summary: Summary | None, key: str, amount: int) -> None:
    """Add ``amount`` to a counter of the request summary."""
    if summary is None or amount == 0:
        return
    counters = summary.get(SummaryKey.COUNTERS)
    if counters is None:
        counters = {}
        summary[SummaryKey.COUNTERS] = counters
    counters[key] = counters.get(key, 0) + amount


def _check_sub_batch(unit_batch: UnitBatchState, sub_batch: int | None) -> None:
    """Check that the sub-batch size matches the first selection for this batch."""
    first = unit_batch.first_sub_batch if unit_batch.first_sub_batch is not None else unit_batch.sub_batch
    if sub_batch != first or unit_batch.sub_batch != first:
        raise AssertionError(
            f"sub-batch size {sub_batch!r} is inconsistent with the unit-batch record "
            f"(first {unit_batch.first_sub_batch!r}, selected {unit_batch.sub_batch!r})"
        )


class _FixedSize:
    """Supply a fixed sub-batch size during replay."""

    __slots__ = ("size",)

    def __init__(self, size: int) -> None:
        self.size = size

    def __call__(self, rows: torch.Tensor) -> int:
        return self.size


def _next_layer(
    layers: Iterator[tuple[LayerId, tuple[torch.Tensor, ...]]],
    kind: LayerKind,
    index: int,
) -> tuple[torch.Tensor, ...]:
    """Check the next record layer against ``(kind, index)`` and return its fields."""
    try:
        identity, fields = next(layers)
    except StopIteration:
        raise ValueError(f"the records end before layer {kind.value} {index}") from None
    if identity[0] is not kind or identity[1] != index:
        raise ValueError(f"record layer {identity!r} delivered where {kind.value} {index} was expected")
    return fields


def _is_int(value: object) -> bool:
    return type(value) is int


class PassRunner:
    """Pass runner bound to one loaded model, its device and its precision setting."""

    __slots__ = (
        "_cell",
        "_column_layers",
        "_context",
        "_context_layers",
        "_device",
        "_hardware",
        "_high",
        "_mixed_cell",
        "_mixed_column",
        "_mixed_context",
        "_mixed_row",
        "_model",
        "_tokens",
        "_work_tile",
    )

    def __init__(
        self,
        model: PassModel,
        *,
        hardware: HardwareFacts | None = None,
        work_tile_bytes: int | None = None,
    ) -> None:
        """Bind a model with optional overrides for hardware facts and tile memory."""
        if hardware is not None and not isinstance(hardware, HardwareFacts):
            raise ValueError(f"hardware must be HardwareFacts or None, got {hardware!r}")
        if work_tile_bytes is not None and (not _is_int(work_tile_bytes) or work_tile_bytes < 1):
            raise ValueError(f"work_tile_bytes must be an int >= 1 or None, got {work_tile_bytes!r}")
        precision = model.precision
        self._model = model
        self._device = torch.device(model.device)
        self._high = bool(precision.is_high)
        self._mixed_cell = not self._high
        self._mixed_column = bool(precision.column)
        self._mixed_row = bool(precision.row)
        self._mixed_context = bool(precision.context)
        self._hardware = hardware
        self._work_tile = work_tile_bytes
        self._cell = model.cell
        self._tokens = model.tokens
        self._context = model.context
        self._column_layers = len(self._tokens.column_layers)
        self._context_layers = len(self._context.blocks)

    @property
    def model(self) -> PassModel:
        return self._model

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def high_precision(self) -> bool:
        return self._high

    def run_full(
        self,
        X: torch.Tensor,
        labels: torch.Tensor,
        flags: torch.Tensor,
        *,
        unit_keys: Sequence[Hashable],
        settings: PassSettings,
        budget: BudgetLike | None,
        tile_source: TileSource,
        unit_batch: UnitBatchState | None,
        build: bool = False,
        summary: Summary | None = None,
        buffers: TransferBuffers | None = None,
    ) -> PassResult:
        """Run a direct pass or build context records."""
        if type(build) is not bool:
            raise ValueError(f"build must be a bool, got {build!r}")
        if build and not settings.records_requested:
            raise ValueError("a build pass needs a plan record that requests context records")
        writer = None
        if build:
            writer = self._early_writer(X, labels, summary)
        try:
            self._validate_full(X, labels, flags, unit_keys, budget)
            scores = self._fresh_pass(
                X, labels, flags, settings, budget, tile_source, unit_batch, summary, buffers, writer
            )
        finally:
            if writer is not None:
                with timing.region("pass.finish"):
                    writer.finish()
        if writer is None:
            return PassResult(scores)
        return PassResult(scores, tuple(writer.records))

    def run_replay(
        self,
        X: torch.Tensor,
        records: Sequence[ContextRecord],
        *,
        unit_keys: Sequence[Hashable],
        settings: PassSettings,
        budget: BudgetLike | None,
        tile_source: TileSource | int,
        unit_batch: UnitBatchState | None = None,
        reader_buffers: Sequence[torch.Tensor] | None = None,
        summary: Summary | None = None,
    ) -> torch.Tensor:
        """Replay cached context to score queries of shape ``(B, q, G)`` as ``(B, q, C)``."""
        callback = callable(tile_source)
        if not callback and (not _is_int(tile_source) or tile_source < 1):
            raise ValueError(f"tile_source must be a callback or an int >= 1, got {tile_source!r}")
        if len(records) == 0:
            raise ValueError("a replay pass needs one record per forward unit")

        context_size = records[0].context_size
        units = X.shape[0]
        query = X.shape[1]
        if callback:
            provider = tile_source
            pass_batch = unit_batch
        else:
            # Keep a fixed replay tile size in a pass-local batch state.
            fixed = tile_source
            provider = _FixedSize(fixed)
            pass_batch = UnitBatchState(sub_batch=fixed, first_sub_batch=fixed)
        ctx = _context.ContextPass(
            budget=budget,
            unit_batch=pass_batch,
            provider=provider,
            sink=None,
            buffers=None,
            summary=summary,
            mixed=self._mixed_context,
            hardware=self._hardware,
        )
        reader = _records.RecordReader(records, self._device, buffers=reader_buffers)
        layers = reader.replay(summary=summary)
        try:
            with self._precision_region():
                fields = _next_layer(layers, LayerKind.CELL, 0)
                with timing.region("pass.cell"):
                    state = _cells.embed(
                        self._cell, X, None, None, context_size,
                        action=ChunkAction.REPLAY,
                        budget=budget,
                        mixed=self._mixed_cell,
                        summary=summary,
                        stored=_cells.CellStatistics(*fields),
                        sink=None,
                        work_tile_bytes=self._work_tile,
                        row_cap=settings.cell_rows_per_tile,
                        group_factor=settings.cell_group_factor,
                    )
                del fields
                _bump(summary, Counters.QUERY_ONLY_PASSES, 1)
                _bump(summary, Counters.CONTEXT_ROWS_REUSED, context_size * units)

                last = self._column_layers - 1
                for layer in range(self._column_layers):
                    fields = _next_layer(layers, LayerKind.COLUMN, layer)
                    with timing.region("pass.column"):
                        _tokens.column_step(
                            self._tokens, state, 0, layer,
                            mode=ChunkAction.REPLAY,
                            budget=budget,
                            mixed=self._mixed_column,
                            summary=summary,
                            stored=fields,
                            work_tile_bytes=self._work_tile,
                            gather_factor=settings.column_gather_factor,
                            spread_factor=settings.column_spread_factor,
                        )
                    del fields
                    self._row_step(state, layer, layer == last, settings, budget, summary)

                with timing.region("pass.row_projection"):
                    rows = _tokens.row_projection(
                        self._tokens, state, (0, query), budget=budget, mixed=self._mixed_row, summary=summary
                    )
                del state

            if callback:
                self._select_tile(rows, ctx)
            else:
                first_stage = stage_label(Stage.CONTEXT, 0) if self._context_layers else Stage.HEAD
                if unit_batch is not None:
                    # Attribute tile size validation failures to the first context block.
                    if summary is not None:
                        summary[SummaryKey.STAGE] = first_stage
                    _check_sub_batch(unit_batch, fixed)
                self._select_tile(rows, ctx)
                # Restore the stage marker after tile selection.
                if summary is not None:
                    summary[SummaryKey.STAGE] = first_stage
            rows = self._replay_context(rows, layers, ctx, summary, units)
            with timing.region("pass.head"):
                scores = _context.output_head(self._context, rows, ctx)
        except BaseException as error:
            if (
                not callback
                and summary is not None
                and summary.get(SummaryKey.STAGE) == Stage.CONTEXT_ENTRY
            ):
                summary[SummaryKey.STAGE] = stage_label(Stage.CONTEXT, 0) if self._context_layers else Stage.HEAD
            self._note_failure(error, ctx, summary, pass_batch, budget, callback)
            raise
        finally:
            with timing.region("pass.finish"):
                layers.close()
        return scores

    def _fresh_pass(
        self,
        X: torch.Tensor,
        labels: torch.Tensor,
        flags: torch.Tensor,
        settings: PassSettings,
        budget: BudgetLike | None,
        tile_source: TileSource,
        unit_batch: UnitBatchState | None,
        summary: Summary | None,
        buffers: TransferBuffers | None,
        writer: Any,
    ) -> torch.Tensor:
        """Run a direct pass and store context records if a writer is supplied."""
        total = X.shape[1]
        context_size = labels.shape[1]
        action = ChunkAction.DIRECT if writer is None else ChunkAction.BUILD
        ctx = _context.ContextPass(
            budget=budget,
            unit_batch=unit_batch,
            provider=tile_source,
            sink=writer,
            buffers=buffers,
            summary=summary,
            mixed=self._mixed_context,
            hardware=self._hardware,
        )
        try:
            with self._precision_region():
                with timing.region("pass.cell"):
                    state = _cells.embed(
                        self._cell, X, labels, flags, context_size,
                        action=action,
                        budget=budget,
                        mixed=self._mixed_cell,
                        summary=summary,
                        stored=None,
                        sink=writer,
                        work_tile_bytes=self._work_tile,
                        row_cap=settings.cell_rows_per_tile,
                        group_factor=settings.cell_group_factor,
                    )
                last = self._column_layers - 1
                for layer in range(self._column_layers):
                    with timing.region("pass.column"):
                        _tokens.column_step(
                            self._tokens, state, context_size, layer,
                            mode=action,
                            budget=budget,
                            mixed=self._mixed_column,
                            summary=summary,
                            sink=writer,
                            work_tile_bytes=self._work_tile,
                            gather_factor=settings.column_gather_factor,
                            spread_factor=settings.column_spread_factor,
                        )
                    self._row_step(state, layer, layer == last, settings, budget, summary)

                with timing.region("pass.row_projection"):
                    rows = _tokens.row_projection(
                        self._tokens, state, (0, total), budget=budget, mixed=self._mixed_row, summary=summary
                    )
                del state

            self._select_tile(rows, ctx)
            with timing.region("pass.context"):
                scores = _context.full_pass(self._context, rows, labels, ctx)
            return scores
        except BaseException as error:
            self._note_failure(error, ctx, summary, unit_batch, budget, True)
            raise

    def _row_step(
        self,
        state: Any,
        layer: int,
        final: bool,
        settings: PassSettings,
        budget: BudgetLike | None,
        summary: Summary | None,
    ) -> None:
        with timing.region("pass.row"):
            _tokens.row_step(
                self._tokens, state, layer,
                budget=budget,
                mixed=self._mixed_row,
                summary=summary,
                work_tile_bytes=self._work_tile,
                factor=settings.row_final_factor if final else settings.row_factor,
            )

    def _select_tile(self, rows: torch.Tensor, ctx: Any) -> int:
        with timing.region("pass.tile_selection"):
            return _context.enter_stage(self._context, rows, ctx)

    def _replay_context(
        self,
        rows: torch.Tensor,
        layers: Iterator[tuple[LayerId, tuple[torch.Tensor, ...]]],
        ctx: Any,
        summary: Summary | None,
        units: int,
    ) -> torch.Tensor:
        """Run the context layers using stored keys and values."""
        with timing.region("pass.context"):
            for index in range(self._context_layers):
                fields = _next_layer(layers, LayerKind.CONTEXT, index)
                rows = _context.replay_block(self._context, index, rows, StoredEntry(*fields), ctx)
                del fields
                _bump(summary, Counters.CONTEXT_LAYERS_FROM_RECORDS, units)
        return rows

    def _early_writer(self, X: Any, labels: Any, summary: Summary | None) -> Any:
        if not (isinstance(X, torch.Tensor) and isinstance(labels, torch.Tensor)):
            return None
        if X.dim() != 3 or labels.dim() != 2 or X.shape[0] < 1 or labels.shape[1] < 1:
            return None
        return _records.RecordWriter(X.shape[0], self._device, labels.shape[1], summary=summary)

    def _validate_full(
        self,
        X: Any,
        labels: Any,
        flags: Any,
        unit_keys: Sequence[Hashable],
        budget: BudgetLike | None,
    ) -> None:
        if torch.is_grad_enabled():
            raise RuntimeError("a forward pass must run with gradient tracking disabled")

        if not isinstance(X, torch.Tensor) or X.dim() != 3:
            raise ValueError("X must be a three-dimensional tensor (B, S + q, G)")
        units, total, groups = X.shape
        if units == 0:
            raise ValueError("the batch holds no forward unit (B = 0)")
        if groups == 0:
            raise ValueError("the batch holds no feature group (G = 0)")
        if not isinstance(flags, torch.Tensor) or flags.dtype != torch.bool:
            raise ValueError("the categorical flags must be a boolean tensor")
        if tuple(flags.shape) != (units, groups):
            raise ValueError(f"the categorical flags must have shape {(units, groups)}, got {tuple(flags.shape)}")
        if not isinstance(labels, torch.Tensor) or labels.dim() != 2:
            raise ValueError("the context labels must be a two-dimensional tensor (B, S)")
        if labels.shape[0] != units:
            raise ValueError(f"the context labels must have {units} rows, got {labels.shape[0]}")
        context_size = labels.shape[1]
        if context_size == 0:
            raise ValueError("the batch holds no context row (S = 0)")
        if total <= context_size:
            raise ValueError("the batch holds no query row")
        if len(unit_keys) != units:
            raise ValueError(f"expected {units} unit keys, got {len(unit_keys)}")
        if len(set(unit_keys)) != units:
            raise ValueError("the unit keys must be pairwise different")

        if budget is None and self._device.type != "cpu":
            raise ValueError("a forward pass on an accelerator device needs a memory budget")

    def _precision_region(self) -> AbstractContextManager[Any]:
        """Set the autocast mode for cell embedding, column and row blocks, and row projection."""
        if self._device.type != "cuda":
            return nullcontext()
        return torch.autocast("cuda", dtype=torch.float16, enabled=not self._high)

    def _note_failure(
        self,
        error: BaseException,
        ctx: Any,
        summary: Summary | None,
        unit_batch: UnitBatchState | None,
        budget: BudgetLike | None,
        callback: bool,
    ) -> None:
        if summary is None or not callback:
            return
        resource = isinstance(error, _budget.ResourceError)
        if not resource and not isinstance(error, _OUT_OF_MEMORY):
            return
        marker = summary.get(SummaryKey.STAGE)
        if not isinstance(marker, str) or not Stage.in_context_part(marker):
            return

        guard = summary.get(SummaryKey.GUARD)
        record: dict[str, Any] = {
            FailureKey.MEMBERS: summary.get(SummaryKey.MEMBERS),
            FailureKey.CODE_WORDS: summary.get(SummaryKey.CODE_WORDS),
            FailureKey.CHUNK: summary.get(SummaryKey.CHUNK),
            FailureKey.STAGE: marker,
            FailureKey.GUARD: guard,
            FailureKey.REQUIRED_BYTES: summary.get(SummaryKey.REQUIRED_BYTES),
            FailureKey.KIND: FailureKey.KIND_RESOURCE if resource else FailureKey.KIND_OUT_OF_MEMORY,
        }
        if not resource:
            stated = _stated_size(str(error))
            if stated is not None:
                text, size, in_bytes = stated
                for key, value in (
                    (SummaryKey.REQUEST_SIZE_TEXT, text),
                    (SummaryKey.REQUEST_SIZE_BYTES, size),
                    (SummaryKey.REQUEST_SIZE_IN_BYTES, in_bytes),
                ):
                    summary[key] = value
                    record[key] = value
                summary[SummaryKey.REQUIRED_BYTES] = size
                record[FailureKey.REQUIRED_BYTES] = size
        if guard in _ATTENTION_GUARDS:
            for key in _ATTENTION_ITEMS:
                if key in summary:
                    record[key] = summary[key]
        sub_batch = getattr(ctx, "sub_batch", None)
        record[FailureKey.SUB_BATCH] = sub_batch if sub_batch is not None else summary.get(SummaryKey.SUB_BATCH)

        refusal = summary.get(SummaryKey.REFUSAL) if guard == Guard.CONTEXT_ENTRY else None
        if refusal is not None:
            record.update(summary.get(SummaryKey.FAILURE, {}))
            record[FailureKey.AVAILABLE_BYTES] = refusal[SummaryKey.AVAILABLE_BYTES]
        elif budget is not None:
            try:
                self._note_memory(record, summary, ctx, guard, unit_batch, budget)
            except Exception:
                pass
        summary[SummaryKey.FAILURE] = record

    @staticmethod
    def _note_memory(
        record: dict[str, Any],
        summary: Summary,
        ctx: Any,
        guard: Any,
        unit_batch: UnitBatchState | None,
        budget: BudgetLike,
    ) -> None:
        """Read live memory only when tile selection did not report a refusal."""
        anchored = getattr(ctx, "anchored", None) if guard in _ANCHORABLE_GUARDS else None
        in_force = anchored if anchored is not None else _budget.context_budget(budget, guard)
        reading = in_force.read()
        lower = record.get(SummaryKey.ATTENTION_MINIMUM_BYTES)
        if anchored is not None and lower is not None:
            upper = record.get(SummaryKey.ATTENTION_UPPER_BYTES, record.get(FailureKey.REQUIRED_BYTES))
            available = int(anchored.fallback(int(lower), int(upper), reading)[1])
        else:
            available = int(in_force.usable(reading))
        anchor = unit_batch.reference_total if unit_batch is not None else None
        record[FailureKey.AVAILABLE_BYTES] = available
        record[FailureKey.FREE_BYTES] = int(reading.free)
        record[FailureKey.MARGIN_DRIFT] = anchored.credit(reading) if anchored is not None and anchor is not None else 0
        summary[SummaryKey.AVAILABLE_BYTES] = available
