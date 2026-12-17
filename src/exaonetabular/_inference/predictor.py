"""Fit a tabular context and evaluate query batches within the device budget."""

from __future__ import annotations

import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
import torch

import exaonetabular._inference.assemble as _assemble
import exaonetabular._inference.checkpoint as _checkpoint
import exaonetabular._inference.data.codes as _codes
import exaonetabular._inference.data.pipeline as _pipeline
import exaonetabular._inference.data.regression as _regression
import exaonetabular._inference.data.sampling as _sampling
import exaonetabular._inference.data.table as _table
import exaonetabular._inference.model.records as _records
import exaonetabular._inference.model.runner as _runner
import exaonetabular._inference.planning.budget as _budget
import exaonetabular._inference.planning.plan as _plan
import exaonetabular._inference.planning.preprocessing as _prep
import exaonetabular._inference.planning.request_req as _req
import exaonetabular._inference.planning.stage_req as _stage_req
import exaonetabular._inference.planning.tile as _tile
import exaonetabular._inference.timing as _timing
import exaonetabular._inference.wiring as _wiring
from exaonetabular._inference.checkpoint import HostWeights, WeightBundle
from exaonetabular._inference.common import (
    ChunkAction,
    Guard,
    PrecisionConfig,
    ReuseMode,
    SummaryKey,
    UnitBatchState,
)
from exaonetabular._inference.device import resolve_device
from exaonetabular._inference.planning.intsearch import CLASS_CAPACITY

__all__ = [
    "DEFAULT_GROUPS",
    "DEFAULT_MEMBERS",
    "FitSummaryKey",
    "Predictor",
    "PredictorConfig",
    "WidthForSeed",
    "guarded_bundle",
]

DEFAULT_MEMBERS: int = 32
DEFAULT_GROUPS: int = 2
#: Version of the exported fitted state.
STATE_FORMAT: int = 2

_SEED_LIMIT = 2**63

WidthForSeed = Callable[[int], int]
# Context size, member width, code words, planning providers and a width lookup by group seed.
_GroupPlan = Callable[
    [int, int, int, _plan.PlannerProviders, WidthForSeed],
    tuple[_plan.ReuseDecision, tuple[int, ...]],
]


class FitSummaryKey:
    """Field names of the fit summary."""

    #: ``ReuseMode.value``
    REUSE_MODE = "reuse_mode"
    LABELLED_ROWS = "labelled_rows"
    CONTEXT_SIZE = "context_size"
    MEMBERS = "members"
    MEMBER_OPTIONS = "member_options"
    WIDTH = "width"
    CODE_WORDS = "code_words"
    COLUMNS_PER_BATCH = "columns_per_batch"
    MEMBERS_PER_BATCH = "members_per_batch"
    PAYLOAD_UPPER_BOUND = "payload_upper_bound"
    HOST_CACHE_REQUIREMENT = "host_cache_requirement"
    HOST_FREE = "host_free"


def _check_integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


@dataclass(frozen=True, kw_only=True)
class PredictorConfig:
    """Configure ensemble size, context caching, precision and resource limits."""

    #: model seed, ``0 <= seed < 2**63``
    seed: int = 0
    #: Upper bound when adapting a kept context, otherwise the exact member count.
    members: int = DEFAULT_MEMBERS
    adaptive_ensemble: bool = False
    keep_context: bool = True
    high_precision: bool = False
    max_vram_bytes: int | None = None
    column_cap: int | None = None
    options: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        """Check the seed range, ensemble size, optional column cap and boolean flags."""
        seed = _check_integer("seed", self.seed)
        if not 0 <= seed < _SEED_LIMIT:
            raise ValueError(f"seed must lie in [0, 2**63), got {self.seed!r}")
        if _check_integer("members", self.members) < 1:
            raise ValueError(f"members must be at least 1, got {self.members!r}")
        if self.column_cap is not None and _check_integer("column_cap", self.column_cap) < 1:
            raise ValueError("column_cap must be positive")
        if not isinstance(self.keep_context, bool):
            raise ValueError("keep_context must be a bool")
        if not isinstance(self.adaptive_ensemble, bool):
            raise ValueError("adaptive_ensemble must be a bool")
        if type(self.high_precision) is not bool:
            raise ValueError(f"high_precision must be a bool, got {self.high_precision!r}")

    @property
    def cap(self) -> int:
        return _pipeline.COLUMN_CAP if self.column_cap is None else int(self.column_cap)

    @property
    def precision(self) -> PrecisionConfig:
        return PrecisionConfig.for_option(self.high_precision)


def _release_device_cache() -> None:
    """Release unused blocks from the CUDA caching allocator."""
    torch.cuda.empty_cache()


def _region(name: str) -> Any:
    return _timing.region(name)


def _as_frame(features: Any) -> pd.DataFrame:
    """A data frame over the caller's table with positional column identities."""
    frame = pd.DataFrame(features)
    if frame.ndim != 2:  # pragma: no cover - pandas always yields 2 dimensions
        raise ValueError("the feature table must be two-dimensional")
    frame = frame.copy(deep=False)
    frame.columns = pd.RangeIndex(frame.shape[1])
    frame.index = pd.RangeIndex(frame.shape[0])
    return frame


class _Member:
    """A fitted member plus host data derived once for the step loop."""

    __slots__ = ("classes", "features", "flags", "labels", "order", "table")

    def __init__(self, view: Any, table: torch.Tensor | None, fit_classes: np.ndarray) -> None:
        features = view.features
        if features.dtype != torch.float32:
            features = features.to(torch.float32)
        self.features: torch.Tensor = features.contiguous()
        label_dtype = torch.float32 if view.labels.is_floating_point() else torch.int64
        self.labels: torch.Tensor = view.labels.to(label_dtype).contiguous()
        self.flags: torch.Tensor = view.categorical.to(torch.bool).contiguous()
        self.classes: np.ndarray = np.asarray(view.classes)
        self.table: torch.Tensor | None = table
        self.order: np.ndarray = (
            pd.Index(fit_classes).get_indexer(pd.Index(self.classes)).astype(np.int64)
        )


class _Fitted:
    """The fitted state of a predictor and derived lookups."""

    __slots__ = (
        "category_state",
        "classes",
        "code_words",
        "columns",
        "context_size",
        "digests",
        "flags",
        "generator_state",
        "members",
        "orders",
        "pipeline",
        "providers",
        "records",
        "target_transforms",
        "views",
        "width",
    )

    def __init__(
        self,
        *,
        context_size: int,
        classes: np.ndarray,
        flags: np.ndarray,
        category_state: Any,
        pipeline: Any,
        cap: int,
        views: Sequence[Any],
        digests: Sequence[str],
        tables: Sequence[torch.Tensor | None],
        target_transforms: Sequence[_regression.TargetTransform] = (),
    ) -> None:
        self.context_size = int(context_size)
        self.classes = classes
        self.columns = int(flags.shape[0])
        self.flags = flags
        self.category_state = category_state
        self.pipeline = pipeline
        self.views = list(views)
        self.digests = tuple(digests)
        self.target_transforms = tuple(target_transforms)
        # Fit and restore share one layout, fixed by preprocessing and the label vocabulary.
        self.width = pipeline.member_width
        self.code_words = _codes.num_code_words(len(classes))
        if pipeline.members != len(self.views) or not 1 <= self.width <= cap:
            raise ValueError(f"invalid pipeline layout for {len(self.views)} members with width {self.width}")
        expected_shape = (self.context_size, self.width)
        expected_table = (self.code_words, len(classes)) if self.code_words > 1 else None
        self.members = []
        for i, (view, table) in enumerate(zip(self.views, tables, strict=True)):
            if view.features.shape != expected_shape or view.categorical.shape != (self.width,):
                raise ValueError(
                    f"member view {i} must have shape {expected_shape} and {self.width} categorical flags"
                )
            table_shape = None if table is None else tuple(table.shape)
            if table_shape != expected_table:
                raise ValueError(f"member {i} has code table shape {table_shape}, expected {expected_table}")
            self.members.append(_Member(view, table, classes))
        orders = [m.order for m in self.members]
        if len({len(o) for o in orders}) == 1:
            self.orders: Any = np.stack(orders)
        else:
            self.orders = orders
        self.records: dict[tuple[int, int], _records.ContextRecord] = {}
        self.generator_state: torch.Tensor | None = None
        self.providers: Any = None

    def validate_records(self) -> None:
        """Validate coverage of all forward units."""
        members = len(self.members)
        if len(self.records) != members * self.code_words or any(
            not (0 <= i < members and 0 <= k < self.code_words) for i, k in self.records
        ):
            raise ValueError("expected exactly one context record per member and code word")


def _diagnostic_note(
    context_size: int,
    units: Sequence[tuple[int, int]],
    summary: Mapping[str, Any],
) -> str:
    unit_text = ", ".join(f"({i}, {c})" for i, c in units)
    entry = summary.get(SummaryKey.CHUNK_ENTRY)
    lines = [
        "EXAONETabular prediction failed",
        f"  context size S: {context_size}",
        f"  forward units (member, code word): [{unit_text}]",
    ]
    if isinstance(entry, (list, tuple)) and len(entry) == 4:
        lines.append("  chunk {}: rows [{}, {}), action {}".format(*entry))
    lines.append(f"  request summary: {dict(summary)!r}")
    return "\n".join(lines)


class _Loop:
    """Build context records during fit or run one prediction request."""

    __slots__ = (
        "budget",
        "build",
        "category_state",
        "chunk_sizes",
        "chunks",
        "classes",
        "device",
        "fitted",
        "frame",
        "members",
        "outputs",
        "owner",
        "pending",
        "query_rows",
        "results",
        "settings",
        "staged",
    )

    def __init__(self, owner: Predictor, fitted: _Fitted, frame: pd.DataFrame | None) -> None:
        self.owner = owner
        self.fitted = fitted
        self.frame = frame
        self.build = frame is None
        self.budget = owner._live_budget()
        self.device = owner._device
        self.members = fitted.members
        self.classes = int(len(fitted.classes))
        self.settings: dict[ChunkAction, Any] = {}
        #: chunk j -> M host query-row tensors (None once the member is complete)
        self.query_rows: dict[int, list[torch.Tensor | None]] = {}
        #: (chunk j, member i) -> [host scores (T, q_j, C), staged count]
        self.staged: dict[tuple[int, int], list[Any]] = {}
        #: chunk j -> host (M, q_j, K) member results
        self.results: dict[int, torch.Tensor] = {}
        #: chunk j -> number of members still without a result
        self.pending: dict[int, int] = {}
        self.outputs: list[np.ndarray | None] = []
        self.chunks: list[tuple[int, int]] = []
        self.chunk_sizes: list[int] = []

    def plan(self, rows: int, row_cap: int) -> tuple[int, int, int, list[list[tuple[int, int]]]]:
        fitted = self.fitted
        providers = fitted.providers
        plan = _plan.plan_request(
            rows=rows,
            row_cap=row_cap,
            context_size=fitted.context_size,
            columns=fitted.columns,
            members=len(self.members),
            width=fitted.width,
            code_words=fitted.code_words,
            has_records=bool(fitted.records),
            fitting=self.build,
            budget=(self.budget.with_margin(256 << 20) if self.build else self.budget),
            providers=providers,
        )
        chunk_rows = int(plan.chunk_rows)
        members_per_batch = int(plan.members_per_batch)
        words_per_batch = int(plan.code_words_per_batch)
        self.chunks = [(int(start), int(stop)) for start, stop in _plan.split_chunks(rows, chunk_rows)]
        self.chunk_sizes = [stop - start for start, stop in self.chunks]
        self.outputs = [None] * len(self.chunks)
        batches = _plan.enumerate_unit_batches(
            members_per_batch, words_per_batch, len(self.members), fitted.code_words
        )
        return chunk_rows, members_per_batch, words_per_batch, batches

    def settings_for(self, action: ChunkAction, chunk_rows: int) -> Any:
        settings = self.settings.get(action)
        if settings is None:
            settings = self.settings[action] = _plan.pass_settings_for(action, chunk_rows)
        return settings

    def run(self, chunk_rows: int, batches: list[list[tuple[int, int]]]) -> None:
        # Each batch visits every chunk. Keep each member's host inputs until
        # its last code word has been decoded, even across batch boundaries.
        for units in batches:
            self.run_batch(chunk_rows, units)

    def run_batch(self, chunk_rows: int, units: list[tuple[int, int]]) -> None:
        owner = self.owner
        fitted = self.fitted
        budget = self.budget
        device = self.device
        build = self.build
        context_size = fitted.context_size
        chunks = self.chunks
        chunk_count = len(chunks)
        member_ids = [u[0] for u in units]
        word_ids = [u[1] for u in units]
        count = len(units)
        width = fitted.width

        batch_records = [fitted.records[u] for u in units] if not build and fitted.records else None
        state = UnitBatchState()
        holder: Any = _records.TransferBufferSet()
        reader: Any = None
        summary: dict[str, Any] = owner._request_summary
        try:
            for j, (start, stop) in enumerate(chunks):
                _release_device_cache()
                rows = stop - start
                if not build and j not in self.query_rows:
                    self.transform(j, start, stop)
                action = _plan.chunk_action(
                    batch_records is not None, fitting=build, chunks=chunk_count
                )
                summary = {
                    SummaryKey.MEMBERS: list(member_ids),
                    SummaryKey.CODE_WORDS: list(word_ids),
                    SummaryKey.CHUNK: j,
                    SummaryKey.CHUNK_ENTRY: [j, start, stop, action.value],
                }
                owner._request_summary = summary
                if batch_records is not None and reader is None:
                    reader = _records.RecordReader(
                        batch_records,
                        device,
                        buffers=holder.buffers if holder.has_buffers else None,
                    )
                chunk_record = _tile.ChunkRecord()
                tile_source = self.tile_source(
                    state, chunk_record, summary, holder, count, j, start, stop, action
                )
                settings = self.settings_for(action, chunk_rows)
                query_rows = None if build else self.query_rows[j]
                if action is ChunkAction.REPLAY:
                    with _region("predict.inputs"):
                        x = self.query_inputs(member_ids, query_rows, rows, width)
                    with _region("predict.pass"), owner._autocast():
                        scores = owner._runner.run_replay(
                            x,
                            batch_records,
                            unit_keys=units,
                            settings=settings,
                            budget=budget,
                            tile_source=tile_source,
                            unit_batch=state,
                            reader_buffers=reader.buffers,
                            summary=summary,
                        )
                    del x
                else:
                    pass_rows = 1 if build else rows
                    with _region("predict.inputs"):
                        budget.for_execution().guard(
                            _req.pass_inputs_requirement(context_size, pass_rows, width, count),
                            Guard.PASS_INPUTS,
                        )
                        x, labels, flags = self.full_inputs(units, query_rows, pass_rows, width)
                    with _region("predict.pass"), owner._autocast():
                        result = owner._runner.run_full(
                            x,
                            labels,
                            flags,
                            unit_keys=units,
                            settings=settings,
                            budget=budget,
                            tile_source=tile_source,
                            unit_batch=state,
                            build=action is ChunkAction.BUILD,
                            summary=summary,
                            buffers=holder,
                        )
                    del x, labels, flags
                    scores = result.scores
                    if action is ChunkAction.BUILD:
                        built = list(result.records or ())
                        if len(built) != count:
                            raise RuntimeError(
                                f"the build pass returned {len(built)} records for {count} forward units"
                            )
                        if build:
                            fitted.records.update(zip(units, built, strict=True))
                        else:
                            batch_records = built
                    del result
                if not build:
                    self.stage(j, start, rows, units, scores)
                del scores
        except Exception as error:
            error.add_note(_diagnostic_note(context_size, units, owner._request_summary))
            raise
        finally:
            # Wait for outstanding copies before releasing the batch transfer buffers.
            if reader is not None:
                reader.finish()
            reader = None
            holder = None
            batch_records = None

    def tile_source(
        self,
        state: UnitBatchState,
        chunk_record: Any,
        summary: dict[str, Any],
        holder: Any,
        units: int,
        chunk: int,
        start: int,
        stop: int,
        action: ChunkAction,
    ) -> Callable[[torch.Tensor], int]:
        owner = self.owner
        budget = self.budget
        context_size = self.fitted.context_size
        chunk_sizes = self.chunk_sizes

        def select(projected: torch.Tensor) -> int:
            return _tile.decide_sub_batch(
                model=owner._bundle,
                budget=budget,
                state=state,
                chunk=chunk_record,
                summary=summary,
                holder=holder,
                context_size=context_size,
                units=units,
                projected_rows=int(projected.shape[1]),
                row_width=int(projected.shape[-1]),
                chunk_sizes=chunk_sizes,
                chunk_index=chunk,
                row_range=(start, stop),
                action=action,
            )

        return select

    def transform(self, chunk: int, start: int, stop: int) -> None:
        fitted = self.fitted
        frame = self.frame
        assert frame is not None
        self.budget.for_execution().guard(
            _req.query_transform_requirement(stop - start, int(frame.shape[1]), len(self.members)),
            Guard.QUERY_TRANSFORM,
        )
        with torch.autocast(device_type=self.device.type, enabled=False):
            with _region("predict.encode"):
                encoded = _table.encode_query(
                    frame.iloc[start:stop], fitted.flags, fitted.category_state, self.device
                )
            with _region("predict.transform"):
                outputs = fitted.pipeline.transform(encoded)
                del encoded
                rows: list[torch.Tensor | None] = [t.to("cpu", torch.float32) for t in outputs]
                del outputs
        self.query_rows[chunk] = rows
        self.pending[chunk] = len(self.members)

    def full_inputs(
        self,
        units: list[tuple[int, int]],
        query_rows: list[torch.Tensor | None] | None,
        rows: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        members = self.members
        device = self.device
        context_size = self.fitted.context_size
        count = len(units)
        x = torch.empty((count, context_size + rows, width), dtype=torch.float32, device=device)
        label_dtype = torch.float32 if self.owner.is_regression else torch.int64
        labels = torch.empty((count, context_size), dtype=label_dtype)
        flags = torch.empty((count, width), dtype=torch.bool)
        first: dict[int, int] = {}
        sources: list[int] = []
        targets: list[int] = []
        for k, (i, c) in enumerate(units):
            member = members[i]
            if member.table is None:
                labels[k].copy_(member.labels)
            else:
                torch.index_select(member.table[c], 0, member.labels, out=labels[k])
            flags[k].copy_(member.flags)
            k0 = first.get(i)
            if k0 is not None:
                sources.append(k0)
                targets.append(k)
                continue
            first[i] = k
            x[k, :context_size].copy_(member.features)
            if query_rows is None:
                x[k, context_size].copy_(x[k, 0])
            else:
                x[k, context_size:].copy_(query_rows[i])  # type: ignore[arg-type]
        if targets:
            x[targets] = x[sources]
        return x, labels.to(device), flags.to(device)

    def query_inputs(
        self,
        member_ids: list[int],
        query_rows: list[torch.Tensor | None] | None,
        rows: int,
        width: int,
    ) -> torch.Tensor:
        assert query_rows is not None
        x = torch.empty((len(member_ids), rows, width), dtype=torch.float32, device=self.device)
        first: dict[int, int] = {}
        sources: list[int] = []
        targets: list[int] = []
        for k, i in enumerate(member_ids):
            k0 = first.get(i)
            if k0 is not None:
                sources.append(k0)
                targets.append(k)
                continue
            first[i] = k
            x[k].copy_(query_rows[i])  # type: ignore[arg-type]
        if targets:
            x[targets] = x[sources]
        return x

    def stage(
        self,
        chunk: int,
        start: int,
        rows: int,
        units: list[tuple[int, int]],
        scores: torch.Tensor,
    ) -> None:
        members = self.members
        classes = self.classes
        host = scores.to("cpu")
        results = self.results.get(chunk)
        if results is None:
            channels = _regression.QUANTILES if self.owner.is_regression else classes
            results = self.results[chunk] = torch.empty((len(members), rows, channels), dtype=torch.float32)
        staged = self.staged
        words = self.fitted.code_words
        for k, (i, c) in enumerate(units):
            member = members[i]
            if member.table is None:
                results[i].copy_(host[k] if self.owner.is_regression else host[k, :, :classes])
                self.complete_member(chunk, i)
                continue
            key = (chunk, i)
            entry = staged.get(key)
            if entry is None:
                entry = staged[key] = [torch.empty((words,) + tuple(host.shape[1:]), dtype=host.dtype), 0]
            entry[0][c].copy_(host[k])
            entry[1] += 1
            if entry[1] == words:
                del staged[key]
                with _region("predict.decode"):
                    self.decode(member, entry[0], rows, results[i])
                entry = None
                self.complete_member(chunk, i)
        del host
        if self.pending[chunk] == 0:
            self.complete_chunk(chunk, start, rows)

    def complete_member(self, chunk: int, member: int) -> None:
        self.query_rows[chunk][member] = None
        self.pending[chunk] -= 1

    def decode(self, member: _Member, staged: torch.Tensor, rows: int, out: torch.Tensor) -> None:
        """Code-word decoding of one member on the device in row tiles."""
        budget = self.budget
        words = self.fitted.code_words
        classes = self.classes
        tile = budget.count(
            rows, lambda t: _req.decode_requirement(t, words, classes, rows), Guard.DECODE_TILE_SIZE
        )
        tile = int(tile)
        if tile < 1:
            raise _budget.ResourceError(Guard.DECODE_TILE_SIZE)
        device = self.device
        table = member.table
        assert table is not None
        prepared = _codes.prepare_table(table.to(device))
        result = torch.empty((rows, classes), dtype=torch.float32, device=device)
        for begin in range(0, rows, tile):
            end = min(begin + tile, rows)
            budget.for_execution().guard(
                _req.decode_requirement(end - begin, words, classes), Guard.DECODE_TILE
            )
            gathered = staged[:, begin:end].to(device)
            result[begin:end] = _codes.decode(gathered, prepared)
            del gathered
        out.copy_(result)
        del result, prepared

    def complete_chunk(self, chunk: int, start: int, rows: int) -> None:
        """Finish collecting the predictions for one query chunk."""
        members = len(self.members)
        if not self.owner.is_regression:
            self.budget.for_execution().guard(
                _req.output_requirement(rows, self.classes, members), Guard.CHUNK_RESULT
            )
        results = self.results.pop(chunk)
        del self.query_rows[chunk]
        with _region("predict.assemble"):
            if self.owner.is_regression:
                output = _assemble.assemble_regression(results, self.fitted.target_transforms, start)
            else:
                on_device = results.to(self.device)
                del results
                output = _assemble.assemble(on_device, self.fitted.orders, self.classes, first_row=start)
                del on_device
        self.outputs[chunk] = output

    def joined(self) -> np.ndarray:
        if any(chunk is None for chunk in self.outputs):  # pragma: no cover
            raise RuntimeError("a query chunk was not completed")
        outputs = cast(list[np.ndarray], self.outputs)
        if len(outputs) == 1:
            out = outputs[0]
        else:
            out = np.concatenate(outputs, axis=0)
        if not self.owner.is_regression and out.dtype != np.float32:
            out = out.astype(np.float32)
        return out


def guarded_bundle(
    weights: HostWeights,
    device: torch.device,
    precision: PrecisionConfig,
    budget: _budget.MemoryBudget,
) -> WeightBundle:
    """Apply the model-load guard before building shareable device weights."""
    _req.guard_model_load(budget, weights)
    return _checkpoint.build_bundle(weights, device, precision)


class Predictor:
    """Fit and run one ensemble using a shared set of model weights."""

    __slots__ = (
        "_budget_object",
        "_bundle",
        "_config",
        "_device",
        "_fit_summary",
        "_fitted",
        "_is_regression",
        "_request_summary",
        "_runner",
    )

    def __init__(
        self,
        weights: HostWeights | WeightBundle,
        device: torch.device | str,
        config: PredictorConfig | None = None,
    ) -> None:
        """Construct an unfitted predictor."""
        config = PredictorConfig() if config is None else config
        if not isinstance(config, PredictorConfig):
            raise ValueError(f"config must be a PredictorConfig, got {type(config).__name__}")
        self._config = config
        self._device = resolve_device(device)
        self._budget_object: _budget.MemoryBudget | None = None
        self._fitted: _Fitted | None = None
        self._fit_summary: dict[str, Any] = {}
        self._request_summary: dict[str, Any] = {}
        precision = config.precision
        if self._is_bundle(weights):
            bundle_device = torch.device(weights.device)  # type: ignore[union-attr]
            if bundle_device != self._device:
                raise ValueError(f"the shared weight bundle is on {bundle_device}, not on {self._device}")
            _checkpoint.attach(weights, self._device, precision)  # type: ignore[arg-type]
            bundle = weights
        else:
            bundle = guarded_bundle(weights, self._device, precision, self._live_budget())  # type: ignore[arg-type]
        self._bundle = bundle
        description = getattr(bundle, "description", None)
        capacity = getattr(description, "class_capacity", None)
        self._is_regression = (
            capacity == 0 if capacity is not None
            else getattr(bundle.dims, "class_capacity", CLASS_CAPACITY) == _regression.QUANTILES
        )
        self._runner = _runner.PassRunner(bundle)

    # -- construction helpers ------------------------------------------------------------
    @staticmethod
    def _is_bundle(weights: object) -> bool:
        if isinstance(weights, WeightBundle):
            return True
        if isinstance(weights, HostWeights):
            return False
        return hasattr(weights, "dims") and hasattr(weights, "device") and not hasattr(weights, "tensors")

    def _live_budget(self) -> _budget.MemoryBudget:
        """The predictor's memory budget, created on first need."""
        if self._budget_object is None:
            self._budget_object = _budget.device_budget(
                self._device, cap_override=self._config.max_vram_bytes, release=True
            )
        return self._budget_object

    def _autocast(self) -> Any:
        """Mixed precision of a pass: on with half precision officially, off otherwise."""
        return torch.autocast(
            device_type=self._device.type, dtype=torch.float16, enabled=not self._config.high_precision
        )

    def _providers(self, columns: int, classes: int, fitted: _Fitted | None) -> Any:
        bundle = self._bundle
        extra: dict[str, Any] = {}
        if fitted is not None and fitted.records:
            extra = {
                "context_size": fitted.context_size,
                "width": fitted.width,
                "code_words": fitted.code_words,
                "buffer_bytes": self._buffer_bytes_for(fitted),
            }
        if self.is_regression:
            extra["regression"] = True
        return _wiring.standard_providers(
            bundle,
            columns=columns,
            members=int(self._config.members) if fitted is None else len(fitted.members),
            classes=classes,
            **extra,
        )

    @staticmethod
    def _buffer_bytes_for(fitted: _Fitted) -> Callable[[int, Sequence[int]], int]:
        """Buffer byte count of the replay requirement."""
        records = fitted.records

        def buffer_bytes(word: int, members: Sequence[int]) -> int:
            group = [records[e, word] for e in members]
            return int(_stage_req.replay_workspace(group))

        return buffer_bytes

    # -- state reset --------------------------------------------------------------------
    def _reset_state(self) -> None:
        self._request_summary = {}
        self._fitted = None
        self._fit_summary = {}
        _release_device_cache()

    def reset(self) -> None:
        """Drop the fitted state and empty the request summary."""
        self._reset_state()

    # -- fit ------------------------------------------------------------------------------
    def fit(self, features: Any, labels: Any, categorical: Any) -> Predictor:
        """Fit preprocessing and select the context rows for each ensemble member."""
        with _region("predictor.fit"), torch.no_grad():
            self._fit(features, labels, categorical)
        return self

    def _fit(
        self,
        features: Any,
        labels: Any,
        categorical: Any,
        *,
        group_plan: _GroupPlan | None = None,
    ) -> None:
        frame = _as_frame(features)
        n, w = int(frame.shape[0]), int(frame.shape[1])
        if n == 0 or w == 0:
            raise ValueError(f"fit needs at least one row and one column, got {n} x {w}")
        label_array = np.asarray(labels)
        if label_array.shape != (n,):
            raise ValueError(f"labels must have shape ({n},), got {label_array.shape}")
        if pd.isna(label_array).any():
            raise ValueError("targets contain missing values")
        flag_array = np.asarray(categorical)
        if flag_array.shape != (w,):
            raise ValueError(f"categorical flags must have shape ({w},), got {flag_array.shape}")
        if flag_array.dtype != np.bool_:
            if flag_array.dtype.kind not in "biu" or not np.isin(flag_array, (0, 1)).all():
                raise ValueError("categorical flags must be booleans")
            flag_array = flag_array.astype(np.bool_)
        else:
            flag_array = flag_array.copy()
        if self.is_regression:
            label_array = _regression.real_targets(label_array)
            classes = np.empty(0, dtype=np.int64)
        else:
            classes, label_codes = np.unique(label_array, return_inverse=True)
            label_codes = label_codes.reshape(-1).astype(np.int64)
        class_count = int(classes.shape[0])
        code_words = _codes.num_code_words(class_count)
        self._reset_state()
        config = self._config
        members = int(config.members)
        adaptive = config.adaptive_ensemble and config.keep_context
        seed = int(config.seed)
        summary = self._fit_summary = {
            FitSummaryKey.REUSE_MODE: ReuseMode.UNDECIDED.value,
            FitSummaryKey.LABELLED_ROWS: n,
        }
        device = self._device
        budget = self._live_budget()
        providers = self._providers(w, class_count, None)
        with _region("fit.plan"):
            snapshot = _plan.take_snapshot(budget, providers)
            host_free = providers.host_free()
            context_size = _plan.plan_context_size(rows=n, classes=class_count)
        frozen = snapshot.budget

        def select(count: int, pool_seed: int = seed) -> _sampling.Selection:
            if self.is_regression:
                return _sampling.select_regression_rows(n, context_size, count, pool_seed)
            return _sampling.select_context_rows(label_codes, context_size, count, pool_seed)

        def prepare(
            source: pd.DataFrame, rows: np.ndarray | None,
        ) -> tuple[_pipeline.PreparedPool, tuple[float, float] | None]:
            pool_frame = source if rows is None else source.iloc[rows]
            pool_labels = label_array if rows is None else label_array[rows]
            table = _table.encode_fit(pool_frame, flag_array, device)
            if self.is_regression:
                scale, target = _regression.standardize_pool(pool_labels, device)
            else:
                scale, target = None, _table.encode_labels(pool_labels, device)
            del pool_frame, pool_labels
            return _pipeline.prepare_pool(table, target, cap=config.cap), scale

        def decide(width: int) -> _plan.ReuseDecision:
            return _plan.decide_reuse_mode(
                keep_context=config.keep_context,
                adaptive_ensemble=adaptive,
                context_size=context_size,
                members=members,
                width=width,
                code_words=code_words,
                providers=providers,
            )

        with _region("fit.select"):
            # The shared pool is independent of the member count.
            selection = select(1 if adaptive and n > context_size else members)
        pool_rows = selection.pool_rows
        pool_size = n if pool_rows is None else int(len(pool_rows))
        prep_plan = _prep.plan_preprocessing(frozen, pool_size, w, int(flag_array.sum()), members)
        # Fit preprocessing once on the shared pool.
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        with torch.autocast(device_type=device.type, enabled=False):
            with _region("fit.encode"):
                prepared, target_scale = prepare(frame, pool_rows)
            with _region("fit.plan"):
                options = config.options
                if group_plan is None:
                    decision = decide(prepared.member_width) if adaptive else None
                else:
                    pool_width = prepared.member_width

                    def width_for_seed(other_seed: int, source: pd.DataFrame = frame) -> int:
                        if pool_size == n:
                            return pool_width
                        # A single draw identifies the pool for each remaining group.
                        pool, _ = prepare(source, select(1, other_seed).pool_rows)
                        return pool.member_width

                    decision, options = group_plan(
                        context_size, pool_width, code_words, providers, width_for_seed
                    )
                    del width_for_seed
                if decision is not None:
                    members = decision.members
                _plan.guard_context_fit(
                    rows=n, pool_size=pool_size, context_size=context_size, columns=w,
                    width=prepared.member_width, members=members, snapshot=snapshot,
                    host_free=host_free, providers=providers,
                )
            with _region("fit.select"):
                # Vectorized sampling depends on the member count. Reuse the original seed.
                if selection.members != members:
                    selection = select(members)
                digests = _sampling.member_digests(selection)
                if self.is_regression:
                    signs = _regression.draw_signs(members, device, generator)
            with _region("fit.pipeline"):
                pipeline = _pipeline.PreprocessingPipeline()
                views = pipeline.fit(
                    prepared.table,
                    prepared.target,
                    members=members,
                    generator=generator,
                    cap=config.cap,
                    row_positions=selection.member_positions,
                    prepared=prepared,
                    columns_per_batch=prep_plan.columns_per_batch,
                    members_per_batch=min(members, prep_plan.members_per_batch),
                    options=options,
                )
        category_state = prepared.table.categories
        del frame, prepared
        views = list(views)
        if len(views) != members:
            raise RuntimeError(f"the pipeline returned {len(views)} member views for {members} members")
        if config.options == (_pipeline.ROBUST,):
            summary[FitSummaryKey.MEMBER_OPTIONS] = [view.option for view in views]
            if summary[FitSummaryKey.MEMBER_OPTIONS] != [_pipeline.ROBUST]:
                raise ValueError("Fast must fit exactly one Robust member")
        target_transforms = []
        if self.is_regression:
            assert target_scale is not None
            tables = [None] * members
            for i, (view, sign) in enumerate(zip(views, signs, strict=True)):
                views[i] = view._replace(labels=view.labels.mul_(sign))
                target_transforms.append(_regression.TargetTransform(*target_scale, sign))
        else:
            requirement = _req.code_table_requirement(class_count, CLASS_CAPACITY, members, context_size)
            frozen.guard(requirement, Guard.CODE_TABLE)
            with _region("fit.code_tables"):
                tables = self._code_tables(class_count, members, generator)
        fitted = _Fitted(
            cap=config.cap,
            context_size=context_size,
            classes=classes,
            flags=flag_array,
            category_state=category_state,
            pipeline=pipeline,
            views=views,
            digests=digests,
            tables=tables,
            target_transforms=target_transforms,
        )
        fitted.generator_state = generator.get_state()
        fitted.providers = providers if members == config.members else self._providers(w, class_count, fitted)
        if decision is None:
            with _region("fit.plan"):
                decision = decide(fitted.width)
        mode = decision.mode
        summary[FitSummaryKey.CONTEXT_SIZE] = context_size
        summary[FitSummaryKey.MEMBERS] = members
        summary[FitSummaryKey.WIDTH] = fitted.width
        summary[FitSummaryKey.CODE_WORDS] = fitted.code_words
        summary[FitSummaryKey.COLUMNS_PER_BATCH] = prep_plan.columns_per_batch
        summary[FitSummaryKey.MEMBERS_PER_BATCH] = min(members, prep_plan.members_per_batch)
        summary[FitSummaryKey.REUSE_MODE] = mode.value
        if config.keep_context:
            summary[FitSummaryKey.PAYLOAD_UPPER_BOUND] = decision.payload_upper_bound
            summary[FitSummaryKey.HOST_CACHE_REQUIREMENT] = decision.required_host_bytes
            summary[FitSummaryKey.HOST_FREE] = decision.host_free
        if mode is ReuseMode.KEPT:
            with _region("fit.build"):
                try:
                    loop = _Loop(self, fitted, None)
                    chunk_rows, _, _, batches = loop.plan(1, 1)
                    loop.run(chunk_rows, batches)
                    fitted.validate_records()
                    fitted.providers = self._providers(w, class_count, fitted)
                except BaseException:
                    fitted.records.clear()
                    raise
        self._fitted = fitted

    def _code_tables(
        self,
        classes: int,
        members: int,
        generator: torch.Generator,
    ) -> list[torch.Tensor | None]:
        if classes <= CLASS_CAPACITY:
            return [None] * members
        tables = []
        for _ in range(members):
            drawn = _codes.draw_table(classes, self._device, generator)
            tables.append(None if drawn is None else drawn.to("cpu", torch.int64).contiguous())
        return tables

    # -- predict ----------------------------------------------------------------------------
    def predict(self, features: Any, row_cap: int = 0) -> np.ndarray:
        """Predict class probabilities or one continuous estimate per row."""
        with _region("predictor.predict"), torch.no_grad():
            return self._predict(features, row_cap)

    def _predict(self, features: Any, row_cap: int) -> np.ndarray:
        fitted = self._fitted
        if fitted is None:
            raise RuntimeError("the predictor has no fitted members: call fit or import_state first")
        frame = _as_frame(features)
        rows = int(frame.shape[0])
        if isinstance(row_cap, bool) or not isinstance(row_cap, numbers.Integral):
            raise ValueError(f"row_cap must be an integer, got {row_cap!r}")
        row_cap = int(row_cap)
        if rows < 1 or row_cap < 0:
            raise ValueError(f"predict needs at least one row and a row cap >= 0, got {rows} rows, cap {row_cap}")
        if int(frame.shape[1]) != fitted.columns:
            raise ValueError(f"the query table has {frame.shape[1]} columns; fit had {fitted.columns}")
        loop = _Loop(self, fitted, frame)
        with _region("predict.plan"):
            chunk_rows, _, _, batches = loop.plan(rows, row_cap)
        loop.run(chunk_rows, batches)
        return loop.joined()

    # -- summaries and accessors -----------------------------------------------------------
    @property
    def fit_summary(self) -> Mapping[str, Any]:
        """Keys: :class:`FitSummaryKey`."""
        return self._fit_summary

    @property
    def request_summary(self) -> Mapping[str, Any]:
        """Keys: :class:`exaonetabular._inference.common.SummaryKey`."""
        return self._request_summary

    @property
    def is_fitted(self) -> bool:
        return self._fitted is not None

    def _require_fitted(self) -> _Fitted:
        fitted = self._fitted
        if fitted is None:
            raise RuntimeError("the predictor has no fitted state")
        return fitted

    @property
    def classes(self) -> np.ndarray:
        """The ``K`` distinct labels of fit in ascending order, in the value type of the labels."""
        return self._require_fitted().classes

    @property
    def is_regression(self) -> bool:
        return self._is_regression

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def members(self) -> int:
        """The fitted member count, or the configured bound before fitting."""
        return int(self._config.members) if self._fitted is None else len(self._fitted.members)

    @property
    def config(self) -> PredictorConfig:
        return self._config

    @property
    def bundle(self) -> WeightBundle:
        """The weight bundle in use."""
        return self._bundle

    @property
    def context_size(self) -> int:
        """``S`` of the fitted state."""
        return self._require_fitted().context_size

    @property
    def record_count(self) -> int:
        """Number of stored context records."""
        fitted = self._fitted
        return 0 if fitted is None else len(fitted.records)

    # Fitted state serialization
    def export_state(self) -> dict[str, Any]:
        """The fitted state as plain data."""
        fitted = self._require_fitted()
        views = []
        for view in fitted.views:
            views.append(
                {
                    "features": view.features,
                    "labels": view.labels,
                    "classes": view.classes,
                    "categorical": view.categorical,
                    "origins": [(int(o.column), o.role.value) for o in view.origins],
                    "option": int(view.option),
                }
            )
        state = {
            "format": STATE_FORMAT,
            "context_size": fitted.context_size,
            "classes": fitted.classes,
            "columns": list(range(fitted.columns)),
            "flags": fitted.flags,
            "category_state": fitted.category_state.state_dict(),
            "pipeline": fitted.pipeline.state_dict(),
            "views": views,
            "member_shapes": [(fitted.context_size, fitted.width)] * len(fitted.members),
            "digests": list(fitted.digests),
            "code_tables": [m.table for m in fitted.members],
            "records": {unit: record.state_dict() for unit, record in fitted.records.items()},
            "fit_summary": dict(self._fit_summary),
            "generator_state": fitted.generator_state,
        }
        if self.is_regression:
            state["target_transforms"] = [t.state_dict() for t in fitted.target_transforms]
        return state

    def import_state(self, state: Mapping[str, Any]) -> Predictor:
        """Restore a previously fitted state without refitting the model."""
        if not isinstance(state, Mapping):
            raise ValueError("the fitted state must be a mapping")
        if state.get("format") != STATE_FORMAT:
            raise ValueError(f"unsupported fitted-state format {state.get('format')!r}")
        config = self._config
        summary = dict(state["fit_summary"])
        members = _check_integer("members", summary.get(FitSummaryKey.MEMBERS))
        adaptive = config.adaptive_ensemble and config.keep_context
        if not (1 <= members <= config.members) or (not adaptive and members != config.members):
            raise ValueError(f"the fitted state has {members} members, but this predictor specifies {config.members}")
        raw_transforms = state.get("target_transforms")
        if (raw_transforms is not None) != self.is_regression:
            raise ValueError("the fitted state task differs from the checkpoint task")
        target_transforms = ()
        if raw_transforms is not None:
            if len(raw_transforms) != members:
                raise ValueError("the fitted state must carry one target transform per member")
            target_transforms = tuple(_regression.TargetTransform.from_state(s) for s in raw_transforms)
        raw_views = list(state["views"])
        if len(raw_views) != members:
            raise ValueError(f"the fitted state has {len(raw_views)} members; this predictor has {members}")
        fast = config.options == (_pipeline.ROBUST,)
        if fast and (members != 1 or summary.get(FitSummaryKey.MEMBER_OPTIONS) != [_pipeline.ROBUST]):
            raise ValueError("Fast requires one saved Robust member")
        if members == 1:
            # The single plane can encode either Identity or Robust. Check it against the view and config.
            option = _check_integer("option", raw_views[0].get("option"))
            pipeline = state["pipeline"]
            compact = pipeline.get("options") == 1 and pipeline.get("robust") is not None
            if (option == _pipeline.ROBUST) != fast or compact != fast:
                raise ValueError("saved Robust member options do not match the predictor and pipeline")
        context_size = int(state["context_size"])
        flags = np.asarray(state["flags"], dtype=np.bool_)
        classes = np.asarray(state["classes"])
        views = []
        for raw in raw_views:
            origins = tuple(
                _pipeline.ColumnOrigin(int(column), _pipeline.ColumnRole(role)) for column, role in raw["origins"]
            )
            views.append(
                _pipeline.MemberView(
                    features=raw["features"],
                    labels=raw["labels"],
                    classes=np.asarray(raw["classes"]),
                    categorical=raw["categorical"],
                    origins=origins,
                    option=int(raw["option"]),
                )
            )
        tables = [
            None if t is None else torch.as_tensor(t).to("cpu", torch.int64)
            for t in state["code_tables"]
        ]
        if len(tables) != members:
            raise ValueError("the fitted state has a code-table entry count other than M")
        if self.is_regression and (len(classes) or any(t is not None for t in tables)):
            raise ValueError("a regression fitted state cannot carry class labels or code tables")
        if self.is_regression and any(
            view.labels.shape != (context_size,) or not view.labels.is_floating_point()
            or not bool(torch.isfinite(view.labels).all())
            for view in views
        ):
            raise ValueError("a regression fitted state requires finite continuous member labels")
        fitted = _Fitted(
            cap=config.cap,
            context_size=context_size,
            classes=classes,
            flags=flags,
            category_state=_table.CategoryState.from_state(state["category_state"]),
            pipeline=_pipeline.PreprocessingPipeline.from_state(state["pipeline"], self._device),
            views=views,
            digests=state["digests"],
            tables=tables,
            target_transforms=target_transforms,
        )
        for unit, record_state in state["records"].items():
            if not isinstance(unit, tuple) or len(unit) != 2:
                raise ValueError("context record keys must be (member, code word) pairs")
            key = (_check_integer("member", unit[0]), _check_integer("code word", unit[1]))
            fitted.records[key] = _records.ContextRecord.from_state(record_state)
        if fitted.records:
            fitted.validate_records()
            for record in fitted.records.values():
                record.pin()
        fitted.generator_state = state.get("generator_state")
        fitted.providers = self._providers(fitted.columns, int(len(classes)), fitted)
        self._request_summary = {}
        self._fit_summary = summary
        self._fitted = fitted
        return self
