"""Shared types for inference state, precision and resource estimates.

This module has no runtime dependency on PyTorch.
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, runtime_checkable

if TYPE_CHECKING:  # pragma: no cover
    import torch

__all__ = [
    "AttentionSite",
    "BlockDescriptor",
    "BoundModel",
    "BudgetLike",
    "BASIS_DEVICE_EXECUTION",
    "ChunkAction",
    "Counter",
    "Counters",
    "FailureKey",
    "Guard",
    "HardwareFacts",
    "LayerId",
    "LayerKind",
    "ModelDescription",
    "PEAK_MODEL_STRICT",
    "PrecisionConfig",
    "RecordLike",
    "RecordSink",
    "REQUIREMENT_KIND_BUFFERS",
    "ReuseMode",
    "Stage",
    "StageDims",
    "Summary",
    "SummaryKey",
    "TokenState",
    "TransferBuffers",
    "UnitBatchState",
    "WeightSet",
    "stage_label",
]

#: A request summary / fit summary: a plain mutable mapping owned by the caller.
Summary = MutableMapping[str, Any]


class ChunkAction(enum.Enum):
    """Execution mode for a query chunk."""

    DIRECT = "direct"
    BUILD = "build"
    REPLAY = "replay"


class ReuseMode(enum.Enum):
    """Reuse mode of the fit summary."""

    UNDECIDED = "undecided"
    PER_REQUEST = "per request"
    KEPT = "kept in host memory"


class LayerKind(enum.Enum):
    """Kind of a record layer."""

    CELL = "cell"
    COLUMN = "column"
    CONTEXT = "context"


class LayerId(NamedTuple):
    """Layer identity: kind plus the 0-based block index (0 for the cell layer)."""

    kind: LayerKind
    index: int = 0


class AttentionSite(enum.Enum):
    """The attention layers that have a head count in the model description."""

    #: column stage, first step: summary vectors attend to context rows (``h_a``)
    COLUMN_GATHER = "column-gather"
    #: column stage, second step: all rows attend to summary vectors (``h_b``)
    COLUMN_SPREAD = "column-spread"
    ROW = "row"
    CONTEXT = "context"


def _require_bool(name: str, value: object) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool, got {value!r}")


@dataclass(frozen=True, kw_only=True)
class PrecisionConfig:
    """Mixed-precision settings for the three attention stages."""

    column: bool = True
    row: bool = True
    context: bool = True

    def __post_init__(self) -> None:
        _require_bool("column", self.column)
        _require_bool("row", self.row)
        _require_bool("context", self.context)

    @classmethod
    def official(cls) -> PrecisionConfig:
        return cls()

    @classmethod
    def high(cls) -> PrecisionConfig:
        """The high-precision setting (off, off, off)."""
        return cls(column=False, row=False, context=False)

    @classmethod
    def for_option(cls, high_precision: bool) -> PrecisionConfig:
        _require_bool("high_precision", high_precision)
        return cls.high() if high_precision else cls.official()

    @property
    def is_high(self) -> bool:
        return not (self.column or self.row or self.context)


class BlockDescriptor(NamedTuple):
    """Attention block dimensions in the order used by the memory planner.

    W and V are the model and key/value widths. H is the query head count,
    D the head width and F the feed-forward width. The element sizes u
    (activations) and w (stored weights) are in bytes.
    """

    W: int
    V: int
    H: int
    D: int
    F: int
    u: int
    w: int


class HardwareFacts(NamedTuple):
    """CUDA multiprocessor count and BLAS workspace size for peak estimates."""

    #: multiprocessor count of the device
    P: int
    #: larger of the two linear-algebra workspace sizes, in bytes
    L: int


@dataclass(frozen=True, kw_only=True)
class StageDims:
    """Model description and element sizes as the requirement formulas read them."""

    embed_width: int
    row_width: int
    column_extra: int
    row_tokens: int
    group_size: int
    #: Head output width, including regression quantiles. This legacy field
    #: name is retained for stored states. Use head_outputs in new estimates.
    class_capacity: int
    #: per column-row block ``j``: ``(m_j, k_j)`` summary vectors and key/value width
    column_layers: tuple[tuple[int, int], ...]
    #: ``h_a``
    gather_heads: int
    spread_heads: int
    #: ``h_row``
    row_heads: int
    #: One descriptor per in-context layer.
    context_blocks: tuple[BlockDescriptor, ...]
    #: Byte width of stored column state (2 or 4).
    column_element_size: int
    #: Byte width of stored or projected context state (2 or 4).
    context_element_size: int

    @property
    def head_outputs(self) -> int:
        """Number of classification logits or regression quantiles per prediction."""
        return self.class_capacity


@dataclass(frozen=True, kw_only=True)
class ModelDescription:
    """Architecture and output dimensions of a validated checkpoint."""

    size: str
    embed_width: int
    blocks: int
    summary_vectors: int
    column_tokens: int
    column_heads: int
    row_heads: int
    context_heads: int
    row_tokens: int
    context_width: int
    context_layers: int
    ff_factor: int
    group_size: int
    periodic_frequencies: int
    rank_features: int
    class_capacity: int
    head_outputs: int
    recompute: bool

    def stage_dims(self, precision: PrecisionConfig | None = None) -> StageDims:
        precision = PrecisionConfig() if precision is None else precision
        e_col = 2 if precision.column else 4
        e_ctx = 2 if precision.context else 4
        width = self.context_width
        block = BlockDescriptor(
            W=width,
            V=width,
            H=self.context_heads,
            D=width // self.context_heads,
            F=self.ff_factor * width,
            u=e_ctx,
            w=4,
        )
        return StageDims(
            embed_width=self.embed_width,
            row_width=self.context_width,
            column_extra=self.column_tokens,
            row_tokens=self.row_tokens,
            group_size=self.group_size,
            class_capacity=self.head_outputs,
            column_layers=((self.summary_vectors, self.embed_width),) * self.blocks,
            gather_heads=self.column_heads,
            spread_heads=self.column_heads,
            row_heads=self.row_heads,
            context_blocks=(block,) * self.context_layers,
            column_element_size=e_col,
            context_element_size=e_ctx,
        )


# Interfaces shared by the planner and model


@runtime_checkable
class BoundModel(Protocol):
    """Model properties consumed by the resource planner."""

    @property
    def dims(self) -> StageDims: ...

    @property
    def device(self) -> torch.device: ...


class WeightSet(Protocol):
    """A set of named tensors."""

    @property
    def tensors(self) -> Mapping[str, torch.Tensor]: ...


class RecordLike(Protocol):
    """The part of a context record that size formulas read."""

    @property
    def layers(self) -> Sequence[tuple[LayerId, tuple[torch.Tensor, ...]]]: ...


class BudgetLike(Protocol):
    """The budget interface stage units rely on; ``MemoryBudget`` satisfies it."""

    @property
    def margin(self) -> int: ...

    def read(self) -> Any: ...

    def usable(self, reading: Any = None) -> int: ...

    def fits(self, requirement: Any, reading: Any = None) -> bool: ...

    def for_execution(self) -> BudgetLike: ...

    def guard(self, requirement: Any, stage: str) -> None: ...

    def count(self, maximum: int, estimate: Callable[[int], Any], stage: str) -> int: ...

    def grant(self, amount: int) -> BudgetLike: ...

    def credit(self, reading: Any) -> int: ...

    def fallback(self, lower: int, upper: int, reading: Any) -> tuple[int, int, Any]: ...


class RecordSink(Protocol):
    """Where a build pass hands record layers; ``RecordWriter`` satisfies it."""

    @property
    def records(self) -> Sequence[RecordLike]:
        """The ``B`` records being filled (layers captured so far)."""
        ...

    def store_layer(self, identity: LayerId, fields: Sequence[torch.Tensor]) -> Any:
        """Store one layer for all ``B`` units; returns a completion token."""
        ...

    def store_cell_tile(
        self,
        start: int,
        flags: torch.Tensor,
        means: torch.Tensor,
        ranks: torch.Tensor,
    ) -> Any: ...


class TransferBuffers(Protocol):
    """Destinations for fresh in-context keys and values; ``TransferBufferSet`` satisfies it."""

    @property
    def has_buffers(self) -> bool: ...

    def note_record_sizes(self, records: Sequence[RecordLike]) -> None:
        """Tell the set which record layers precede the in-context layers."""
        ...

    def next_destinations(
        self,
        shape: Sequence[int],
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def note_copy(self, token: Any) -> None: ...


class Counter(Protocol):
    def increment(self) -> None: ...


class TokenState(NamedTuple):
    """Shared storage for column and row token views."""

    buffer: torch.Tensor
    column_extra: int
    row_tokens: int

    @property
    def rows(self) -> int:
        """``T``: number of rows held."""
        return self.buffer.shape[1] - self.column_extra

    @property
    def groups(self) -> int:
        """``f``: number of feature groups."""
        return self.buffer.shape[2] - self.row_tokens

    @property
    def column_view(self) -> torch.Tensor:
        """``(B, f, Nc + T, E)`` view: the column sequence of every (b, g)."""
        return self.buffer[:, :, self.row_tokens :, :].transpose(1, 2)

    @property
    def row_view(self) -> torch.Tensor:
        """``(B, T, Nr + f, E)`` view: the row sequence of every (b, r)."""
        return self.buffer[:, self.column_extra :, :, :]


@dataclass(kw_only=True)
class UnitBatchState:
    """Mutable record shared by all passes of one unit batch within one request."""

    sub_batch: int | None = None
    first_sub_batch: int | None = None
    reference_total: int | None = None


def stage_label(kind: str, index: int | None = None) -> str:
    """Append the layer index to a stage name when one is supplied."""
    return kind if index is None else f"{kind}:{index}"


class Stage:
    """Stage-marker kinds."""

    CELL = "cell"
    #: with index: ``stage_label(Stage.COLUMN, l)``
    COLUMN = "column"
    #: with index
    ROW = "row"
    ROW_PROJECTION = "row-projection"
    CONTEXT_ENTRY = "context-entry"
    CONTEXT_BUFFERS = "context-buffers"
    CONTEXT_LABEL = "context-label"
    #: with index: in-context layer / block
    CONTEXT = "context"
    HEAD = "head"

    @staticmethod
    def in_context_part(marker: str) -> bool:
        return marker.startswith("context") or marker == Stage.HEAD


class Guard:
    """Labels for memory budget checks and resource errors."""

    CELL_RESIDUAL = "cell residual buffer"
    CELL_LABELS = "cell label embedding"
    CELL_GROUP_TILE = "cell group tile"
    CELL_STATISTICS = "cell column statistics"
    CELL_ROW_TILE = "cell row tile"
    CELL_ROWS = "cell rows"
    COLUMN_GATHER = "column summary step"
    COLUMN_SPREAD = "column output step"
    COLUMN_SCALE = "column scale vector"
    ROW_BLOCK = "row block"
    ROW_FINAL = "row block final"
    ROW_PROJECTION = "row projection"
    CONTEXT_ENTRY = "entry of the in-context stage, after row projection"
    CONTEXT_BUFFERS = "in-context transfer buffers"
    CONTEXT_LABEL = "in-context label embedding"
    CONTEXT_PROJECTION = "in-context key/value projection"
    CONTEXT_DIRECT = "in-context attention"
    CONTEXT_SUB_BATCH = "in-context sub-batch attention"
    HEAD_OUTPUT = "head output"
    HEAD_PIECE = "head piece"
    MODEL_LOAD = "model load"
    PIPELINE_FIT = "pipeline fit"
    CODE_TABLE = "code table"
    QUERY_TRANSFORM = "query transform"
    PASS_INPUTS = "pass inputs"
    DECODE_TILE_SIZE = "decode tile size"
    DECODE_TILE = "decode tile"
    CHUNK_RESULT = "chunk result"
    CONTEXT_SIZE_PLANNING = "context-size planning"
    REQUEST_PLANNING = "request planning"


class Counters:
    """Keys of the counters sub-mapping ``summary[SummaryKey.COUNTERS]``."""

    QUERY_ONLY_PASSES = "query_only_passes"
    CONTEXT_ROWS_REUSED = "context_rows_reused"
    COLUMN_LAYERS_FROM_RECORDS = "column_layers_from_records"
    CONTEXT_LAYERS_FROM_RECORDS = "context_layers_from_records"
    KV_PROJECTIONS = "kv_projections"
    ANCHORED_RECHECKS = "anchored_rechecks"
    STRICT_KERNEL_CALLS = "strict_kernel_calls"


class SummaryKey:
    """Field names of the request summary.  Every writer of a field uses this name."""

    MEMBERS = "members"
    CODE_WORDS = "code_words"
    CHUNK = "chunk"
    CHUNK_ENTRY = "chunk_entry"
    #: attempt number read by the row-projection refusal note (0 when absent)
    ATTEMPT = "attempt"

    #: stage marker / progress marker / current-layer entry / stage label: a ``stage_label`` string
    STAGE = "stage"
    #: identity of the guard evaluated last (a :class:`Guard` string)
    GUARD = "guard"
    REQUIRED_BYTES = "required_bytes"
    AVAILABLE_BYTES = "available_bytes"
    REQUIREMENT_KIND = "requirement_kind"
    SUB_BATCH = "sub_batch"
    REFUSAL = "refusal"

    ATTENTION_UPPER_BYTES = "attention_upper_bytes"
    ATTENTION_MINIMUM_BYTES = "attention_minimum_bytes"
    #: ``FallbackReason.value`` or :data:`BASIS_DEVICE_EXECUTION`
    BASIS = "basis"

    REQUEST_SIZE_TEXT = "request_size_text"
    REQUEST_SIZE_BYTES = "request_size_bytes"
    REQUEST_SIZE_IN_BYTES = "request_size_in_bytes"

    #: label naming the attention peak model, always :data:`PEAK_MODEL_STRICT`
    PEAK_MODEL = "attention_peak_model"
    #: ``int(LimitingPhase)``
    LIMITING_PHASE = "limiting_phase"
    WORKSPACE_BYTES = "workspace_bytes"

    #: ``Guard.HEAD_PIECE``)
    LARGEST_TILES = "largest_tiles"
    #: sub-mapping of :class:`Counters`
    COUNTERS = "counters"

    FAILURE = "failure"
    KERNEL_FAILURE = "kernel_failure"
    #: sub-mapping attempt -> {count, first_bytes, first_message, last_bytes, last_message}
    ROW_PROJECTION_REFUSALS = "row_projection_refusals"

    DEVICE_TO_HOST_BYTES = "device_to_host_bytes"
    HOST_TO_DEVICE_BYTES = "host_to_device_bytes"
    REPLAY_BUFFER_SIZES = "replay_buffer_sizes"
    REPLAY_BUFFER_COUNT = "replay_buffer_count"


class FailureKey:
    """Field names inside ``summary[SummaryKey.FAILURE]`` and ``[SummaryKey.KERNEL_FAILURE]``."""

    #: one of the ``KIND_*`` values
    KIND = "kind"
    MEMBERS = "members"
    CODE_WORDS = "code_words"
    CHUNK = "chunk"
    STAGE = "stage"
    GUARD = "guard"
    REQUIRED_BYTES = "required_bytes"
    AVAILABLE_BYTES = "available_bytes"
    FREE_BYTES = "free_bytes"
    MARGIN_DRIFT = "margin_drift"
    SUB_BATCH = "sub_batch"
    REASON = "reason"
    #: kernel record: ``{"shape": tuple, "dtype": str, "device": str}`` per input
    QUERY = "query"
    KEY = "key"
    VALUE = "value"
    #: kernel record: mixed-precision target type as text, absent when inactive
    AMP_DTYPE = "amp_dtype"
    #: kernel record: label naming the requested kernel
    KERNEL = "kernel"

    KIND_RESOURCE = "resource refusal"
    KIND_OUT_OF_MEMORY = "out of memory"
    KIND_UNSUPPORTED = "unsupported"
    KIND_EXECUTION = "execution error"


#: value of ``SummaryKey.BASIS`` after a device out-of-memory error
BASIS_DEVICE_EXECUTION = "device execution"
#: value of ``SummaryKey.PEAK_MODEL`` and of ``FailureKey.KERNEL``
PEAK_MODEL_STRICT = "strict flash attention"
REQUIREMENT_KIND_BUFFERS = "buffers"
