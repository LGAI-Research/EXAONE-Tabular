"""Plan context sizes, record reuse and query batches against memory budgets."""

from __future__ import annotations

import enum
import operator
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from dataclasses import replace as _dc_replace
from typing import Any, NamedTuple

from exaonetabular._inference.common import ChunkAction, Guard, ReuseMode
from exaonetabular._inference.planning import budget as _budget
from exaonetabular._inference.planning import intsearch as _intsearch
from exaonetabular._inference.planning.budget import MemoryBudget, Reading, Requirement

__all__ = [
    "CONTEXT_SIZE_LIMIT",
    "CellTraversal",
    "KeptExtent",
    "KeptLifetime",
    "LoopOrder",
    "PassSettings",
    "PlannerProviders",
    "RequestPlan",
    "ReuseDecision",
    "Snapshot",
    "chunk_action",
    "decide_reuse_mode",
    "enumerate_unit_batches",
    "guard_context_fit",
    "member_counts",
    "pass_settings_for",
    "plan_context_size",
    "plan_request",
    "split_chunks",
    "take_snapshot",
]

#: Largest context size the predictor plans.
CONTEXT_SIZE_LIMIT: int = 100000

_POOL_PER_COLUMN = 16
_POOL_CONSTANT = 24
_LABELLED_ROW_BYTES = 48
_VIEW_PER_COLUMN = 4
_VIEW_CONSTANT = 16

#: Each forward unit pairs an ensemble member with a code word.
Unit = tuple[int, int]


def _is_int(value: object) -> bool:
    """Check whether the value is a built-in integer."""
    return type(value) is int


def _int_argument(name: str, value: object) -> int:
    """Convert an integer argument to a built-in integer and reject booleans."""
    if type(value) is int:
        return value
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got a boolean")
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}") from None


class LoopOrder(enum.Enum):
    """Order of loops over query chunks, ensemble members and code words."""

    CHUNK_MEMBER_WORD = "chunk/member/word"
    CHUNK_WORD_MEMBER = "chunk/word/member"
    MEMBER_CHUNK_WORD = "member/chunk/word"
    MEMBER_WORD_CHUNK = "member/word/chunk"
    WORD_CHUNK_MEMBER = "word/chunk/member"
    WORD_MEMBER_CHUNK = "word/member/chunk"


class KeptExtent(enum.Enum):
    """Which model stages retain state."""

    NOTHING = "nothing"
    CELL = "cell"
    COLUMN = "column"
    CONTEXT = "context"


class KeptLifetime(enum.Enum):
    """How long retained model state is kept."""

    REQUEST = "request"
    BEYOND = "beyond"


class CellTraversal(enum.Enum):
    """Whether cell embedding visits feature groups or rows first."""

    GROUP_FIRST = "group-first"
    ROW_FIRST = "row-first"


_ENUM_FIELDS: dict[str, type[enum.Enum]] = {
    "loop_order": LoopOrder,
    "kept_extent": KeptExtent,
    "kept_lifetime": KeptLifetime,
    "cell_traversal": CellTraversal,
}
_BOOL_FIELDS = (
    "cell_shrink_row_tiles",
    "cell_write_direct",
    "cell_keep_buffer",
    "project_rows_in_tiles",
    "context_tile_units",
    "context_shrink_sub_batches",
    "output_in_tiles",
    "keep_query_on_device",
)
_COUNT_FIELDS = ("chunk_rows", "cell_rows_per_tile", "projection_rows_per_tile")
_FACTOR_FIELDS = (
    "cell_group_factor",
    "column_gather_factor",
    "column_spread_factor",
    "row_factor",
    "row_final_factor",
)
_MEMBERS_ALLOWED = frozenset((1, 2, 4))
_CODE_WORDS_ALLOWED = frozenset((1, 2, 4, 8))
_FALLBACK_ALLOWED = frozenset((1, 2, 4))
_FACTOR_MAX = 4


@dataclass(frozen=True, kw_only=True)
class PassSettings:
    """Batch sizes, tiling and retained state for a forward pass.

    The serialized record also describes the execution layout. The current
    runner uses a fixed loop order, cell traversal, row projection strategy
    and query placement. Changing those fields does not select a different
    execution path.
    """

    loop_order: LoopOrder = LoopOrder.CHUNK_MEMBER_WORD
    chunk_rows: int = 0
    members_per_batch: int = 1
    code_words_per_batch: int = 1
    kept_extent: KeptExtent = KeptExtent.NOTHING
    kept_lifetime: KeptLifetime = KeptLifetime.REQUEST
    cell_traversal: CellTraversal = CellTraversal.GROUP_FIRST
    cell_rows_per_tile: int = 2048
    cell_group_factor: float = 1
    cell_shrink_row_tiles: bool = False
    cell_write_direct: bool = False
    cell_keep_buffer: bool = False
    column_gather_factor: float = 1
    column_spread_factor: float = 1
    row_factor: float = 1
    row_final_factor: float = 1
    project_rows_in_tiles: bool = False
    projection_rows_per_tile: int = 0
    context_tile_units: bool = False
    context_fallback_units: int | None = None
    context_shrink_sub_batches: bool = False
    output_in_tiles: bool = False
    keep_query_on_device: bool = False

    def __post_init__(self) -> None:
        """Validate the complete record."""
        for name, kind in _ENUM_FIELDS.items():
            if not isinstance(getattr(self, name), kind):
                raise ValueError(f"{name} must be a {kind.__name__}, got {getattr(self, name)!r}")
        for name in _BOOL_FIELDS:
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a bool, got {getattr(self, name)!r}")
        for name in _COUNT_FIELDS:
            value = getattr(self, name)
            if not _is_int(value) or value < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
        value = self.members_per_batch
        if not _is_int(value) or value not in _MEMBERS_ALLOWED:
            raise ValueError(f"members_per_batch must be 1, 2 or 4, got {value!r}")
        value = self.code_words_per_batch
        if not _is_int(value) or value not in _CODE_WORDS_ALLOWED:
            raise ValueError(f"code_words_per_batch must be 1, 2, 4 or 8, got {value!r}")
        for name in _FACTOR_FIELDS:
            value = getattr(self, name)
            if (type(value) is not int and type(value) is not float) or not (0 < value <= _FACTOR_MAX):
                raise ValueError(f"{name} must be a number in (0, 4], got {value!r}")
        if self.cell_shrink_row_tiles and self.cell_traversal is CellTraversal.ROW_FIRST:
            raise ValueError("cell_shrink_row_tiles requires the feature-group-first traversal")
        value = self.context_fallback_units
        if value is not None:
            if not _is_int(value) or value not in _FALLBACK_ALLOWED:
                raise ValueError(f"context_fallback_units must be unset, 1, 2 or 4, got {value!r}")
            if not self.context_tile_units:
                raise ValueError("context_fallback_units may be set only when context_tile_units is on")
            if self.kept_extent is not KeptExtent.NOTHING:
                raise ValueError("context_fallback_units may be set only when kept_extent is NOTHING")

    @classmethod
    def fixed(cls, chunk_rows: int, members_per_batch: int = 1) -> PassSettings:
        """Configure fixed batches that retain context records across requests."""
        cacheable = type(chunk_rows) is int and type(members_per_batch) is int
        if cacheable:
            hit = _FIXED_CACHE.get((chunk_rows, members_per_batch))
            if hit is not None:
                return hit
        record = cls(
            loop_order=LoopOrder.WORD_MEMBER_CHUNK,
            chunk_rows=chunk_rows,
            members_per_batch=members_per_batch,
            code_words_per_batch=1,
            kept_extent=KeptExtent.CONTEXT,
            kept_lifetime=KeptLifetime.BEYOND,
            project_rows_in_tiles=True,
            context_fallback_units=None,
            context_shrink_sub_batches=False,
        )
        if cacheable and cls is PassSettings:
            if len(_FIXED_CACHE) >= _CACHE_LIMIT:
                _FIXED_CACHE.clear()
            _FIXED_CACHE[(chunk_rows, members_per_batch)] = record
        return record

    def replace(self, **changes: Any) -> PassSettings:
        """Return a validated copy with the specified settings changed."""
        unknown = set(changes) - _FIELD_NAMES
        if unknown:
            raise ValueError(f"unknown pass settings: {sorted(unknown)}")
        return _dc_replace(self, **changes)

    @property
    def records_requested(self) -> bool:
        """Whether the forward pass should retain context records."""
        return self.kept_extent is not KeptExtent.NOTHING

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as a dictionary with enums converted to their values."""
        out: dict[str, Any] = {}
        for name in _FIELD_ORDER:
            value = getattr(self, name)
            out[name] = value.value if isinstance(value, enum.Enum) else value
        return out

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> PassSettings:
        """Restore settings from a dictionary and reject unknown fields."""
        if not isinstance(values, Mapping):
            raise TypeError("pass settings input must be a mapping")
        unknown = set(values) - _FIELD_NAMES
        if unknown:
            raise ValueError(f"unknown pass settings: {sorted(unknown)}")
        converted = dict(values)
        for name, kind in _ENUM_FIELDS.items():
            if name in converted and not isinstance(converted[name], kind):
                try:
                    converted[name] = kind(converted[name])
                except (ValueError, TypeError):
                    raise ValueError(f"{name}: {converted[name]!r} is not a {kind.__name__}") from None
        return cls(**converted)


_FIELD_ORDER: tuple[str, ...] = tuple(item.name for item in fields(PassSettings))
_FIELD_NAMES: frozenset[str] = frozenset(_FIELD_ORDER)
_CACHE_LIMIT = 4096
_FIXED_CACHE: dict[tuple[int, int], PassSettings] = {}
_ACTION_CACHE: dict[tuple[ChunkAction, int], PassSettings] = {}


@dataclass(frozen=True, kw_only=True)
class PlannerProviders:
    """Callbacks for measuring available memory and estimating inference costs."""

    host_free: Callable[[], int]
    empty_cache: Callable[[], object]
    #: Query transformation memory for a row count, column count and ensemble size.
    query_requirement: Callable[[int, int, int], Requirement]
    #: Peak memory for the context rows, query rows, feature width, batch size and capture flag.
    model_requirement: Callable[[int, int, int, int, bool], Requirement]
    # Host and device memory for a query chunk, code word, member IDs and total query row count.
    replay_requirement: Callable[[int, int, Sequence[int], int], tuple[int, Requirement]]
    #: Stored bytes per layer for the given context size and feature width.
    layer_sizes: Callable[[int, int], Sequence[int]]
    #: Cache payload and total host bytes for the context size, member count, width and code word count.
    host_cache: Callable[[int, int, int, int], tuple[int, int]]
    #: Other host buffers shared between all unit batches of a request.
    request_host_bytes: Callable[[int, int, int, int], int] | None = None


class Snapshot(NamedTuple):
    """A device memory reading and the fixed budget derived from it."""

    reading: Reading
    budget: MemoryBudget


class ReuseDecision(NamedTuple):
    """Fitted ensemble size, record reuse mode and cache memory estimates."""

    members: int
    mode: ReuseMode
    payload_upper_bound: int | None = None
    required_host_bytes: int | None = None
    host_free: int | None = None


class RequestPlan(NamedTuple):
    """Query and unit batch sizes, with the resources observed during planning."""

    chunk_rows: int
    members_per_batch: int
    code_words_per_batch: int
    snapshot: Snapshot
    host_free: int


def _largest_feasible(low: int, high: int, probe: Callable[[int], bool]) -> int:
    best = 0
    while low <= high:
        middle = (low + high) // 2
        if probe(middle):
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    return best


def _resource_error(stage: str, note: str) -> Exception:
    error = _budget.ResourceError(stage)
    error.add_note(note)
    return error


def take_snapshot(
    budget: MemoryBudget,
    providers: PlannerProviders,
    *,
    reading: Reading | None = None,
) -> Snapshot:
    """Release cached device memory and capture a fixed planning budget."""
    providers.empty_cache()
    rho = budget.read() if reading is None else reading
    return Snapshot(rho, budget.freeze(rho))


def plan_context_size(*, rows: int, classes: int) -> int:
    """Use all labelled rows up to the context limit."""
    size = min(rows, CONTEXT_SIZE_LIMIT)
    if size < max(1, classes):
        raise _resource_error(
            Guard.CONTEXT_SIZE_PLANNING,
            f"context size {size} cannot represent {classes} classes",
        )
    return size


def guard_context_fit(
    *,
    rows: int,
    pool_size: int,
    context_size: int,
    columns: int,
    width: int,
    members: int,
    snapshot: Snapshot,
    host_free: int,
    providers: PlannerProviders,
) -> None:
    """Check the selected layout against the pre-fit snapshot, without resampling."""
    host_bytes = (
        pool_size * (_POOL_PER_COLUMN * columns + _POOL_CONSTANT)
        + _LABELLED_ROW_BYTES * rows
        + context_size * members * (_VIEW_PER_COLUMN * width + _VIEW_CONSTANT)
        + sum(providers.layer_sizes(context_size, width))
    )
    if host_bytes > host_free:
        raise _resource_error(
            Guard.CONTEXT_SIZE_PLANNING,
            f"context S={context_size}, members={members} needs {host_bytes} host bytes, {host_free} available",
        )
    single = providers.model_requirement(context_size, 1, width, 1, True)
    if not snapshot.budget.fits(single, snapshot.reading):
        raise _resource_error(
            Guard.CONTEXT_SIZE_PLANNING,
            f"one forward unit with context S={context_size} and width={width} exceeds the device budget",
        )


def member_counts(members: int, n_groups: int, adaptive: bool) -> Iterator[int]:
    """Yield the initial count and smaller candidates, keeping groups equally sized."""
    yield members
    if adaptive:
        per_group = members // n_groups
        while per_group > 4 and per_group * n_groups > 8:
            per_group = 1 << ((per_group - 1).bit_length() - 1)
            yield per_group * n_groups


def decide_reuse_mode(
    *,
    keep_context: bool,
    context_size: int,
    members: int,
    width: int,
    code_words: int,
    providers: PlannerProviders,
    adaptive_ensemble: bool = False,
    n_groups: int = 1,
) -> ReuseDecision:
    """Choose one count and cache policy for all groups at fit time."""
    if not keep_context:
        return ReuseDecision(members, ReuseMode.PER_REQUEST)
    free = providers.host_free()
    for members in member_counts(int(members), n_groups, adaptive_ensemble):
        payload, required = providers.host_cache(context_size, members, width, code_words)
        # Keep 20% of the available host memory free for work outside the KV cache.
        if required * 5 <= free * 4:
            return ReuseDecision(members, ReuseMode.KEPT, payload, required, free)
    return ReuseDecision(members, ReuseMode.PER_REQUEST, payload, required, free)


def _enumerate(e: int, t: int, members: int, code_words: int) -> list[list[Unit]]:
    """Visit balanced member windows in the same order for every code-word block."""
    windows = split_chunks(members, e)
    batches: list[list[Unit]] = []
    for first in range(0, code_words, t):
        words = range(first, min(first + t, code_words))
        for start, stop in windows:
            batches.append([(i, k) for k in words for i in range(start, stop)])
    return batches


def enumerate_unit_batches(
    members_per_batch: int,
    code_words_per_batch: int,
    members: int,
    code_words: int,
) -> list[list[Unit]]:
    """Return ordered batches of member and code-word pairs."""
    e = _int_argument("members_per_batch", members_per_batch)
    t = _int_argument("code_words_per_batch", code_words_per_batch)
    m = _int_argument("members", members)
    words = _int_argument("code_words", code_words)
    if min(e, t, m, words) < 1:
        raise ValueError("member and code-word counts and batch limits must be >= 1")
    return _enumerate(e, t, m, words)


# Unit count, first code word and member IDs for single-word record lookups.
_ProbeItem = tuple[int, int, tuple[int, ...] | None]


class _RequestProbe:
    __slots__ = (
        "_admitted_query",
        "_batch_lists",
        "_code_words",
        "_columns",
        "_fits",
        "_fitting",
        "_host",
        "_layer_facts",
        "_has_records",
        "_members",
        "_model_outcome",
        "_providers",
        "_query",
        "_reading",
        "_replay_outcome",
        "_rows",
        "_size",
        "_transfer",
        "_width",
    )

    def __init__(
        self,
        *,
        rows: int,
        size: int,
        columns: int,
        members: int,
        width: int,
        code_words: int,
        has_records: bool,
        fitting: bool,
        snapshot: Snapshot,
        host: int,
        providers: PlannerProviders,
    ) -> None:
        self._rows = rows
        self._size = size
        self._columns = columns
        self._members = members
        self._width = width
        self._code_words = code_words
        self._has_records = has_records
        self._fitting = fitting
        self._fits = snapshot.budget.fits
        self._reading = snapshot.reading
        self._host = host
        self._providers = providers
        self._batch_lists: dict[tuple[int, int], list[_ProbeItem]] = {}
        self._model_outcome: dict[tuple[int, int], bool] = {}
        self._replay_outcome: dict[tuple[int, int, tuple[int, ...]], tuple[int, bool]] = {}
        self._query: dict[int, Requirement] = {}
        self._admitted_query: dict[tuple[int, int], bool] = {}
        self._layer_facts: tuple[int, int, int, int] | None = None
        self._transfer: dict[int, int] = {}

    def _items(self, e: int, t: int) -> list[_ProbeItem]:
        """Probe each distinct model size once, retaining exact record lookups in batch order."""
        key = (e, t)
        found = self._batch_lists.get(key)
        if found is not None:
            return found
        seen: set[int] = set()
        items: list[_ProbeItem] = []
        use_records = self._has_records and not self._fitting
        for batch in _enumerate(e, t, self._members, self._code_words):
            size = len(batch)
            word = batch[0][1]
            if use_records and batch[-1][1] == word:
                items.append((size, word, tuple(i for i, _ in batch)))
            elif size not in seen:
                seen.add(size)
                items.append((size, word, None))
        self._batch_lists[key] = items
        return items

    def _layers(self) -> tuple[int, int, int, int]:
        """Return total bytes, the largest even and odd layer sizes and the final layer size per unit."""
        if self._layer_facts is None:
            sizes = list(self._providers.layer_sizes(self._size, self._width))
            even = max(sizes[0::2], default=0)
            odd = max(sizes[1::2], default=0)
            context = sizes[-1] if sizes else 0
            self._layer_facts = (sum(sizes), even, odd, context)
        return self._layer_facts

    def _transfer_bytes(self, b: int) -> int:
        found = self._transfer.get(b)
        if found is None:
            _, even, odd, context = self._layers()
            seg = _intsearch.segment_bytes
            found = seg(b * max(context, even)) + seg(b * max(context, odd))
            self._transfer[b] = found
        return found

    def _query_admitted(self, q: int, extra: int) -> bool:
        """Check whether query transforms and transfer buffers fit together."""
        key = (q, extra)
        found = self._admitted_query.get(key)
        if found is not None:
            return found
        base = self._query.get(q)
        if base is None:
            base = self._query[q] = self._providers.query_requirement(q, self._columns, self._members)
        if extra:
            requirement = _budget.Requirement(base.allocator + extra, base.other, base.bounded)
        else:
            requirement = base
        found = self._admitted_query[key] = bool(self._fits(requirement, self._reading))
        return found

    def __call__(self, q: int, e: int, t: int) -> bool:
        partial = q < self._rows
        build = self._fitting or partial or self._has_records
        check_query = not self._fitting
        check_host = check_query and partial and not self._has_records
        items = self._items(e, t)
        host = self._host
        host_requirement = self._providers.request_host_bytes
        if check_query and host_requirement is not None:
            # Regression uses one code word, so each unit represents one member.
            batch_members = max(b for b, _, _ in items)
            host -= host_requirement(self._rows, q, batch_members, self._width)
            if host < 0:
                return False
        for b, word, members in items:
            if members is None:
                if check_host and b * self._layers()[0] > host:
                    return False
                key = (q, b)
                accepted = self._model_outcome.get(key)
                if accepted is None:
                    requirement = self._providers.model_requirement(self._size, q, self._width, b, build)
                    accepted = self._model_outcome[key] = self._fits(requirement, self._reading)
            else:
                rkey = (q, word, members)
                outcome = self._replay_outcome.get(rkey)
                if outcome is None:
                    host_bytes, requirement = self._providers.replay_requirement(q, word, members, self._rows)
                    outcome = self._replay_outcome[rkey] = (host_bytes, self._fits(requirement, self._reading))
                host_bytes, accepted = outcome
                if host_bytes > host:
                    return False
            if not accepted:
                return False
            if check_query and not self._query_admitted(q, self._transfer_bytes(b) if partial else 0):
                return False
        return True


def plan_request(
    *,
    rows: int,
    row_cap: int = 0,
    context_size: int,
    columns: int,
    members: int,
    width: int,
    code_words: int,
    has_records: bool,
    fitting: bool = False,
    budget: MemoryBudget,
    providers: PlannerProviders,
    reading: Reading | None = None,
) -> RequestPlan:
    """Choose query chunk, member batch and code-word batch sizes."""
    n = _int_argument("rows", rows)
    cap_requested = _int_argument("row_cap", row_cap)
    if n < 1:
        raise ValueError(f"a request needs at least one query row, got {n}")
    if cap_requested < 0:
        raise ValueError(f"the row cap must be >= 0, got {cap_requested}")
    cap = n if cap_requested == 0 else min(n, cap_requested)
    m = _int_argument("members", members)
    f = _int_argument("width", width)
    words = _int_argument("code_words", code_words)
    if min(m, f, words) < 1:
        raise ValueError("members, width and code_words must be >= 1")

    size = _int_argument("context_size", context_size)
    w = _int_argument("columns", columns)
    fitting = bool(fitting)

    snapshot = take_snapshot(budget, providers, reading=reading)
    host = providers.host_free()

    probe = _RequestProbe(
        rows=n,
        size=size,
        columns=w,
        members=m,
        width=f,
        code_words=words,
        has_records=has_records,
        fitting=fitting,
        snapshot=snapshot,
        host=host,
        providers=providers,
    )

    if probe(cap, 1, 1):
        q = cap
    else:
        q = _largest_feasible(1, cap - 1, lambda value: probe(value, 1, 1))
        if q == 0:
            raise _resource_error(
                Guard.REQUEST_PLANNING,
                f"request planning found no feasible query chunk (not even one row at one unit per batch) "
                f"with context size S={size}",
            )
    e = 1
    for candidate in range(m, 1, -1):
        if probe(q, candidate, 1):
            e = candidate
            break
    t = 1
    for candidate in range(words, 1, -1):
        if probe(q, e, candidate):
            t = candidate
            break
    return RequestPlan(q, e, t, snapshot, host)


def split_chunks(rows: int, chunk_rows: int) -> list[tuple[int, int]]:
    """Return balanced, ordered half-open ranges for query rows or members."""
    n = _int_argument("rows", rows)
    q = _int_argument("chunk_rows", chunk_rows)
    if n < 1 or q < 1:
        raise ValueError(f"rows and chunk_rows must be >= 1, got rows={n}, chunk_rows={q}")
    count = -(-n // q)
    base, larger = divmod(n, count)
    step = base + 1
    head = larger * step
    ranges = [(j, j + step) for j in range(0, head, step)]
    if base:
        ranges += [(j, j + base) for j in range(head, n, base)]
    return ranges


def chunk_action(has_records: bool, *, fitting: bool, chunks: int) -> ChunkAction:
    """Run a query against cached context, or build records only when needed."""
    if has_records:
        return ChunkAction.REPLAY
    if fitting or chunks > 1:
        return ChunkAction.BUILD
    return ChunkAction.DIRECT


def pass_settings_for(action: ChunkAction, chunk_rows: int) -> PassSettings:
    """Return the forward pass settings for the action and query chunk size."""
    cacheable = type(chunk_rows) is int
    if cacheable:
        found = _ACTION_CACHE.get((action, chunk_rows))
        if found is not None:
            return found
    if action is ChunkAction.BUILD or action is ChunkAction.REPLAY:
        record = PassSettings.fixed(chunk_rows)
    elif action is ChunkAction.DIRECT:
        record = PassSettings.fixed(chunk_rows).replace(kept_extent=KeptExtent.NOTHING)
    else:
        raise ValueError(f"unknown chunk action {action!r}")
    if cacheable:
        if len(_ACTION_CACHE) >= _CACHE_LIMIT:
            _ACTION_CACHE.clear()
        _ACTION_CACHE[(action, chunk_rows)] = record
    return record
