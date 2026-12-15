"""Store fitted context and transfer layer views with stream-ordered buffers.

The copy stream must finish writing before the caller reads a buffer.
The caller's stream must finish reading before the copy stream reuses it.
"""

from __future__ import annotations

import operator
from collections import deque
from collections.abc import Iterator, Sequence
from typing import Any

import torch

from exaonetabular._inference.common import LayerId, LayerKind, Summary, SummaryKey
from exaonetabular._inference.device import resolve_device

__all__ = [
    "ContextRecord",
    "RecordReader",
    "RecordWriter",
    "TransferBufferSet",
]

_D2H = SummaryKey.DEVICE_TO_HOST_BYTES
_H2D = SummaryKey.HOST_TO_DEVICE_BYTES
_SIZES = SummaryKey.REPLAY_BUFFER_SIZES
_COUNT = SummaryKey.REPLAY_BUFFER_COUNT

_READER_BUFFERS = 2
_IN_FLIGHT = 2


# small helpers


def _as_int(value: Any) -> int:
    """Any integral value (Python, NumPy or 0-d tensor) as a Python ``int``."""
    if isinstance(value, torch.Tensor):
        return int(value.item())
    return operator.index(value)


def _layout(fields: Sequence[tuple[int, int]], units: int) -> tuple[list[int], int]:
    """Batched layer layout."""
    offsets: list[int] = []
    end = 0
    for element, per_record in fields:
        start = -(-end // element) * element if element > 1 else end
        offsets.append(start)
        end = start + units * per_record
    return offsets, end


def _field_sizes(tensors: Sequence[torch.Tensor]) -> list[tuple[int, int]]:
    return [(t.element_size(), t.numel() * t.element_size()) for t in tensors]


def _record_layer_sizes(records: Sequence[ContextRecord]) -> list[int]:
    """Batched sizes of the layers of ``records`` (shapes from the first record)."""
    units = len(records)
    return [_layout(_field_sizes(tensors), units)[1] for _, tensors in records[0].layers]


def _parity_maxima(sizes: Sequence[int]) -> tuple[int, int]:
    """Largest size at even and at odd positions, 0 where there is none."""
    even = max(sizes[0::2], default=0)
    odd = max(sizes[1::2], default=0)
    return even, odd


def _add(summary: Summary, key: str, amount: int) -> None:
    summary[key] = summary.get(key, 0) + amount


def _byte_view(buffer: torch.Tensor) -> torch.Tensor:
    """A one-dimensional ``uint8`` view of a contiguous device buffer."""
    if buffer.dtype is not torch.uint8 or buffer.dim() != 1:
        buffer = buffer.reshape(-1).view(torch.uint8)
    return buffer


def _place(
    buffer: torch.Tensor,
    offset: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Row-major view of ``shape`` / ``dtype`` at byte ``offset`` of a ``uint8`` buffer."""
    count = 1
    for extent in shape:
        count *= extent
    nbytes = count * dtype.itemsize
    return buffer[offset : offset + nbytes].view(dtype).view(shape)


# context record


class ContextRecord:
    """Context state of one forward unit in host memory."""

    __slots__ = ("_context_size", "_layers")

    def __init__(self, context_size: int) -> None:
        self._context_size = _as_int(context_size)
        self._layers: list[tuple[LayerId, tuple[torch.Tensor, ...]]] = []

    @property
    def context_size(self) -> int:
        return self._context_size

    @property
    def layers(self) -> Sequence[tuple[LayerId, tuple[torch.Tensor, ...]]]:
        """Layers in record order; every tensor has a leading axis of length one.

        This is the record's own list (no copy).
        """
        return self._layers

    @property
    def nbytes(self) -> int:
        """Byte total of all tensors of all layers."""
        return sum(t.numel() * t.element_size() for _, tensors in self._layers for t in tensors)

    def pin(self) -> ContextRecord:
        """Pin the record in host memory and return it."""
        layers = self._layers
        for position, (identity, tensors) in enumerate(layers):
            if all(t.is_pinned() for t in tensors):
                continue
            fresh = []
            for tensor in tensors:
                if tensor.is_pinned():
                    fresh.append(tensor)
                else:
                    own = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
                    own.copy_(tensor)
                    fresh.append(own)
            layers[position] = (identity, tuple(fresh))
        return self

    def state_dict(self) -> dict[str, Any]:
        """Plain-data form for the fitted state."""
        return {
            "context_size": self._context_size,
            "layers": [(identity.kind.value, identity.index, tensors) for identity, tensors in self._layers],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> ContextRecord:
        """Rebuild a record around the given tensors (no copy, no page-lock)."""
        if not isinstance(state, dict) or state.keys() != {"context_size", "layers"}:
            raise ValueError("invalid context record fields")
        record = cls(state["context_size"])
        record._layers = [
            (LayerId(LayerKind(kind), _as_int(index)), tuple(tensors))
            for kind, index, tensors in state["layers"]
        ]
        return record

    def __repr__(self) -> str:
        return (
            f"ContextRecord(context_size={self._context_size}, layers={len(self._layers)}, "
            f"nbytes={self.nbytes})"
        )


# record writer


class RecordWriter:
    """Fills ``B`` context records during one build pass."""

    __slots__ = ("_cell", "_cuda", "_device", "_pending", "_records", "_stream", "_summary", "_units")

    def __init__(
        self,
        units: int,
        device: torch.device | str,
        context_size: int,
        *,
        summary: Summary | None = None,
    ) -> None:
        units = _as_int(units)
        context_size = _as_int(context_size)
        self._device = resolve_device(device)
        self._cuda = self._device.type == "cuda"
        self._units = units
        self._summary = summary
        self._records = tuple(ContextRecord(context_size) for _ in range(units))
        self._stream = torch.cuda.Stream(device=self._device) if self._cuda else None
        self._pending: deque[Any] = deque()
        #: per record (means, ranks, flags) of the cell layer once the first tile was stored
        self._cell: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None

    @property
    def records(self) -> tuple[ContextRecord, ...]:
        """The ``B`` records in unit order, available from creation on."""
        return self._records

    # -- internals ---------------------------------------------------------

    def _host(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, pin_memory=self._cuda)

    def _begin(self) -> torch.cuda.Stream | None:
        stream = self._stream
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream(self._device))
        return stream

    def _close_batch(self, stream: torch.cuda.Stream | None) -> Any:
        if stream is None:
            return None
        event = torch.cuda.Event()
        event.record(stream)
        pending = self._pending
        pending.append(event)
        while len(pending) > _IN_FLIGHT:
            pending.popleft().synchronize()
        return event

    # -- operations --------------------------------------------------------

    def store_layer(self, identity: LayerId, fields: Sequence[torch.Tensor]) -> Any:
        """Store a layer with units on the first axis and return a completion token."""
        units = self._units
        fields = tuple(fields)
        records = self._records
        # Allocate all host tensors before issuing any copies.
        hosts = [
            [self._host((1, *f.shape[1:]), f.dtype) for _ in range(units)] for f in fields
        ]
        stream = self._begin()
        moved = 0
        if stream is not None:
            with torch.cuda.stream(stream):
                for source, targets in zip(fields, hosts):
                    for b in range(units):
                        targets[b].copy_(source[b : b + 1], non_blocking=True)
                    # Keep the source memory reserved until the copies complete.
                    source.record_stream(stream)
                    moved += source.numel() * source.element_size()
        else:
            for source, targets in zip(fields, hosts):
                for b in range(units):
                    targets[b].copy_(source[b : b + 1])
                moved += source.numel() * source.element_size()
        for b in range(units):
            records[b]._layers.append((identity, tuple(column[b] for column in hosts)))
        token = self._close_batch(stream)
        if self._summary is not None:
            _add(self._summary, _D2H, moved)
        return token

    def store_cell_tile(
        self,
        start: int,
        flags: torch.Tensor,
        means: torch.Tensor,
        ranks: torch.Tensor,
    ) -> None:
        """Store a tile of the cell layer."""
        units = self._units
        groups = means.shape[1]
        planes = ranks.shape[0]
        first = self._cell is None
        if first:
            total = flags.shape[1]
            cell = []
            for _ in range(units):
                cell.append(
                    (
                        self._host((1, total, *means.shape[2:]), means.dtype),
                        self._host((1, planes, total, *ranks.shape[2:]), ranks.dtype),
                        self._host((1, total), flags.dtype),
                    )
                )
            self._cell = cell
            identity = LayerId(LayerKind.CELL, 0)
            for record, tensors in zip(self._records, cell):
                record._layers.append((identity, tensors))
        cell = self._cell
        stop = start + groups
        stream = self._begin()
        context = torch.cuda.stream(stream) if stream is not None else _NullContext()
        blocking = stream is not None
        with context:
            for b in range(units):
                host_means, host_ranks, host_flags = cell[b]
                host_means[0, start:stop].copy_(means[b], non_blocking=blocking)
                low = b * groups
                high = low + groups
                for k in range(planes):
                    host_ranks[0, k, start:stop].copy_(ranks[k, low:high], non_blocking=blocking)
                if first:
                    host_flags[0].copy_(flags[b], non_blocking=blocking)
        moved = means.numel() * means.element_size() + ranks.numel() * ranks.element_size()
        if stream is not None:
            means.record_stream(stream)
            ranks.record_stream(stream)
        if first:
            moved += flags.numel() * flags.element_size()
            if stream is not None:
                flags.record_stream(stream)
        self._close_batch(stream)
        if self._summary is not None:
            _add(self._summary, _D2H, moved)

    def finish(self) -> None:
        """Wait for all pending copies to complete. Repeated calls are safe."""
        stream = self._stream
        if stream is None:
            return
        # One event covers all copies queued on this stream so far.
        event = torch.cuda.Event()
        event.record(stream)
        event.synchronize()
        self._pending.clear()


class _NullContext:
    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


# transfer buffer set


class TransferBufferSet:
    """The device buffers that receive in-context keys and values."""

    __slots__ = ("_buffers", "_calls", "_selected", "_sizes", "_tokens")

    def __init__(self) -> None:
        self._buffers: tuple[torch.Tensor, ...] = ()
        self._sizes: tuple[int, ...] = ()
        self._tokens: list[Any] = []
        self._calls = 0
        self._selected = -1

    @property
    def has_buffers(self) -> bool:
        return bool(self._buffers)

    @property
    def buffers(self) -> tuple[torch.Tensor, ...]:
        """Zero, one or two one-dimensional ``uint8`` device tensors."""
        return self._buffers

    @property
    def prefix_sizes(self) -> tuple[int, ...]:
        """Batched layer sizes remembered by the last :meth:`note_record_sizes` (empty before)."""
        return self._sizes

    def note_record_sizes(self, records: Sequence[ContextRecord]) -> None:
        records = list(records)
        if not records:
            raise ValueError("note_record_sizes needs at least one record")
        units = len(records)
        self._sizes = tuple(
            _layout(_field_sizes(tensors), units)[1] for _, tensors in records[0].layers
        )

    def capacities(
        self,
        units: int,
        context_size: int,
        key_widths: Sequence[int],
        element_size: int,
        *,
        builds: bool,
    ) -> tuple[int, ...]:
        widths = [_as_int(w) for w in key_widths]
        unit = 2 * _as_int(units) * _as_int(context_size) * _as_int(element_size)
        sizes = [unit * w for w in widths]
        largest = max(sizes)
        if not builds:
            return (largest,)
        even, odd = _parity_maxima([*self._sizes, *sizes])
        return (max(largest, even), max(largest, odd))

    def allocate(self, capacities: Sequence[int], device: torch.device | str) -> None:
        sizes = [_as_int(c) for c in capacities]
        dev = resolve_device(device)
        self._buffers = tuple(torch.empty(c, dtype=torch.uint8, device=dev) for c in sizes)
        self._tokens = [None] * len(sizes)

    def next_destinations(
        self,
        shape: Sequence[int],
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(key view, value view)`` of the next buffer; ``RuntimeError`` when they do not fit."""
        buffers = self._buffers
        if not buffers:
            raise RuntimeError("next_destinations called before allocate")
        index = self._calls % len(buffers)
        self._calls += 1
        self._selected = index
        shape = tuple(int(s) for s in shape)
        count = 1
        for extent in shape:
            count *= extent
        half = count * dtype.itemsize
        buffer = buffers[index]
        if 2 * half > buffer.numel():
            raise RuntimeError(
                f"transfer destinations of {2 * half} bytes exceed buffer {index} of {buffer.numel()} bytes"
            )
        token = self._tokens[index]
        if token is not None:
            torch.cuda.current_stream(buffer.device).wait_event(token)
            self._tokens[index] = None
        keys = buffer[:half].view(dtype).view(shape)
        values = buffer[half : 2 * half].view(dtype).view(shape)
        return keys, values

    def note_copy(self, token: Any) -> None:
        if self._selected < 0:
            raise RuntimeError("note_copy called before next_destinations")
        self._tokens[self._selected] = token


# record reader


class _Plan:
    """Placement of every layer of a group of records in the two buffers."""

    __slots__ = ("identities", "moved", "outputs", "sources", "targets", "units")

    def __init__(self, records: Sequence[ContextRecord], buffers: Sequence[torch.Tensor]) -> None:
        units = len(records)
        self.units = units
        first = records[0].layers
        self.identities: list[LayerId] = []
        #: per layer: delivered fields (B, ...)
        self.outputs: list[tuple[torch.Tensor, ...]] = []
        #: per layer: flat list of per-record destination views, field-major
        self.targets: list[list[torch.Tensor]] = []
        #: per layer: bytes reported to the host-to-device counter
        self.moved: list[int] = []
        for position, (identity, tensors) in enumerate(first):
            buffer = buffers[position % _READER_BUFFERS]
            offsets, _ = _layout(_field_sizes(tensors), units)
            fields = []
            targets = []
            moved = 0
            for offset, tensor in zip(offsets, tensors):
                view = _place(buffer, offset, (units, *tensor.shape[1:]), tensor.dtype)
                fields.append(view)
                targets.extend(view[b : b + 1] for b in range(units))
                moved += units * tensor.numel() * tensor.element_size()
            self.identities.append(identity)
            self.outputs.append(tuple(fields))
            self.targets.append(targets)
            self.moved.append(moved)
        self.sources: list[list[torch.Tensor]] = []

    def bind(self, records: Sequence[ContextRecord]) -> list[list[torch.Tensor]]:
        """Collect the source tensors for each layer in the order of ``targets``."""
        per_record = [r.layers for r in records]
        units = self.units
        bound = []
        for position in range(len(self.identities)):
            width = len(per_record[0][position][1])
            bound.append([per_record[b][position][1][j] for j in range(width) for b in range(units)])
        return bound


class RecordReader:
    """Delivers record layers on the device."""

    __slots__ = (
        "_buffers",
        "_bytes",
        "_cuda",
        "_device",
        "_done",
        "_plans",
        "_ready",
        "_records",
        "_release",
        "_stream",
        "_used",
    )

    def __init__(
        self,
        records: Sequence[ContextRecord],
        device: torch.device | str,
        *,
        buffers: Sequence[torch.Tensor] | None = None,
    ) -> None:
        """Initialize the reader and validate any supplied transfer buffers."""
        records = tuple(records)
        if not records:
            raise ValueError("a reader needs at least one record")
        needed = _parity_maxima(_record_layer_sizes(records))
        dev = resolve_device(device)
        if buffers is None:
            own = tuple(torch.empty(c, dtype=torch.uint8, device=dev) for c in needed)
        else:
            if isinstance(buffers, torch.Tensor):
                raise ValueError("buffers must be a sequence of exactly two device tensors")
            given = tuple(buffers)
            if len(given) != _READER_BUFFERS:
                raise ValueError(f"a reader needs exactly two buffers, got {len(given)}")
            for p, (buffer, need) in enumerate(zip(given, needed)):
                size = buffer.numel() * buffer.element_size()
                if size < need:
                    raise ValueError(f"buffer {p} holds {size} bytes, the records need {need}")
            own = given
        self._buffers: tuple[torch.Tensor, ...] = own
        self._bytes = tuple(_byte_view(b) for b in own)
        self._device = dev
        self._cuda = dev.type == "cuda"
        self._records = records
        self._stream = torch.cuda.Stream(device=dev) if self._cuda else None
        if self._stream is not None:
            for buffer in self._bytes:
                buffer.record_stream(self._stream)
        self._plans: dict[int, _Plan] = {}
        self._ready = [torch.cuda.Event(), torch.cuda.Event()] if self._cuda else []
        self._release = [torch.cuda.Event(), torch.cuda.Event()] if self._cuda else []
        self._done = torch.cuda.Event() if self._cuda else None
        self._used = False

    @property
    def buffers(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._buffers  # type: ignore[return-value]

    def _plan(self, group: tuple[ContextRecord, ...]) -> _Plan:
        units = len(group)
        plan = self._plans.get(units)
        if plan is None:
            if units < 1:
                raise ValueError("a replay needs at least one record")
            needed = _parity_maxima(_record_layer_sizes(group))
            for p, (buffer, need) in enumerate(zip(self._bytes, needed)):
                if buffer.numel() < need:
                    raise ValueError(f"buffer {p} holds {buffer.numel()} bytes, the records need {need}")
            plan = _Plan(group, self._bytes)
            self._plans[units] = plan
        return plan

    def replay(
        self,
        records: Sequence[ContextRecord] | None = None,
        *,
        summary: Summary | None = None,
    ) -> Iterator[tuple[LayerId, tuple[torch.Tensor, ...]]]:
        """Iterate the layers in record order."""
        group = self._records if records is None else tuple(records)
        plan = self._plan(group)
        if self._cuda:
            return self._run(plan, plan.bind(group), summary)
        return self._run_host(plan, plan.bind(group), summary)

    def _run(
        self,
        plan: _Plan,
        sources: list[list[torch.Tensor]],
        summary: Summary | None,
    ) -> Iterator[tuple[LayerId, tuple[torch.Tensor, ...]]]:
        stream = self._stream
        assert stream is not None
        caller = torch.cuda.current_stream(self._device)
        ready = self._ready
        release = self._release
        targets = plan.targets
        moved = plan.moved
        count = len(targets)
        self._used = True
        stream.wait_stream(caller)
        if summary is not None:
            summary[_SIZES] = [b.numel() for b in self._bytes]
            summary[_COUNT] = _READER_BUFFERS

        def issue(position: int) -> None:
            with torch.cuda.stream(stream):
                for target, source in zip(targets[position], sources[position]):
                    target.copy_(source, non_blocking=True)
            ready[position & 1].record(stream)
            if summary is not None:
                _add(summary, _H2D, moved[position])

        issue(0)
        if count > 1:
            issue(1)
        identities = plan.identities
        outputs = plan.outputs
        position = 0
        holding = False
        try:
            while True:
                slot = position & 1
                caller.wait_event(ready[slot])
                holding = True
                yield identities[position], outputs[position]
                holding = False
                release[slot].record(caller)
                following = position + 2
                if following < count:
                    stream.wait_event(release[slot])
                    issue(following)
                position += 1
                if position >= count:
                    return
        finally:
            if holding:
                release[position & 1].record(caller)

    def _run_host(
        self,
        plan: _Plan,
        sources: list[list[torch.Tensor]],
        summary: Summary | None,
    ) -> Iterator[tuple[LayerId, tuple[torch.Tensor, ...]]]:
        self._used = True
        if summary is not None:
            summary[_SIZES] = [b.numel() for b in self._bytes]
            summary[_COUNT] = _READER_BUFFERS
        count = len(plan.targets)

        def issue(position: int) -> None:
            for target, source in zip(plan.targets[position], sources[position]):
                target.copy_(source)
            if summary is not None:
                _add(summary, _H2D, plan.moved[position])

        issue(0)
        if count > 1:
            issue(1)
        for position in range(count):
            yield plan.identities[position], plan.outputs[position]
            if position + 2 < count:
                issue(position + 2)

    def finish(self) -> None:
        """Return when every issued copy and the covered caller work have completed."""
        if not self._used or self._stream is None:
            return
        done = self._done
        assert done is not None
        done.record(self._stream)
        done.synchronize()
        for event in self._release:
            event.synchronize()
