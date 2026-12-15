"""Choose context-attention sub-batch sizes that fit the device budget."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch

from exaonetabular._inference import common as _common
from exaonetabular._inference.common import (
    BoundModel,
    BudgetLike,
    ChunkAction,
    FailureKey,
    HardwareFacts,
    Summary,
    UnitBatchState,
)
from exaonetabular._inference.planning import budget as _budget
from exaonetabular._inference.planning import peak as _peak

__all__ = ["BufferHolder", "ChunkRecord", "decide_sub_batch", "tile_search"]

_SK = _common.SummaryKey
_STAGE = _common.Stage
_GUARD = _common.Guard

DECISION_SELECTED = "selected"
DECISION_REUSED = "reused"

#: Additional fields for tile decisions and memory refusals.
REPORT_DECISION = "decision"
REPORT_FREE = "free_bytes"
REPORT_RESERVED = "reserved_bytes"
REPORT_ALLOCATED = "allocated_bytes"
REPORT_PROJECTED = "projected_bytes"
REPORT_ATTENTION_WORKSPACE = "attention_workspace_bytes"
REPORT_PROJECTION_WORKSPACE = "projection_workspace_bytes"
REFUSAL_ROW_RANGE = "row_range"
REFUSAL_QUERY_SIZE = "limiting_chunk_size"
REFUSAL_LAYER = "layer_index"

_REPORT_WINDOW = 2
_ROW_ELEMENT_SIZE = 4
_KV_FACTOR = 2


def _bisect(lo: int, hi: int, ok: Callable[[int], object]) -> int:
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if ok(mid):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def tile_search(
    maximum: int,
    chunk_sizes: Sequence[int],
    context_size: int,
    reuse: bool,
    predicate: Callable[[int], object],
) -> int:
    """Find the largest feasible tile size, or return zero if none fits."""
    top = int(maximum)
    if top < 1:
        return 0
    if reuse:
        if predicate(top):
            return top
        return _bisect(1, top - 1, predicate)
    S = int(context_size)
    points = {1, top + 1}
    for size in set(chunk_sizes):
        q = int(size)
        for v in (q, S + q):
            if 1 <= v <= top:
                points.add(v)
                points.add(v + 1)
    cuts = sorted(points)
    for k in range(len(cuts) - 2, -1, -1):
        found = _bisect(cuts[k], cuts[k + 1] - 1, predicate)
        if found:
            return found
    return 0


@dataclass(kw_only=True)
class ChunkRecord:
    """Transfer buffers and tile selection for one unit batch and query chunk."""

    #: Transfer buffer sizes in bytes, in holder order.
    buffer_sizes: list[int] = field(default_factory=list)
    #: Number of rows selected for each context attention tile.
    sub_batch: int | None = None
    report: dict[str, Any] | None = None


class BufferHolder(Protocol):
    """Interface for allocating and inspecting transfer buffers."""

    @property
    def buffers(self) -> Sequence[torch.Tensor]: ...

    @property
    def prefix_sizes(self) -> Sequence[int]: ...

    def allocate(self, capacities: Sequence[int], device: Any) -> None: ...


def _release_cached_blocks(device: Any) -> None:
    """Free the allocator's cached unused blocks on ``device``."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    kind = dev.type
    if kind == "cuda":
        index = dev.index
        if index is None or index == torch.cuda.current_device():
            torch.cuda.empty_cache()
        else:
            with torch.cuda.device(index):
                torch.cuda.empty_cache()
    elif kind == "mps":  # pragma: no cover - other accelerator back-ends
        torch.mps.empty_cache()
    elif kind == "xpu":  # pragma: no cover
        torch.xpu.empty_cache()


def _distinct(sizes: Sequence[int]) -> tuple[int, ...]:
    """Distinct sizes in order of first occurrence."""
    return tuple(dict.fromkeys(int(s) for s in sizes))


def _buffer_capacities(
    prefix_sizes: Sequence[int],
    layer_sizes: Sequence[int],
    build: bool,
) -> list[int]:
    s_max = max(layer_sizes)
    if not build:
        return [s_max]
    sequence = [int(x) for x in prefix_sizes]
    sequence.extend(layer_sizes)
    even = sequence[0::2]
    odd = sequence[1::2]
    return [
        max(s_max, max(even) if even else 0),
        max(s_max, max(odd) if odd else 0),
    ]


def _buffer_sizes(holder: BufferHolder) -> list[int]:
    return [int(b.numel()) * int(b.element_size()) for b in holder.buffers]


def _refusal_stage(kind: Any, layer: int | None) -> str:
    """Return the stage label to include in the memory refusal report."""
    if layer is not None:
        return _common.stage_label(_STAGE.CONTEXT, layer)
    if kind == _peak.RemainingKind.HEAD:
        return _STAGE.HEAD
    if kind == _peak.RemainingKind.LABEL:
        return _STAGE.CONTEXT_LABEL
    return _common.stage_label(_STAGE.CONTEXT, layer)  # pragma: no cover - kinds without layer


def _basis_label(basis: Any) -> Any:
    value = getattr(basis, "value", basis)
    return value if isinstance(value, (str, int)) else str(value)


def decide_sub_batch(
    *,
    model: BoundModel,
    budget: BudgetLike,
    state: UnitBatchState,
    chunk: ChunkRecord,
    summary: Summary,
    holder: BufferHolder,
    context_size: int,
    units: int,
    projected_rows: int,
    row_width: int,
    chunk_sizes: Sequence[int],
    chunk_index: int,
    row_range: tuple[int, int],
    action: ChunkAction,
    hardware: HardwareFacts | None = None,
) -> int:
    """Choose and record the tile size for one forward pass."""
    stored = state.sub_batch
    reference = state.reference_total
    if (stored is None) != (reference is None):
        raise ValueError(
            "unit-batch state must carry both a stored tile and a reference total, or neither"
        )
    first = stored is None
    S = int(context_size)
    B = int(units)
    P = int(projected_rows)
    start, stop = int(row_range[0]), int(row_range[1])
    q_c = stop - start
    sizes = [int(s) for s in chunk_sizes]
    build = action is ChunkAction.BUILD

    dims = model.dims
    blocks = dims.context_blocks
    N = len(blocks)
    e = int(dims.context_element_size)
    device = model.device

    rem_fn = _peak.largest_remaining_for
    attention_kind = _peak.RemainingKind.ATTENTION

    _release_cached_blocks(device)
    hw = hardware if hardware is not None else _peak.read_hardware_facts(device)
    reading = budget.read()
    avail = budget.usable(reading)

    rho = action is ChunkAction.REPLAY
    q_max = max(sizes)
    M = q_max + S if (not rho and N > 1) else q_max

    if build:
        own_sizes: tuple[int, ...] = (q_c,)
        follow = _distinct(sizes[1:]) if len(sizes) > 1 else (1,)
    else:
        own_sizes = _distinct(sizes) if first else (q_c,)
        follow = ()

    owned = len(holder.buffers) > 0
    cache: dict[tuple[int, bool], Any] = {}

    def req(t: int, att: bool = True) -> Any:
        key = (t, att)
        hit = cache.get(key)
        if hit is not None:
            return hit
        if build:
            x = rem_fn(
                model,
                S,
                own_sizes,
                B,
                t,
                replay=False,
                build=True,
                destinations_exist=owned,
                attention_included=att,
                hardware=hw,
            )
            y = rem_fn(
                model,
                S,
                follow,
                B,
                t,
                replay=True,
                build=False,
                destinations_exist=owned,
                attention_included=att,
                hardware=hw,
            )
            res = x if x.bytes >= y.bytes else y
        else:
            res = rem_fn(
                model,
                S,
                own_sizes,
                B,
                t,
                replay=rho,
                build=False,
                destinations_exist=owned,
                attention_included=att,
                hardware=hw,
            )
        cache[key] = res
        return res

    if not rho and not owned:
        if build:
            needed = True
        else:
            target = M if first else int(stored)  # type: ignore[arg-type]
            if target < M:
                needed = True
            elif first:
                needed = req(target).bytes > avail
            else:
                needed = False
        if needed:
            layer_sizes = [_KV_FACTOR * B * S * int(blk.V) * e for blk in blocks]
            capacities = _buffer_capacities(holder.prefix_sizes, layer_sizes, build)
            total = sum(capacities)
            summary[_SK.AVAILABLE_BYTES] = avail
            summary[_SK.REQUIRED_BYTES] = total
            summary[_SK.REQUIREMENT_KIND] = _common.REQUIREMENT_KIND_BUFFERS
            summary[_SK.STAGE] = _STAGE.CONTEXT_BUFFERS
            summary[_SK.GUARD] = _GUARD.CONTEXT_BUFFERS
            execution = _budget.context_budget(budget, _GUARD.CONTEXT_BUFFERS)
            execution.guard(_budget.Requirement(total), _GUARD.CONTEXT_BUFFERS)
            holder.allocate(capacities, device)
            reading = budget.read()
            avail = budget.usable(reading)
            owned = len(holder.buffers) > 0
            cache.clear()

    chunk.buffer_sizes = _buffer_sizes(holder)

    if first:
        budget_now = avail
        L = tile_search(M, sizes, S, rho, lambda t: req(t).bytes <= budget_now)
    else:
        L = int(stored)  # type: ignore[arg-type]
    L1 = L if L >= 1 else 1

    final = req(L1)
    n1, k1, i1, z1 = final.bytes, final.kind, final.block, final.query_size
    relaxed: tuple[int, int, Any] | None = None
    anchored = None
    if first or k1 != attention_kind:
        n, k, i, z, a_star = n1, k1, i1, z1, avail
    elif n1 <= avail:
        n, k, i, z = n1, k1, i1, z1
        a_star = budget.grant(int(reference)).usable(reading)  # type: ignore[arg-type]
    else:
        alt = req(L1, False)
        if alt.bytes > avail:
            n, k, i, z, a_star = alt.bytes, alt.kind, alt.block, alt.query_size, avail
        else:
            anchored = budget.grant(int(reference))  # type: ignore[arg-type]
            a_ref = anchored.usable(reading)
            if n1 <= a_ref:
                n, k, i, z, a_star = n1, k1, i1, z1, a_ref
            else:
                rows1 = z1 if (rho or i1 == N - 1) else S + z1
                lo = min(L1, rows1) * int(blocks[i1].W) * e
                n_relaxed, a_relaxed, basis = budget.fallback(lo, n1, reading)
                n, k, i, z = int(n_relaxed), k1, i1, z1
                a_star = int(a_relaxed)
                relaxed = (n1, lo, basis)
    n = int(n)
    a_star = int(a_star)
    refused = L == 0 or n > a_star

    chunk.sub_batch = L1
    summary[_SK.SUB_BATCH] = L1
    summary[_SK.REQUIRED_BYTES] = n
    summary[_SK.STAGE] = _STAGE.CONTEXT_ENTRY
    summary[_SK.GUARD] = _GUARD.CONTEXT_ENTRY

    if refused or int(chunk_index) < _REPORT_WINDOW:
        report: dict[str, Any] = {
            _SK.SUB_BATCH: L1,
            REPORT_DECISION: DECISION_SELECTED if first else DECISION_REUSED,
            REPORT_FREE: int(reading.free),
            REPORT_RESERVED: int(reading.reserved),
            REPORT_ALLOCATED: int(reading.used),
            _SK.REQUIRED_BYTES: n,
            _SK.AVAILABLE_BYTES: a_star,
            REPORT_PROJECTED: B * P * int(row_width) * _ROW_ELEMENT_SIZE,
        }
        if relaxed is not None:
            report[_SK.ATTENTION_UPPER_BYTES] = int(relaxed[0])
            report[_SK.ATTENTION_MINIMUM_BYTES] = int(relaxed[1])
            report[_SK.BASIS] = _basis_label(relaxed[2])
        if i is not None:
            rows = z if (rho or i == N - 1) else S + z
            whole = (not rho) and (not build) and rows <= L1
            peak = _peak.block_peak_for(
                model,
                i,
                B,
                min(L1, rows),
                S,
                whole,
                hardware=hw,
            )
            report[_SK.PEAK_MODEL] = _common.PEAK_MODEL_STRICT
            report[_SK.LIMITING_PHASE] = int(peak.limiting_phase)
            report[REPORT_ATTENTION_WORKSPACE] = int(peak.kernel_workspace_bytes)
            report[REPORT_PROJECTION_WORKSPACE] = int(peak.projection_peak_bytes)
        if refused:
            detail = {
                REFUSAL_ROW_RANGE: [start, stop],
                REFUSAL_QUERY_SIZE: int(z),
                _SK.REQUIREMENT_KIND: int(k),
                REFUSAL_LAYER: None if i is None else int(i),
                _SK.STAGE: _refusal_stage(k, i),
                _SK.REQUIRED_BYTES: n,
                _SK.AVAILABLE_BYTES: a_star,
            }
            report[_SK.REFUSAL] = detail
        chunk.report = report

    if refused:
        summary[_SK.REFUSAL] = dict(detail)
        # Preserve the reading used for this decision before the pass unwinds.
        summary[_SK.FAILURE] = {
            FailureKey.FREE_BYTES: int(reading.free),
            FailureKey.MARGIN_DRIFT: 0 if anchored is None else anchored.credit(reading),
        }
        summary[_SK.STAGE] = detail[_SK.STAGE]
        summary[_SK.REQUIREMENT_KIND] = detail[_SK.REQUIREMENT_KIND]
        summary[_SK.AVAILABLE_BYTES] = a_star
        if relaxed is not None:
            summary[_SK.ATTENTION_UPPER_BYTES] = int(relaxed[0])
            summary[_SK.ATTENTION_MINIMUM_BYTES] = int(relaxed[1])
            summary[_SK.BASIS] = _basis_label(relaxed[2])
        raise _budget.ResourceError(_GUARD.CONTEXT_ENTRY, n, 0, a_star, a_star)

    if first:
        state.sub_batch = int(L)
        state.reference_total = int(reading.free) + int(reading.reserved)
    return int(L)
