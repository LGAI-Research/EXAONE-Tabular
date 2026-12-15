"""Estimate peak device memory for in-context attention blocks."""

from __future__ import annotations

import enum
import functools
import os
import re
from collections.abc import Sequence
from typing import Any, NamedTuple

from exaonetabular._inference.common import BlockDescriptor, BoundModel, HardwareFacts
from exaonetabular._inference.planning.intsearch import segment_bytes

__all__ = [
    "LimitingPhase",
    "PeakRecord",
    "RemainingKind",
    "RemainingRecord",
    "block_peak",
    "block_peak_for",
    "clear_peak_memo",
    "largest_remaining",
    "largest_remaining_for",
    "min_query_projection",
    "read_hardware_facts",
]


class LimitingPhase(enum.IntEnum):
    """Phase of an attention block with the highest estimated memory use."""

    PHASE_1 = 1  # Query normalization and per-head statistics
    PHASE_2 = 2  # Context normalization
    PHASE_3 = 3  # Key/value projection and BLAS workspace
    PHASE_4 = 4  # Key normalization with projected keys and values
    PHASE_5 = 5  # Per-head scaling
    PHASE_6 = 6  # Attention kernel workspace
    PHASE_7 = 7  # Attention output projection and BLAS workspace
    PHASE_8 = 8  # Feed-forward expansion and BLAS workspace
    PHASE_9 = 9  # Feed-forward hidden activations


class RemainingKind(enum.IntEnum):
    """Operation that requires the most memory among the remaining steps."""

    LABEL = 1
    HEAD = 2
    ATTENTION = 3
    PROJECTION = 4


class PeakRecord(NamedTuple):
    """Peak memory and workspace estimates in bytes for one attention block."""

    peak_bytes: int
    projection_peak_bytes: int
    min_query_projection_bytes: int
    kernel_workspace_bytes: int
    limiting_phase: LimitingPhase


class RemainingRecord(NamedTuple):
    """Largest remaining memory requirement and the operation that determines it."""

    bytes: int
    kind: RemainingKind
    #: Zero-based block index for attention and projection, or ``None`` for other operations.
    block: int | None
    query_size: int


_MIB = 1 << 20

_MEMO_CAPACITY = 16384
# Planning reserve for Torch builds that do not expose the workspace sizes.
_BLAS_WORKSPACE_FALLBACK = 64 * _MIB

# Index phases by their one-based ordinals to avoid repeated enum lookups.
_PHASES: tuple[LimitingPhase, ...] = (LimitingPhase.PHASE_1, *LimitingPhase)

_KIND_LABEL = RemainingKind.LABEL
_KIND_HEAD = RemainingKind.HEAD
_KIND_ATTENTION = RemainingKind.ATTENTION
_KIND_PROJECTION = RemainingKind.PROJECTION


def _seg(x: int) -> int:
    return segment_bytes(x) if x > 0 else 0


@functools.lru_cache(maxsize=_MEMO_CAPACITY)
def block_peak(
    B: int,
    R: int,
    S: int,
    W: int,
    V: int,
    H: int,
    D: int,
    F: int,
    u: int,
    w: int,
    P: int,
    L: int,
    raw_context: bool,
) -> PeakRecord:
    """Estimate the peak bytes for B batches, R query rows and S context rows.

    W, V, H, D, F, u and w follow BlockDescriptor. P counts CUDA streaming
    multiprocessors and L gives the BLAS workspace size in bytes. A block
    with raw context must project keys and values before attention.
    """
    element_bytes, weight_bytes = u, w
    sm_count, workspace_bytes = P, L
    seg = _seg

    BS = B * S
    BR = B * R
    query_elements = BR * W
    context_elements = BS * W
    kv_elements = BS * V
    hidden_elements = BR * F
    G = V // D
    query_bytes = seg(element_bytes * query_elements)
    kv_bytes = seg(2 * element_bytes * kv_elements)
    context_bytes = seg(element_bytes * context_elements)
    workspace_segment = seg(workspace_bytes)
    key_norm_bytes = (
        kv_bytes + 2 * seg(4 * kv_elements) + seg(4 * BS * G) + seg(element_bytes * kv_elements)
    )
    if element_bytes != weight_bytes:
        cast_kv = seg((2 * W * V + 2 * V) * element_bytes)
        cast_out = seg((W * W + W) * element_bytes)
        cast_ff = seg((W * F + F) * element_bytes)
    else:
        cast_kv = cast_out = cast_ff = 0
    context_norm_bytes = 2 * seg(4 * context_elements) + seg(4 * BS) + context_bytes

    if raw_context:
        live_context = context_bytes
        live_kv = kv_bytes
        base = live_context + query_bytes + kv_bytes + seg(element_bytes * kv_elements)
    else:
        live_context = 0
        live_kv = 0
        base = query_bytes

    if D <= 64:
        n = 256
        m = 32
    elif D <= 128:
        n = 128
        m = 32
    else:
        n = 64
        m = 64
    splits = -(-S // n)
    if 2 * sm_count < splits:
        splits = 2 * sm_count
    if splits > 128:
        splits = 128
    BH = B * H
    split_rows = 64 * ((((8 * sm_count + 4) // 5) - 1) // BH)
    if R < split_rows:
        split_rows = R
    partials = BH * split_rows * splits if splits > 1 else 0
    kernel_workspace = (
        seg(4 * partials) + seg(4 * partials * (-(-D // m) * m)) + seg(4 * BH * R)
    )
    if D % 8:
        D8 = -(-D // 8) * 8
        kernel_workspace += (
            2 * seg(element_bytes * BR * H * D8) + 2 * seg(element_bytes * BS * G * D8)
        )

    # Compare live segments in execution order. Ties keep the first phase.
    peak = (
        live_context + live_kv + 2 * seg(4 * query_elements) + seg(4 * BR * H)
        + seg(element_bytes * query_elements) + query_bytes
    )
    phase = 1
    if raw_context:
        r = context_norm_bytes
        if r > peak:
            peak = r
            phase = 2
        r = query_bytes + live_context + kv_bytes + cast_kv + workspace_segment
        if r > peak:
            peak = r
            phase = 3
        r = query_bytes + live_context + key_norm_bytes
        if r > peak:
            peak = r
            phase = 4
    common = base + 3 * query_bytes
    r = common + seg(H * element_bytes)
    if r > peak:
        peak = r
        phase = 5
    r = common + kernel_workspace
    if r > peak:
        peak = r
        phase = 6
    r = common + cast_out + workspace_segment
    if r > peak:
        peak = r
        phase = 7
    hidden_bytes = seg(element_bytes * hidden_elements)
    r = 2 * query_bytes + hidden_bytes + cast_ff + workspace_segment
    if r > peak:
        peak = r
        phase = 8
    r = query_bytes + 2 * hidden_bytes
    if r > peak:
        peak = r
        phase = 9

    projection = context_bytes + cast_kv + workspace_segment + kv_bytes
    if context_norm_bytes > projection:
        projection = context_norm_bytes
    if key_norm_bytes > projection:
        projection = key_norm_bytes

    return PeakRecord(peak, projection, R * W * element_bytes, kernel_workspace, _PHASES[phase])


def clear_peak_memo() -> None:
    """Clear cached memory estimates for attention blocks."""
    block_peak.cache_clear()


_torch: Any = None


def _tensor_library() -> Any:
    global _torch
    lib = _torch
    if lib is None:
        import torch as lib  # noqa: PLC0415 - only needed for the hardware facts

        _torch = lib
    return lib


def _facts(device: object) -> tuple[int, int]:
    """Read the multiprocessor count and the larger of the cuBLAS and cuBLASLt workspaces in bytes."""
    lib = _tensor_library()
    sm_count = lib.cuda.get_device_properties(device).multi_processor_count
    backend = lib.backends.cuda
    cublas_config = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
    cublas_override = 1024 * sum(
        int(size) * int(count) for size, count in re.findall(r":(\d+):(\d+)", cublas_config)
    )
    lt_config = os.environ.get("CUBLASLT_WORKSPACE_SIZE", "")
    cublaslt_override = 1024 * int(lt_config) if lt_config.isascii() and lt_config.isdigit() else 0
    blas_bytes = _workspace_size(backend, "cublas", cublas_override)
    blaslt_bytes = _workspace_size(backend, "cublaslt", cublaslt_override)
    return sm_count, max(blas_bytes, blaslt_bytes)


def _workspace_size(backend: Any, name: str, configured: int) -> int:
    query = getattr(backend, name + "_workspace_size", None)
    if query is not None:
        try:
            return int(query())
        except (AttributeError, NotImplementedError):
            pass
    generic = getattr(backend, "blas_workspace_size", None)
    if generic is not None:
        try:
            return int(generic(backend=name))
        except (AttributeError, NotImplementedError):
            pass
    return max(_BLAS_WORKSPACE_FALLBACK, configured)


def read_hardware_facts(device: object) -> HardwareFacts:
    """Read the current CUDA device properties and BLAS workspace size for memory planning."""
    sm_count, workspace_bytes = _facts(device)
    return HardwareFacts(int(sm_count), int(workspace_bytes))


def block_peak_for(
    model: BoundModel,
    block: int,
    B: int,
    R: int,
    S: int,
    raw_context: bool,
    *,
    hardware: HardwareFacts | None = None,
) -> PeakRecord:
    """Calculate peak memory for the selected context block of a loaded model."""
    W, V, H, D, F, u, w = model.dims.context_blocks[block]
    if hardware is None:
        P, L = _facts(model.device)
    else:
        P, L = hardware
    return block_peak(B, R, S, W, V, H, D, F, u, w, P, L, raw_context)


def min_query_projection(model: BoundModel, block: int, R: int) -> int:
    """Return the minimum bytes needed to project the query rows in this context block."""
    descriptor = model.dims.context_blocks[block]
    return R * descriptor[0] * descriptor[5]


# Keep a reference to the last immutable block tuple so its identity remains valid.
_last_plan: tuple[object, tuple[tuple[int, tuple[int, ...], bool], ...]] | None = None


def _visiting_plan(
    blocks: Sequence[BlockDescriptor],
) -> tuple[tuple[int, tuple[int, ...], bool], ...]:
    """Deduplicate the earlier block shapes and handle the final block separately."""
    global _last_plan
    cached = _last_plan
    if cached is not None and cached[0] is blocks:
        return cached[1]
    last = len(blocks) - 1
    seen: set[tuple[int, ...]] = set()
    plan: list[tuple[int, tuple[int, ...], bool]] = []
    for position, descriptor in enumerate(blocks):
        key = tuple(descriptor)
        if position == last:
            plan.append((position, key, True))
        elif key not in seen:
            seen.add(key)
            plan.append((position, key, False))
    result = tuple(plan)
    if type(blocks) is tuple:
        _last_plan = (blocks, result)
    return result


def largest_remaining(
    blocks: Sequence[BlockDescriptor],
    C: int,
    W0: int,
    S: int,
    query_sizes: Sequence[int],
    B: int,
    T: int,
    *,
    replay: bool,
    build: bool,
    destinations_exist: bool,
    attention_included: bool,
    P: int,
    L: int,
) -> RemainingRecord:
    """Calculate the largest remaining memory requirement from explicit dimensions."""
    plan = _visiting_plan(blocks)
    peak_of = block_peak

    best_bytes = 0 if replay else 20 * B * S * W0
    best_kind = _KIND_LABEL
    best_block: int | None = None
    best_q = max(query_sizes)

    head_row = 16 * B * (3 * W0 + C)
    head_per_q = 4 * B * C
    for q in query_sizes:
        head = head_row * q
        alt = head_per_q * q + head_row
        if alt < head:
            head = alt
        if head > best_bytes:
            best_bytes = head
            best_kind = _KIND_HEAD
            best_block = None
            best_q = q
        n_inner = q if replay else S + q
        for position, (W, V, H, D, F, u, w), is_last in plan:
            n = q if is_last else n_inner
            whole = n <= T and not build
            record = peak_of(
                B,
                T if T < n else n,
                S,
                W,
                V,
                H,
                D,
                F,
                u,
                w,
                P,
                L,
                whole and not replay,
            )
            if replay or whole:
                if not attention_included:
                    continue
                cand = record[0]
                kind = _KIND_ATTENTION
            else:
                a = record[0]
                if not destinations_exist:
                    a += 2 * _seg(u * B * S * V)
                projection = record[1]
                if attention_included and projection <= a:
                    cand = a
                    kind = _KIND_ATTENTION
                else:
                    cand = projection
                    kind = _KIND_PROJECTION
            if cand > best_bytes:
                best_bytes = cand
                best_kind = kind
                best_block = position
                best_q = q

    return RemainingRecord(best_bytes, best_kind, best_block, best_q)


def largest_remaining_for(
    model: BoundModel,
    S: int,
    query_sizes: Sequence[int],
    B: int,
    T: int,
    *,
    replay: bool,
    build: bool,
    destinations_exist: bool,
    attention_included: bool,
    hardware: HardwareFacts | None = None,
) -> RemainingRecord:
    """Calculate the largest remaining memory requirement of a loaded model."""
    dims = model.dims
    if hardware is None:
        P, L = _facts(model.device)
    else:
        P, L = hardware
    return largest_remaining(
        dims.context_blocks,
        dims.head_outputs,
        dims.row_width,
        S,
        query_sizes,
        B,
        T,
        replay=replay,
        build=build,
        destinations_exist=destinations_exist,
        attention_included=attention_included,
        P=P,
        L=L,
    )
