"""Select context rows for the ensemble and each of its members.

For classification, map labels to consecutive codes in ascending order
and count the rows in each class. Use a counting pass for integer and
boolean labels with a small range and a sort-based method otherwise.

When ``2 S < n``, draw a stratified pool of ``2 S`` rows. Otherwise the pool
contains all rows. Group the pool by class and draw a stratified subset
of size ``S`` for each member. Reading the resulting masks with
``flatnonzero`` gives the selected positions in ascending order.

For large subsets, draw without replacement once per class and member.
For many small subsets, apply Floyd's algorithm across member and class
pairs. When the requested subset is larger than half the class, draw its
complement and invert the mask.

For regression, sample uniformly without using the targets.
"""

from __future__ import annotations

import hashlib
import operator
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple

import numpy as np

__all__ = ["Selection", "member_digests", "select_context_rows", "select_regression_rows"]

_POOL_FACTOR = 2
#: extra word mixed into the seed so that this unit's stream is its own
_STREAM_WORD = 0x5E1EC7
#: largest value span (relative to ``n``) for which integer classes are found by counting
_SPAN_PER_ROW = 4
_SPAN_FLOOR = 1 << 16

# Cost model (seconds) for choosing between the two subset-drawing methods.
#: fixed cost of one library partial draw (one member, one class)
_CALL_COST = 4.0e-6
#: cost per drawn element of the library draw (including mark scatter)
_CALL_ELEM = 1.2e-8
#: cost per population element of the library draw when it shuffles a tail
_CALL_POP = 1.0e-9
#: fixed cost of one vectorised Floyd step (over all active pairs)
_STEP_COST = 4.0e-5
#: cost per drawn element of the vectorised Floyd draw
_STEP_ELEM = 4.5e-8
#: digests: largest number of hashing threads, and the input size from which threads pay off
_HASH_WORKERS = 8
_THREAD_BYTES = 1 << 20
#: upper bound of (member, class) pairs processed together by the Floyd draw
_PAIR_CHUNK = 1 << 17


_tuple_new = tuple.__new__


class Selection(NamedTuple):
    """Selected context-pool rows and per-member positions."""

    #: ``False`` exactly in the no-selection outcome (``n == S``).
    selected: bool
    #: Ascending int64 pool row IDs of shape ``(P,)``, or ``None`` when ``n == S``.
    pool_rows: np.ndarray | None
    #: Each member's ``S`` ascending int64 pool positions, or ``None`` when ``n == S``.
    member_positions: tuple[np.ndarray, ...] | None
    #: context size ``S``
    context_size: int
    #: member count ``M``
    members: int

    def member_rows(self, member: int) -> np.ndarray:
        """Return the selected row IDs for ``member`` as an int64 array."""
        index = operator.index(member)
        if not 0 <= index < self.members:
            raise IndexError(f"member {index} out of range for {self.members} members")
        if not self.selected:
            return np.arange(self.context_size, dtype=np.int64)
        rows = _member_rows_view(self, index)
        return rows.copy() if rows is self.member_positions[index] else rows  # type: ignore[index]


# public operations


def select_context_rows(
    labels: np.ndarray,
    context_size: int,
    members: int,
    seed: int,
) -> Selection:
    """Draw a stratified pool and per-member context subsets."""
    if (
        type(context_size) is int
        and type(members) is int
        and members >= 1
        and len(labels) == context_size
    ):
        return _tuple_new(Selection, (False, None, None, context_size, members))
    size = _as_int(context_size, "context_size")
    count = _as_int(members, "members")
    if count < 1:
        raise ValueError(f"members must be at least 1, got {count}")
    seed_value = _as_int(seed, "seed")
    if not 0 <= seed_value < 1 << 63:
        raise ValueError(f"seed must lie in [0, 2**63), got {seed_value}")
    n = len(labels)

    if n == size:
        return Selection(False, None, None, size, count)
    if size > n:
        raise ValueError(f"context size {size} exceeds the number of labelled rows {n}")
    if size <= 0:
        raise ValueError(f"context size {size} is smaller than the number of classes")

    codes, sizes = _discover_classes(np.asarray(labels))
    num_classes = int(sizes.shape[0])
    if size < num_classes:
        raise ValueError(
            f"context size {size} is smaller than the number of classes {num_classes}"
        )

    rng = np.random.Generator(np.random.SFC64(np.random.SeedSequence([seed_value, _STREAM_WORD])))
    pool_size = min(n, _POOL_FACTOR * size)

    order, starts = _group_by_class(codes, sizes)
    if pool_size < n:
        pool_sizes = _quota(sizes, pool_size)
        mask = _draw_marks(rng, order, starts, sizes, pool_sizes, 1, n)
        pool_rows = np.flatnonzero(mask.reshape(-1))
        del mask, order
        pool_codes = codes[pool_rows]
        del codes
        order, starts = _group_by_class(pool_codes, pool_sizes)
        del pool_codes
    else:
        pool_sizes = sizes
        pool_rows = np.arange(n, dtype=np.int64)
        del codes

    member_sizes = _quota(pool_sizes, size)
    mask = _draw_marks(rng, order, starts, pool_sizes, member_sizes, count, pool_size)
    del order
    flat = np.flatnonzero(mask.reshape(-1))
    del mask
    positions = flat.reshape(count, size)
    if count > 1:
        positions -= (np.arange(count, dtype=np.int64) * pool_size)[:, None]
    return Selection(True, pool_rows, tuple(positions), size, count)


def select_regression_rows(
    rows: int,
    context_size: int,
    members: int,
    seed: int,
) -> Selection:
    """Draw a uniform pool and uniform member subsets without using the targets."""
    size = _as_int(context_size, "context_size")
    count = _as_int(members, "members")
    if not 1 <= size <= rows:
        raise ValueError(f"context size must lie in [1, {rows}], got {size}")
    if count < 1:
        raise ValueError(f"members must be at least 1, got {count}")
    if rows == size:
        return Selection(False, None, None, size, count)
    rng = np.random.Generator(np.random.SFC64(np.random.SeedSequence([seed, _STREAM_WORD])))
    pool_size = min(rows, _POOL_FACTOR * size)
    if pool_size == rows:
        pool = np.arange(rows, dtype=np.int64)
    else:
        pool = np.sort(rng.choice(rows, pool_size, replace=False, shuffle=False))
    positions = tuple(
        np.sort(rng.choice(pool_size, size, replace=False, shuffle=False)) for _ in range(count)
    )
    return Selection(True, pool, positions, size, count)


def member_digests(selection: Selection) -> tuple[str, ...]:
    """One SHA-256 hex digest per member over its row ids as little-endian int64."""
    if not selection.selected:
        rows = np.arange(selection.context_size, dtype="<i8")
        digest = hashlib.sha256(memoryview(rows)).hexdigest()
        return (digest,) * selection.members
    count = selection.members

    def digest(member: int) -> str:
        rows = np.ascontiguousarray(_member_rows_view(selection, member), dtype="<i8")
        return hashlib.sha256(memoryview(rows)).hexdigest()

    workers = min(count, _cpu_count(), _HASH_WORKERS)
    if workers < 2 or 8 * selection.context_size * count < _THREAD_BYTES:
        return tuple(digest(member) for member in range(count))
    # hashing and the gather release the interpreter lock: hash members in parallel
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return tuple(pool.map(digest, range(count)))


def _cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # pragma: no cover - platform dependent
        return os.cpu_count() or 1


# Argument and row index helpers


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got a boolean")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}") from None


def _is_identity_pool(pool_rows: np.ndarray) -> bool:
    last = pool_rows.shape[0] - 1
    return last >= 0 and int(pool_rows[0]) == 0 and int(pool_rows[last]) == last


def _member_rows_view(selection: Selection, member: int) -> np.ndarray:
    """Row ids of a member; may be the stored positions themselves (identity pool)."""
    pool_rows = selection.pool_rows
    positions = selection.member_positions[member]  # type: ignore[index]
    if _is_identity_pool(pool_rows):  # type: ignore[arg-type]
        return positions
    return pool_rows[positions]  # type: ignore[index]


# helpers: classes and quotas


def _code_dtype(num_classes: int) -> np.dtype:
    if num_classes <= 1 << 8:
        return np.dtype(np.uint8)
    if num_classes <= 1 << 16:
        return np.dtype(np.uint16)
    return np.dtype(np.int32)


def _discover_classes(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compact class codes (ascending label order) and int64 class sizes."""
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    kind = labels.dtype.kind
    if kind in "iub":
        if not labels.dtype.isnative:
            labels = labels.astype(labels.dtype.newbyteorder("="))
        offsets, span = _integer_offsets(labels)
        if offsets is not None:
            counts = np.bincount(offsets, minlength=span)
            present = np.flatnonzero(counts)
            num_classes = int(present.shape[0])
            code_dtype = _code_dtype(num_classes)
            if num_classes == span:
                codes = offsets.astype(code_dtype, copy=False)
                if codes is offsets:
                    codes = codes.copy()  # never hand back a view of the labels
                return codes, counts
            table = np.zeros(span, dtype=code_dtype)
            table[present] = np.arange(num_classes, dtype=code_dtype)
            return table[offsets], counts[present]
    values, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    codes = inverse.reshape(-1).astype(_code_dtype(int(values.shape[0])), copy=False)
    return codes, counts.astype(np.int64, copy=False)


def _integer_offsets(labels: np.ndarray) -> tuple[np.ndarray | None, int]:
    """``labels - min`` as a non-negative integer array if the value span is moderate."""
    if labels.dtype.kind == "b":
        return labels.view(np.uint8), 2
    low = labels.min()
    span = int(labels.max()) - int(low) + 1
    if span > max(_SPAN_PER_ROW * labels.shape[0], _SPAN_FLOOR):
        return None, span
    width = labels.dtype.itemsize
    # wrap-around subtraction in the label width; the true difference lies in
    # [0, span) and span fits the unsigned type of that width
    offsets = np.subtract(labels, low, dtype=labels.dtype)
    if width == 8:
        return offsets.view(np.int64), span
    return offsets.view(np.dtype(f"u{width}")), span


def _quota(sizes: np.ndarray, sample: int) -> np.ndarray:

    total = int(sizes.sum())
    if sample == total:
        return sizes.copy()
    num_classes = sizes.shape[0]
    rest = sample - num_classes
    width = total - num_classes
    shares = (sizes - 1) * rest  # < 2**62 for n < 2**31
    floors, residues = np.divmod(shares, width)
    spare = rest - int(floors.sum())
    quotas = floors + 1
    if spare > 0:
        # largest residue first, ties by ascending class index (stable sort)
        ranked = np.argsort(-residues, kind="stable")
        quotas[ranked[:spare]] += 1
    return quotas


def _group_by_class(codes: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows grouped by class (ascending inside a class) and each class's start."""
    starts = np.zeros(sizes.shape[0], dtype=np.int64)
    np.cumsum(sizes[:-1], out=starts[1:])
    if sizes.shape[0] == 1:
        return np.arange(codes.shape[0], dtype=np.int64), starts
    return np.argsort(codes, kind="stable"), starts


# helpers: drawing


def _floyd_limit(picks: np.ndarray, sizes: np.ndarray, members: int) -> int:
    """Largest subset size drawn by the vectorised Floyd method (cost model)."""
    order = np.argsort(picks, kind="stable")
    p = picks[order].astype(np.float64)
    pop = np.where(sizes[order] > 10000, sizes[order], 0).astype(np.float64)
    call = members * (_CALL_COST + _CALL_ELEM * p + _CALL_POP * pop)
    floyd = members * _STEP_ELEM * p
    # candidate t = p[i]: classes 0..i by Floyd, the rest by library draws
    call_rest = call.sum() - np.cumsum(call)
    cost = np.cumsum(floyd) + call_rest + _STEP_COST * p
    best = int(np.argmin(cost))
    if cost[best] < call.sum():
        return int(p[best])
    return 0


def _draw_marks(
    rng: np.random.Generator,
    order: np.ndarray,
    starts: np.ndarray,
    sizes: np.ndarray,
    quotas: np.ndarray,
    members: int,
    length: int,
) -> np.ndarray:
    """Bool ``(members, length)``: per row, a uniform ``quotas[k]``-subset of every class ``k``.

    ``order[starts[k] : starts[k] + sizes[k]]`` are the positions of class ``k``.
    """
    complement = (sizes - quotas) < quotas
    picks = np.where(complement, sizes - quotas, quotas)
    mask = np.zeros((members, length), dtype=np.bool_)
    flat = mask.reshape(-1)

    drawn = picks > 0
    limit = _floyd_limit(picks[drawn], sizes[drawn], members) if bool(drawn.any()) else 0

    large = np.flatnonzero(picks > limit)
    if large.shape[0]:
        large_sizes = sizes[large].tolist()
        large_picks = picks[large].tolist()
        offsets = np.repeat(starts[large], picks[large])
        pairs = list(zip(large_sizes, large_picks))
        choice = rng.choice
        for member in range(members):
            local = np.concatenate(
                [choice(c, q, replace=False, shuffle=False) for c, q in pairs]
            )
            local += offsets
            mask[member, order[local]] = True

    small = np.flatnonzero(drawn & (picks <= limit))
    if small.shape[0]:
        _floyd_marks(rng, flat, order, starts, sizes, picks, small, members, length)

    if bool(complement.any()):
        template = np.zeros(length, dtype=np.bool_)
        template[order] = np.repeat(complement, sizes)
        mask ^= template
    return mask


def _floyd_marks(
    rng: np.random.Generator,
    flat: np.ndarray,
    order: np.ndarray,
    starts: np.ndarray,
    sizes: np.ndarray,
    picks: np.ndarray,
    classes: np.ndarray,
    members: int,
    length: int,
) -> None:
    """Floyd's subset draw, vectorised over (member, class) pairs; marks ``flat``."""
    by_pick = classes[np.argsort(-picks[classes], kind="stable")]
    cls_pick = picks[by_pick]
    cls_start = starts[by_pick]
    cls_first = sizes[by_pick] - cls_pick  # first j of Floyd's loop
    num = cls_pick.shape[0]
    steps = int(cls_pick[0])
    # active classes at step i: those with pick > i (a prefix, picks descending)
    active = np.searchsorted(-cls_pick, -np.arange(steps), side="left")

    chunk = max(1, min(members, _PAIR_CHUNK // max(1, num)))
    for first in range(0, members, chunk):
        stop = min(members, first + chunk)
        group = stop - first
        # pairs in class-major order so that active pairs form a prefix
        seg_start = np.repeat(cls_start, group)
        seg_first = np.repeat(cls_first, group)
        seg_base = np.tile(np.arange(first, stop, dtype=np.int64) * length, num)
        for step in range(steps):
            count = int(active[step]) * group
            j = seg_first[:count] + step
            t = rng.integers(0, j, endpoint=True)
            t += seg_start[:count]
            target = order[t]
            base = seg_base[:count]
            target += base
            hit = flat[target]
            if hit.any():
                where = np.flatnonzero(hit)
                target[where] = order[seg_start[where] + j[where]] + base[where]
            flat[target] = True
