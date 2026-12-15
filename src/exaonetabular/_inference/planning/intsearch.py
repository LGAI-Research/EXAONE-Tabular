"""Find feasible batch sizes and calculate allocator segment sizes and class code lengths."""

from __future__ import annotations

from collections.abc import Callable

__all__ = [
    "CLASS_CAPACITY",
    "balanced_count",
    "check_planning_sizes",
    "code_word_count",
    "even_split",
    "largest_feasible",
    "limit_first",
    "segment_bytes",
]

CLASS_CAPACITY: int = 10

# Code-table geometry and CUDA allocator size classes.
_CODE_WORD_MULTIPLIER = 4
_MIN_CODE_WORDS = 8
_LAST_CLASSES_AT_MIN = 72
_SMALL_REQUEST = 1 << 20
_GRANULE = 1 << 21
_MIN_LARGE_SEGMENT = 20 * _SMALL_REQUEST


def largest_feasible(low: int, high: int, predicate: Callable[[int], object]) -> int:
    """Return the largest passing integer in the inclusive range, or zero if none pass.

    Once the predicate fails, it must also fail for all larger values.
    """
    found = 0
    while low <= high:
        # An arithmetic shift rounds down even when the sum is negative.
        middle = (low + high) >> 1
        if predicate(middle):
            found = middle
            low = middle + 1
        else:
            high = middle - 1
    return found


def limit_first(limit: int, predicate: Callable[[int], object]) -> int:
    """Test the limit first, then search smaller positive integers if needed.

    The predicate must remain false above the first failing value.
    """
    if predicate(limit):
        return limit
    return largest_feasible(1, limit - 1, predicate)


def even_split(start: int, end: int, limit: int) -> list[tuple[int, int]]:
    """Divide a nonempty half-open interval into balanced ranges of at most the given size."""
    total = end - start
    if 0 < total <= limit:
        return [(start, end)]
    parts = -(-total // limit)
    size, larger = divmod(total, parts)
    # Assign one extra position to each of the first ranges until the remainder is exhausted.
    if parts <= 12:
        # Avoid constructing intermediate range objects for a small number of parts.
        ranges = []
        begin = start
        for index in range(parts):
            stop = begin + size + (index < larger)
            ranges.append((begin, stop))
            begin = stop
        return ranges
    if larger == 0:
        return list(zip(range(start, end, size), range(start + size, end + 1, size)))
    step = size + 1
    pivot = start + larger * step
    bounds = [*range(start, pivot, step), *range(pivot, end + 1, size)]
    return list(zip(bounds, bounds[1:]))


def balanced_count(count: int, capacity: int) -> int:
    """Return the largest batch size when items are split evenly within the capacity."""
    if capacity < 1:
        capacity = 1
    parts = -(-count // capacity)
    return -(-count // parts)


def segment_bytes(size: int) -> int:
    """Estimate how many bytes the CUDA allocator reserves for a new segment of the requested size."""
    if size > _SMALL_REQUEST:
        if size <= _MIN_LARGE_SEGMENT:
            return _MIN_LARGE_SEGMENT
        # Round larger allocations up to a multiple of 2 MiB.
        return (size + (_GRANULE - 1)) & -_GRANULE
    if size:
        return _GRANULE
    return 0


def code_word_count(classes: int, capacity: int = CLASS_CAPACITY) -> int:
    """Return the number of code words needed to encode the classes at the given capacity."""
    if classes <= capacity:
        return 1
    if capacity == CLASS_CAPACITY:
        # Above 72 classes, the number of groups of nine covers the digit requirement.
        if classes <= _LAST_CLASSES_AT_MIN:
            return _MIN_CODE_WORDS
        return (classes + capacity - 2) // (capacity - 1)
    quotient = (classes + capacity - 2) // (capacity - 1)
    # At least two digits are needed once the class count exceeds the capacity.
    digits = 2
    power = capacity * capacity
    while power < classes:
        power *= capacity
        digits += 1
    digits *= _CODE_WORD_MULTIPLIER
    return quotient if quotient > digits else digits


def check_planning_sizes(
    context_rows: object,
    query_rows: object,
    feature_groups: object,
    members: object,
    classes: object,
) -> None:
    """Check that all sizes are positive integers, allowing a zero class count for regression."""
    if (
        type(context_rows) is int
        and type(query_rows) is int
        and type(feature_groups) is int
        and type(members) is int
        and type(classes) is int
        and context_rows >= 1
        and query_rows >= 1
        and feature_groups >= 1
        and members >= 1
        and classes >= 0
    ):
        return
    _reject_sizes(context_rows, query_rows, feature_groups, members, classes)


def _reject_sizes(*values: object) -> None:
    """Raise a descriptive error for the first invalid planning size."""
    names = ("context_rows", "query_rows", "feature_groups", "members", "classes")
    for position, (name, value) in enumerate(zip(names, values)):
        if type(value) is not int:
            raise ValueError(
                f"{name} must be a built-in int, got a value of type {type(value).__name__}"
            )
        least = 0 if position == 4 else 1
        if value < least:
            raise ValueError(f"{name} must be at least {least}, got {value}")
    raise ValueError("invalid planning sizes")  # unreachable for consistent callers
