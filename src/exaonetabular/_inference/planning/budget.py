"""Device and host memory accounting for inference."""

from __future__ import annotations

import enum
import math
import os
from collections.abc import Callable, Iterator
from threading import Lock
from typing import TYPE_CHECKING, Any

from exaonetabular._inference.common import BudgetLike, Guard

if TYPE_CHECKING:  # pragma: no cover
    import torch

__all__ = [
    "MARGIN_DEFAULT",
    "TILE_FRACTION",
    "FallbackReason",
    "MemoryBudget",
    "Reading",
    "Requirement",
    "ResourceError",
    "balanced_tile_size",
    "context_budget",
    "device_budget",
    "host_free_bytes",
    "optional_guard",
    "work_tile_limit",
]

#: Default safety margin in bytes (512 MiB).
MARGIN_DEFAULT: int = 536870912
#: Fraction of the device cap that one work tile may take.
TILE_FRACTION: float = 0.05

_MIB = 1048576
_ALLOCATOR_CAP_LOCK = Lock()
_ESCAPED_SPACE = "\\040"
#: Environment variable holding the scheduler's per-node memory grant in MiB.
_SCHEDULER_GRANT_VARIABLE = "SLURM_MEM_PER_NODE"


def _is_count(value: object) -> bool:
    """Check for a non-negative built-in integer."""
    return type(value) is int and value >= 0  # type: ignore[operator]


def _immutable(self: object, *_: object) -> None:
    raise AttributeError(f"{type(self).__name__} is immutable")


class Reading:
    """Snapshot of free device memory, allocator usage and the process limit in bytes."""

    __slots__ = ("free", "limit", "reserved", "used")

    free: int
    reserved: int
    used: int
    limit: int | None

    def __init__(
        self,
        free: int,
        reserved: int,
        used: int,
        limit: int | None = None,
    ) -> None:
        if not (
            type(free) is int
            and type(reserved) is int
            and type(used) is int
            and free >= 0
            and used >= 0
            and reserved >= used
            and (limit is None or (type(limit) is int and limit >= 0))
        ):
            _reject_reading(free, reserved, used, limit)
        _set_free(self, free)
        _set_reserved(self, reserved)
        _set_used(self, used)
        _set_limit(self, limit)

    __setattr__ = _immutable
    __delattr__ = _immutable

    def __repr__(self) -> str:
        return (
            f"Reading(free={self.free}, reserved={self.reserved}, used={self.used}, "
            f"limit={self.limit})"
        )

    def __eq__(self, other: object) -> bool:
        if type(other) is not Reading:
            return NotImplemented
        return (
            self.free == other.free  # type: ignore[attr-defined]
            and self.reserved == other.reserved  # type: ignore[attr-defined]
            and self.used == other.used  # type: ignore[attr-defined]
            and self.limit == other.limit  # type: ignore[attr-defined]
        )

    def __hash__(self) -> int:
        return hash((Reading, self.free, self.reserved, self.used, self.limit))

    def __reduce__(self) -> tuple[Any, ...]:
        return (Reading, (self.free, self.reserved, self.used, self.limit))


_set_free = Reading.free.__set__  # type: ignore[attr-defined]
_set_reserved = Reading.reserved.__set__  # type: ignore[attr-defined]
_set_used = Reading.used.__set__  # type: ignore[attr-defined]
_set_limit = Reading.limit.__set__  # type: ignore[attr-defined]
_new_object = object.__new__


def _reject_reading(
    free: object,
    reserved: object,
    used: object,
    limit: object,
) -> None:
    for name, value in (("free", free), ("reserved", reserved), ("used", used)):
        if not _is_count(value):
            raise ValueError(f"Reading.{name} must be a non-negative int, got {value!r}")
    if limit is not None and not _is_count(limit):
        raise ValueError(f"Reading.limit must be None or a non-negative int, got {limit!r}")
    raise ValueError(f"Reading.used ({used}) must not exceed Reading.reserved ({reserved})")


def _trusted_reading(free: int, reserved: int, used: int, limit: int | None) -> Reading:
    """Build a memory reading from previously validated measurements."""
    reading = _new_object(Reading)
    _set_free(reading, free)
    _set_reserved(reading, reserved)
    _set_used(reading, used)
    _set_limit(reading, limit)
    return reading


class Requirement:
    """Memory required by the allocator and other device operations, in bytes."""

    __slots__ = ("allocator", "bounded", "other")

    allocator: int
    other: int
    bounded: bool

    def __init__(self, allocator: int, other: int = 0, bounded: bool = True) -> None:
        if not (
            type(allocator) is int
            and type(other) is int
            and type(bounded) is bool
            and allocator >= 0
            and other >= 0
        ):
            _reject_requirement(allocator, other, bounded)
        _set_allocator(self, allocator)
        _set_other(self, other)
        _set_bounded(self, bounded)

    __setattr__ = _immutable
    __delattr__ = _immutable

    @property
    def total(self) -> int:
        """Total bytes required by the allocator and other device operations."""
        return self.allocator + self.other

    def __repr__(self) -> str:
        return (
            f"Requirement(allocator={self.allocator}, other={self.other}, "
            f"bounded={self.bounded})"
        )

    def __eq__(self, other: object) -> bool:
        if type(other) is not Requirement:
            return NotImplemented
        return (
            self.allocator == other.allocator  # type: ignore[attr-defined]
            and self.other == other.other  # type: ignore[attr-defined]
            and self.bounded is other.bounded  # type: ignore[attr-defined]
        )

    def __hash__(self) -> int:
        return hash((Requirement, self.allocator, self.other, self.bounded))

    def __reduce__(self) -> tuple[Any, ...]:
        return (Requirement, (self.allocator, self.other, self.bounded))


_set_allocator = Requirement.allocator.__set__  # type: ignore[attr-defined]
_set_other = Requirement.other.__set__  # type: ignore[attr-defined]
_set_bounded = Requirement.bounded.__set__  # type: ignore[attr-defined]


def _reject_requirement(allocator: object, other: object, bounded: object) -> None:
    for name, value in (("allocator", allocator), ("other", other)):
        if not _is_count(value):
            raise ValueError(f"Requirement.{name} must be a non-negative int, got {value!r}")
    raise ValueError(f"Requirement.bounded must be a bool, got {bounded!r}")


class ResourceError(RuntimeError):
    """A memory requirement exceeds the available budget."""

    stage: str
    #: Allocator bytes requested by the failed operation.
    needed: int | None
    #: Other device bytes required after applying the minimum reserve.
    other: int | None
    allocator_room: int | None
    physical_room: int | None

    def __init__(
        self,
        stage: str,
        needed: int | None = None,
        other: int | None = None,
        allocator_room: int | None = None,
        physical_room: int | None = None,
        *,
        reason: str | None = None,
    ) -> None:
        self.stage = stage
        self.needed = needed
        self.other = other
        self.allocator_room = allocator_room
        self.physical_room = physical_room
        self.reason = reason
        if needed is None:
            detail = reason if reason is not None else "requirement is not bounded"
            message = f"{stage}: {detail}"
        else:
            message = (
                f"{stage}: memory requirement does not fit: allocator bytes {needed}, "
                f"other device bytes {other}, allocator room {allocator_room}, "
                f"physical room {physical_room}"
            )
            if reason is not None:
                message = f"{message} ({reason})"
        super().__init__(message)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _rebuild_resource_error,
            (
                self.stage,
                self.needed,
                self.other,
                self.allocator_room,
                self.physical_room,
                self.reason,
            ),
        )


def _rebuild_resource_error(
    stage: str,
    needed: int | None,
    other: int | None,
    allocator_room: int | None,
    physical_room: int | None,
    reason: str | None,
) -> ResourceError:
    return ResourceError(stage, needed, other, allocator_room, physical_room, reason=reason)


class FallbackReason(enum.Enum):
    """Memory constraint that determined the fallback estimate."""

    OWN_CAP = "own-cap"
    OTHER_FLOOR = "other-floor"
    LOWER_BOUND = "lower-bound"


_OWN_CAP = FallbackReason.OWN_CAP
_OTHER_FLOOR = FallbackReason.OTHER_FLOOR
_LOWER_BOUND = FallbackReason.LOWER_BOUND


class MemoryBudget:
    """Limits on allocator and physical device memory for inference."""

    __slots__ = ("_alloc_source", "_cap", "_floor", "_granted", "_margin", "_release", "_source", "_total")

    _cap: int
    _margin: int
    _floor: int
    _granted: int | None
    _release: Callable[[], object] | None
    _source: Callable[[], Reading]
    _alloc_source: Callable[[], Reading]
    _total: int | None

    def __init__(
        self,
        cap: int,
        read: Callable[[], Reading],
        *,
        margin: int = MARGIN_DEFAULT,
        floor: int = 0,
        release: Callable[[], object] | None = None,
        read_allocator: Callable[[], Reading] | None = None,
        granted: int | None = None,
    ) -> None:
        if type(cap) is not int or cap < 1:
            raise ValueError(f"cap must be an int >= 1, got {cap!r}")
        if not _is_count(margin):
            raise ValueError(f"margin must be a non-negative int, got {margin!r}")
        if not _is_count(floor):
            raise ValueError(f"floor must be a non-negative int, got {floor!r}")
        if granted is not None and not _is_count(granted):
            raise ValueError(f"granted must be None or a non-negative int, got {granted!r}")
        self._cap = cap
        self._margin = margin
        self._floor = floor
        self._granted = granted
        self._release = release
        self._source = read
        self._alloc_source = read if read_allocator is None else read_allocator
        self._total = None

    @property
    def cap(self) -> int:
        """Maximum bytes the allocator may reserve under this budget."""
        return self._cap

    @property
    def margin(self) -> int:
        """Safety margin in bytes applied to both memory limits."""
        return self._margin

    @property
    def floor(self) -> int:
        """Minimum bytes set aside for operations outside the caching allocator."""
        return self._floor

    @property
    def granted(self) -> int | None:
        """Memory grant in bytes used to recover part of the margin, if set."""
        return self._granted

    @property
    def has_release(self) -> bool:
        return self._release is not None

    @property
    def frozen_total(self) -> int | None:
        """Physical memory limit in bytes for a frozen budget, or ``None`` for live readings."""
        return self._total

    def __repr__(self) -> str:
        return (
            f"MemoryBudget(cap={self._cap}, margin={self._margin}, floor={self._floor}, "
            f"granted={self._granted}, has_release={self._release is not None}, "
            f"frozen_total={self._total})"
        )

    def _derive(
        self,
        granted: int | None,
        total: int | None,
        source: Callable[[], Reading],
    ) -> MemoryBudget:
        child = _new_object(MemoryBudget)
        child._cap = self._cap
        child._margin = self._margin
        child._floor = self._floor
        child._granted = granted
        child._release = self._release
        child._source = source
        child._alloc_source = self._alloc_source
        child._total = total
        return child

    def with_margin(self, margin: int) -> MemoryBudget:
        """Use the same readings and limits with a different planning reserve."""
        child = self._derive(self._granted, self._total, self._source)
        child._margin = margin
        return child

    def for_execution(self) -> MemoryBudget:
        """Check a fixed operation against live limits, using the planning reserve."""
        child = self.with_margin(0)
        child._total = None
        return child

    def read(self) -> Reading:
        """Return a fresh memory reading for this budget."""
        total = self._total
        if total is None:
            return self._source()
        alloc = self._alloc_source()
        reserved = alloc.reserved
        free = total - reserved
        return _trusted_reading(free if free > 0 else 0, reserved, alloc.used, alloc.limit)

    def rooms(self, reading: Reading | None = None) -> tuple[int, int]:
        """Return the allocator and physical memory headroom, which may be negative."""
        if reading is None:
            reading = self.read()
        margin = self._margin
        cap = self._cap
        limit = reading.limit
        if limit is not None and limit < cap:
            cap = limit
        free = reading.free
        physical = free - margin
        granted = self._granted
        if granted is not None:
            short = granted - free - reading.reserved
            if short > 0:
                physical += short if short < margin else margin
        return (cap - reading.reserved - margin, physical)

    def usable(self, reading: Reading | None = None) -> int:
        """Return the smaller of the usable allocator and physical memory limits."""
        if reading is None:
            reading = self.read()
        margin = self._margin
        cap = self._cap
        limit = reading.limit
        if limit is not None and limit < cap:
            cap = limit
        free = reading.free
        allocator = cap - reading.reserved - margin
        physical = free - margin - self._floor
        granted = self._granted
        if granted is not None:
            short = granted - free - reading.reserved
            if short > 0:
                physical += short if short < margin else margin
        return allocator if allocator < physical else physical

    def credit(self, reading: Reading) -> int:
        """Calculate the recoverable margin from the outstanding scheduler grant."""
        granted = self._granted
        if granted is None:
            return 0
        short = granted - reading.free - reading.reserved
        if short <= 0:
            return 0
        margin = self._margin
        return short if short < margin else margin

    def fits(self, requirement: Requirement, reading: Reading | None = None) -> bool:
        """Check the requirement against both memory limits."""
        if not requirement.bounded:
            return False
        if reading is None:
            reading = self.read()
        needed = requirement.allocator
        margin = self._margin
        cap = self._cap
        limit = reading.limit
        if limit is not None and limit < cap:
            cap = limit
        if needed > cap - reading.reserved - margin:
            return False
        other = requirement.other
        floor = self._floor
        if floor > other:
            other = floor
        free = reading.free
        physical = free - margin
        granted = self._granted
        if granted is not None:
            short = granted - free - reading.reserved
            if short > 0:
                physical += short if short < margin else margin
        return needed + other <= physical

    def release_if_useful(self, requirement: Requirement, reading: Reading) -> Reading:
        """Release allocator cache only when it may make the requirement fit."""
        release = self._release
        if release is None or not requirement.bounded:
            return reading
        cached = reading.reserved - reading.used
        if cached == 0 or self.fits(requirement, reading):
            return reading
        used = reading.used
        after = _trusted_reading(reading.free + cached, used, used, reading.limit)
        if not self.fits(requirement, after):
            return reading
        release()
        return self.read()

    def _refusal(
        self,
        requirement: Requirement,
        reading: Reading,
        stage: str,
    ) -> ResourceError:
        other = requirement.other
        floor = self._floor
        allocator_room, physical_room = self.rooms(reading)
        return ResourceError(
            stage,
            requirement.allocator,
            other if other > floor else floor,
            allocator_room,
            physical_room,
        )

    def guard(self, requirement: Requirement, stage: str) -> None:
        """Raise :class:`ResourceError` if the requirement exceeds this budget."""
        if not requirement.bounded:
            raise ResourceError(stage)
        first = self.read()
        if self.fits(requirement, first):
            return
        second = self.release_if_useful(requirement, first)
        if second is not first and self.fits(requirement, second):
            return
        raise self._refusal(requirement, second, stage)

    def count(
        self,
        maximum: int,
        estimate: Callable[[int], Requirement],
        stage: str,
    ) -> int:
        """Find the largest count that fits the budget."""
        if type(maximum) is not int or maximum < 1:
            raise ValueError(f"maximum must be an int >= 1, got {maximum!r}")
        fits = self.fits
        reading = self.read()
        at_maximum = estimate(maximum)
        if fits(at_maximum, reading):
            return maximum
        single: Requirement | None = None
        if self._release is not None:
            single = at_maximum if maximum == 1 else estimate(1)
            released = self.release_if_useful(single, reading)
            if released is not reading:
                reading = released
                if fits(at_maximum, reading):
                    return maximum
        low = 0
        high = maximum
        while high - low > 1:
            mid = (low + high) >> 1
            if mid == 1 and single is not None:
                probe = single
            else:
                probe = estimate(mid)
                if mid == 1:
                    single = probe
            if fits(probe, reading):
                low = mid
            else:
                high = mid
        if low >= 1:
            return low
        if single is None:
            single = at_maximum if maximum == 1 else estimate(1)
        self.guard(single, stage)
        return 1

    def freeze(self, reading: Reading | None = None) -> MemoryBudget:
        """Create a budget that holds the observed physical limit fixed."""
        if reading is None:
            reading = self.read()
        return self._derive(None, reading.free + reading.reserved, self._source)

    def grant(self, amount: int) -> MemoryBudget:
        """Create a budget with the supplied grant."""
        if type(amount) is not int or amount < 0:
            raise ValueError(f"granted amount must be a non-negative int, got {amount!r}")
        return self._derive(amount, self._total, self._source)

    def fallback(
        self,
        lower: int,
        upper: int,
        reading: Reading,
    ) -> tuple[int, int, FallbackReason]:
        """Return the required bytes, obtainable bytes and fallback reason."""
        cap = self._cap
        reserved = reading.reserved
        limit = reading.limit
        if limit is not None and cap < limit:
            own = cap - reserved
            if upper > own:
                return (upper, own, _OWN_CAP)
        floor = self._floor
        free = reading.free
        if floor > 0:
            other = free - floor
            if upper > other:
                return (upper, other, _OTHER_FLOOR)
        if limit is not None and limit < cap:
            cap = limit
        used = reading.used
        by_cap = cap - used
        by_device = free + reserved - used - floor
        return (lower, by_cap if by_cap < by_device else by_device, _LOWER_BOUND)


def context_budget(budget: BudgetLike, guard: str) -> BudgetLike:
    """Use live limits for fixed allocations and keep the reserve for tile selection."""
    if guard in (Guard.CONTEXT_BUFFERS, Guard.CONTEXT_LABEL, Guard.CONTEXT_PROJECTION, Guard.HEAD_OUTPUT):
        return budget.for_execution()
    return budget


def optional_guard(
    budget: MemoryBudget | None,
    requirement: Requirement,
    stage: str,
) -> None:
    """Check the stage requirement when a memory budget is supplied."""
    if budget is not None:
        budget.guard(requirement, stage)


def _device_cap(cuda: Any, index: int, override: int | None) -> int:
    """Read the process limit and lower it when requested on this device."""
    with _ALLOCATOR_CAP_LOCK:
        total = float(cuda.get_device_properties(index).total_memory)
        fraction = cuda.get_per_process_memory_fraction(index)
        cap = int(total * fraction)
        if override is not None and override < cap:
            fraction = override / total
            if int(total * fraction) > override:
                fraction = math.nextafter(fraction, 0.0)
            cuda.set_per_process_memory_fraction(fraction, index)
            cap = min(override, int(total * fraction))
        return cap


def device_budget(
    device: torch.device | str,
    *,
    cap_override: int | None = None,
    margin: int = MARGIN_DEFAULT,
    floor: int = 0,
    release: bool = False,
) -> MemoryBudget:
    """Create a budget from the CUDA device and its native caching allocator."""
    import torch

    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"device budget needs an accelerator device, got {dev}")
    cuda = torch.cuda
    backend = cuda.memory.get_allocator_backend()
    if backend != "native":
        raise ResourceError(
            "device budget",
            reason=f"the accelerator allocator is {backend!r}, not the native caching allocator",
        )
    index = dev.index
    if index is None:
        raise ValueError(f"device budget needs a device with an explicit index, got {dev}")
    if cap_override is not None and (not _is_count(cap_override) or cap_override < 1):
        raise ValueError(f"cap_override must be None or a positive int, got {cap_override!r}")
    if not _is_count(margin):
        raise ValueError(f"margin must be a non-negative int, got {margin!r}")
    if not _is_count(floor):
        raise ValueError(f"floor must be a non-negative int, got {floor!r}")
    cap = _device_cap(cuda, index, cap_override)
    if cap < 1:
        raise ValueError(f"device cap must be >= 1, got {cap}")

    def read_device() -> Reading:
        stats = cuda.memory_stats_as_nested_dict(index)
        free = cuda.mem_get_info(index)[0]
        limit = int(
            float(cuda.get_device_properties(index).total_memory)
            * cuda.get_per_process_memory_fraction(index)
        )
        return _trusted_reading(
            free,
            stats["reserved_bytes"]["all"]["current"],
            stats["allocated_bytes"]["all"]["current"],
            limit,
        )

    def read_allocator() -> Reading:
        stats = cuda.memory_stats_as_nested_dict(index)
        limit = int(
            float(cuda.get_device_properties(index).total_memory)
            * cuda.get_per_process_memory_fraction(index)
        )
        return _trusted_reading(
            0,
            stats["reserved_bytes"]["all"]["current"],
            stats["allocated_bytes"]["all"]["current"],
            limit,
        )

    def release_cache() -> None:
        cuda.empty_cache()

    return MemoryBudget(
        cap,
        read_device,
        margin=margin,
        floor=floor,
        release=release_cache if release else None,
        read_allocator=read_allocator,
    )


def _device_index(torch_module: Any, device: Any) -> Any:
    """Return the device index if specified, or the device itself otherwise."""
    if type(device) is int:
        return device
    if not isinstance(device, torch_module.device):
        device = torch_module.device(device)
    index = device.index
    return device if index is None else index


def work_tile_limit(device: torch.device | str) -> int:
    """Return the share of the CUDA process limit available to one tile, in bytes."""
    import torch

    cuda = torch.cuda
    index = _device_index(torch, device)
    total = cuda.get_device_properties(index).total_memory
    return int(float(total) * cuda.get_per_process_memory_fraction(index) * TILE_FRACTION)


def balanced_tile_size(count: int, bytes_per_item: int, device: torch.device) -> int:
    """Balance items across tiles during CUDA inference and keep the full batch otherwise."""
    whole = count if count > 1 else 1
    if bytes_per_item == 0:
        return whole
    import torch

    kind = getattr(device, "type", None)
    if kind is None:
        kind = torch.device(device).type
    if kind != "cuda" or torch.is_grad_enabled():
        return whole
    limit = work_tile_limit(device)
    if limit < 1:
        limit = 1
    capacity = limit // bytes_per_item
    if capacity < 1:
        capacity = 1
    tiles = -(-count // capacity)
    if tiles < 1:
        tiles = 1
    size = -(-count // tiles)
    return size if size > 1 else 1


def _components(path: str) -> list[str]:
    return [part for part in path.split("/") if part]


def _group_paths(cgroup_table: str) -> tuple[list[str] | None, list[str] | None]:
    """Extract the cgroup v2 and v1 memory paths from the process membership table."""
    unified: list[str] | None = None
    memory: list[str] | None = None
    for line in cgroup_table.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        subsystems = parts[1]
        if not subsystems:
            unified = _components(parts[2])
        elif "memory" in subsystems.split(","):
            memory = _components(parts[2])
    return unified, memory


def _cgroup_bounds(
    mount_table: str,
    unified: list[str] | None,
    memory: list[str] | None,
    read_file: Callable[[str], str | None],
) -> Iterator[int]:
    """Yield the remaining bytes at each level of the cgroup hierarchy with a memory limit."""
    if unified is None and memory is None:
        return
    for line in mount_table.splitlines():
        if "cgroup" not in line:
            continue
        fields = line.split()
        try:
            dash = fields.index("-", 6)
        except ValueError:
            continue
        if len(fields) <= dash + 1:
            continue
        kind = fields[dash + 1]
        if kind == "cgroup2":
            if unified is None:
                continue
            group = unified
            limit_name, usage_name = "memory.max", "memory.current"
        elif kind == "cgroup":
            if memory is None:
                continue
            options = fields[dash + 3] if len(fields) > dash + 3 else ""
            if "memory" not in options.split(","):
                continue
            group = memory
            limit_name, usage_name = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        root = _components(fields[3].replace(_ESCAPED_SPACE, " "))
        mount_point = _components(fields[4].replace(_ESCAPED_SPACE, " "))
        depth = len(root)
        relative = group[depth:] if group[:depth] == root else group
        directory = mount_point + relative
        for level in range(len(directory), len(mount_point) - 1, -1):
            prefix = "/" + "/".join(directory[:level])
            if level:
                prefix += "/"
            limit_text = read_file(prefix + limit_name)
            if limit_text is None:
                continue
            limit_text = limit_text.strip()
            if limit_text == "max":
                continue
            usage_text = read_file(prefix + usage_name)
            if usage_text is None:
                continue
            try:
                yield int(limit_text) - int(usage_text.strip())
            except ValueError:
                continue


def _scheduler_bound(grant: str | None, rss: Callable[[], int]) -> int | None:
    """Subtract resident memory from a positive scheduler grant, or return ``None`` without one."""
    if grant is None or not (grant.isascii() and grant.isdigit()):
        return None
    value = int(grant)
    if value == 0:
        return None
    return value * _MIB - rss()


def _host_free(
    machine: int,
    cgroup_table: str,
    mount_table: str,
    read_file: Callable[[str], str | None],
    grant: str | None,
    rss: Callable[[], int],
) -> int:
    best = machine
    unified, memory = _group_paths(cgroup_table)
    for bound in _cgroup_bounds(mount_table, unified, memory, read_file):
        if bound < best:
            best = bound
    scheduler = _scheduler_bound(grant, rss)
    if scheduler is not None and scheduler < best:
        best = scheduler
    return best if best > 0 else 0


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="surrogateescape") as handle:
            return handle.read()
    except OSError:
        return None


def _process_rss() -> int:
    """Return the resident memory of this process in bytes."""
    import psutil

    return int(psutil.Process().memory_info().rss)


def host_free_bytes() -> int:
    """Read the current host memory available to the process."""
    import psutil

    machine = int(psutil.virtual_memory().available)
    cgroup_table = _read_text("/proc/self/cgroup") or ""
    mount_table = _read_text("/proc/self/mountinfo") or ""
    return _host_free(
        machine,
        cgroup_table,
        mount_table,
        _read_text,
        os.environ.get(_SCHEDULER_GRANT_VARIABLE),
        _process_rss,
    )
