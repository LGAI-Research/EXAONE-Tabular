"""Optional wall-clock measurements for inference stages.

    from exaonetabular._inference import timing

    with timing.collect() as report:
        predictor.predict(frame)
    report.seconds["pass.context"]      # accumulated seconds of that region
    report.calls["pass.context"]        # how often it was entered
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

__all__ = ["REGIONS", "TimingReport", "collect", "enabled", "region"]

# Descriptions of the named timing regions.
REGIONS: dict[str, str] = {
    "checkpoint.verify": ("verified open, entry to exit"),
    "checkpoint.host_load": ("host load after verification: deserialise, validate, assemble"),
    "checkpoint.device_build": ("device build"),
    "wrapper.fit": ("wrapper-driven fit, whole call"),
    "wrapper.predict": ("estimator prediction"),
    "wrapper.load_weights": ("weight cache lookup and, on a miss, cold load"),
    "predictor.fit": ("fit, whole call"),
    "predictor.predict": ("predict, whole call"),
    "fit.plan": ("fit planning: snapshot, context size, reuse mode"),
    "fit.select": ("context-row selection and digests"),
    "fit.encode": ("table and label encoding of the pool"),
    "fit.pipeline": ("pipeline fit and member views"),
    "fit.code_tables": ("drawing of the label code tables"),
    "fit.build": ("build loop of the context records"),
    "predict.plan": ("request planning at a loop entry"),
    "predict.encode": ("query-side encoding of one chunk"),
    "predict.transform": ("query transform of one chunk"),
    "predict.inputs": ("assembly of the pass inputs of one step"),
    "predict.pass": ("one forward pass of a step"),
    "predict.decode": ("code-word decoding of one member"),
    "predict.assemble": ("probability assembly of one chunk"),
    "pass.cell": ("cell embedding stage"),
    "pass.column": ("all column steps of a pass"),
    "pass.row": ("all row steps of a pass"),
    "pass.row_projection": ("row projection"),
    "pass.tile_selection": ("tile-selection step including the callback"),
    "pass.context": ("in-context stage, label embedding to last block"),
    "pass.head": ("output head"),
    "pass.finish": ("finishing the record writer / closing the record reader"),
}


class TimingReport:
    """Accumulated region times of one ``collect()`` scope."""

    __slots__ = ("calls", "seconds", "sync")

    def __init__(self, sync: bool) -> None:
        self.sync = sync
        #: region name -> accumulated wall-clock seconds
        self.seconds: dict[str, float] = {}
        #: region name -> number of completed entries
        self.calls: dict[str, int] = {}

    def as_dict(self) -> dict[str, dict[str, float | int]]:
        return {
            name: {"seconds": self.seconds[name], "calls": self.calls[name]}
            for name in self.seconds
        }


class _NoRegion:
    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> None:
        return None


_NO_REGION = _NoRegion()
_active: TimingReport | None = None
_lock = threading.Lock()


def _now(sync: bool) -> float:
    if sync:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    return time.perf_counter()


class _Region:
    __slots__ = ("_name", "_report", "_start")

    def __init__(self, name: str, report: TimingReport) -> None:
        self._name = name
        self._report = report
        self._start = 0.0

    def __enter__(self) -> None:
        self._start = _now(self._report.sync)

    def __exit__(self, *exc: Any) -> None:
        elapsed = _now(self._report.sync) - self._start
        report = self._report
        with _lock:
            report.seconds[self._name] = report.seconds.get(self._name, 0.0) + elapsed
            report.calls[self._name] = report.calls.get(self._name, 0) + 1


def enabled() -> bool:
    """Whether a ``collect()`` scope is open."""
    return _active is not None


def region(name: str) -> Any:
    """Context manager for the named region; a shared no-op when collection is off."""
    report = _active
    if report is None:
        return _NO_REGION
    return _Region(name, report)


@contextmanager
def collect(*, sync: bool = True) -> Iterator[TimingReport]:
    """Open a collection scope and yield its :class:`TimingReport`."""
    global _active
    if type(sync) is not bool:
        raise ValueError(f"sync must be a bool, got {sync!r}")
    if _active is not None:
        raise RuntimeError("timing.collect() is already active")
    report = TimingReport(sync)
    _active = report
    try:
        yield report
    finally:
        _active = None
