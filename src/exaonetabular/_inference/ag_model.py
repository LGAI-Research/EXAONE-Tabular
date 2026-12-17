"""Adapt EXAONE Tabular classification to AutoGluon.

The wrapper stores either a live predictor or its serialized fitted state.
It can load model weights in advance and restores the context records when
predictions are requested.
"""

from __future__ import annotations

import enum
import errno
import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, NamedTuple, Protocol

import numpy as np
import torch
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

from exaonetabular._inference import timing
from exaonetabular._inference.checkpoint import InfoRecord, WeightBundle, load_host_weights
from exaonetabular._inference.data.table import infer_categorical
from exaonetabular._inference.device import resolve_device
from exaonetabular._inference.ensemble import EnsemblePredictor, validate_groups
from exaonetabular._inference.predictor import DEFAULT_GROUPS as _DEFAULT_GROUPS
from exaonetabular._inference.predictor import DEFAULT_MEMBERS as _DEFAULT_MEMBERS
from exaonetabular._inference.predictor import PredictorConfig

__all__ = [
    "HP",
    "LoaderOutcome",
    "PredictorLike",
    "EXAONETabularModel",
    "clear_weight_cache",
    "weight_cache_size",
]

logger = logging.getLogger(__name__)


@contextmanager
def _restore_torch_threads() -> Iterator[None]:
    """Restore the worker's thread count after a fit or a lazy checkpoint reload."""
    previous = torch.get_num_threads()
    try:
        yield
    finally:
        if torch.get_num_threads() != previous:
            torch.set_num_threads(previous)


class HP:
    """Hyperparameter names read by the wrapper and optional inputs."""

    #: required: path of the checkpoint file
    CHECKPOINT_PATH = "checkpoint_path"
    #: required key: expected checkpoint digest (lower-case hex SHA-256) or ``None``
    CHECKPOINT_SHA256 = "checkpoint_sha256"
    #: optional, default 32: member count or adaptive upper bound
    MEMBERS = "n_members"
    GROUPS = "n_groups"
    #: with context caching, choose the largest ensemble that fits the host budget
    ADAPTIVE_ENSEMBLE = "adaptive_ensemble"
    #: optional, default ``"large"``: model size label
    MODEL_SIZE = "model_size"
    #: optional, default ``True``: keep-context flag (a genuine bool)
    KEEP_CONTEXT = "keep_context"

    # optional inputs, absent by default
    #: the high-precision setting (a genuine bool); part of the weight-cache key
    HIGH_PRECISION = "high_precision"
    #: location of a checkpoint attestation document
    ATTESTATION_PATH = "attestation_path"
    #: event-log destination (a file path)
    EVENT_LOG = "event_log"

    DEFAULT_MEMBERS = _DEFAULT_MEMBERS
    DEFAULT_GROUPS = _DEFAULT_GROUPS
    DEFAULT_MODEL_SIZE = "large"


class LoaderOutcome(enum.Enum):
    """How the wrapper obtained the model weights."""

    BUILT = "built"
    SHARED = "shared"
    REGISTRY = "registry"


class PredictorLike(Protocol):
    """Prediction methods and attributes used by the AutoGluon wrapper."""

    def predict(self, features: Any, row_cap: int = 0) -> np.ndarray: ...

    @property
    def classes(self) -> np.ndarray: ...

    @property
    def request_summary(self) -> Any: ...

    @property
    def device(self) -> Any: ...


_ROW_SUM_BOUND = 1e-5 + 1e-5 * 1.0
_ESTIMATE_FACTOR = 4
_ESTIMATE_CONSTANT = 8 * 2**30
_FIT_ACCELERATOR = "cuda:0"
_CPU = "cpu"

_EV_FIT = "fit"
_EV_FIT_FAILED = "fit-failed"
_EV_PREDICT = "predict"
_EV_PREDICT_FAILED = "predict-failed"
_EV_PREPARE = "prepare"
_EV_RESTORE = "restore"


class _Unset(enum.Enum):
    """Use the hyperparameter until a setter overrides it, even after pickling."""

    TOKEN = 0


_UNSET = _Unset.TOKEN


class _CacheEntry(NamedTuple):
    """One entry of the weight cache.

    ``bundle`` is the on-device network: the weight bundle holds the blocks and
    the role tensors, so it is both the network object and its prepared form.
    ``info`` is the checkpoint information record of the cold load.
    """

    bundle: WeightBundle
    info: InfoRecord | None


_cache: dict[tuple[Any, ...], _CacheEntry] = {}
_cache_lock = threading.Lock()


def weight_cache_size() -> int:
    """Return the number of weight bundles shared in this process."""
    return len(_cache)


def clear_weight_cache() -> None:
    """Drop every entry of the process-wide weight cache."""
    with _cache_lock:
        _cache.clear()


def _map_tensors(obj: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    """Apply ``fn`` to every tensor of a nested plain-data structure.

    Containers are rebuilt only where a tensor changed; an unchanged branch is
    returned as the very same object, so nothing is copied without need.
    """
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, dict):
        out = None
        for key, value in obj.items():
            new = _map_tensors(value, fn)
            if new is not value:
                if out is None:
                    out = dict(obj)
                out[key] = new
        return obj if out is None else out
    if isinstance(obj, (list, tuple)):
        items = None
        for index, value in enumerate(obj):
            new = _map_tensors(value, fn)
            if new is not value:
                if items is None:
                    items = list(obj)
                items[index] = new
        if items is None:
            return obj
        if isinstance(obj, list):
            return items
        if hasattr(obj, "_fields"):  # a named tuple
            return type(obj)._make(items)
        return type(obj)(items)
    return obj


class _Pinner:
    """Page-locks host tensors once per storage; views keep sharing their storage."""

    __slots__ = ("_pinned",)

    def __init__(self) -> None:
        self._pinned: dict[int, torch.UntypedStorage] = {}

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type != "cpu" or tensor.is_pinned():
            return tensor
        storage = tensor.untyped_storage()
        if storage.nbytes() == 0:
            return tensor.pin_memory()
        key = storage.data_ptr()
        pinned = self._pinned.get(key)
        if pinned is None:
            pinned = storage.pin_memory()
            self._pinned[key] = pinned
        out = torch.empty((0,), dtype=tensor.dtype)
        out.set_(pinned, tensor.storage_offset(), tensor.size(), tensor.stride())
        return out


def _plain(obj: Any) -> Any:
    """A JSON-ready copy of a summary: string keys, arrays for sequences, no non-finite numbers."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {_key(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_plain(v) for v in obj]
    if isinstance(obj, enum.Enum):
        return _plain(obj.value)
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    if isinstance(obj, np.generic):
        return _plain(obj.item())
    if isinstance(obj, torch.Tensor):
        return _plain(obj.tolist())
    if isinstance(obj, (torch.device, torch.dtype)):
        return str(obj)
    return str(obj)


def _key(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, enum.Enum):
        return str(key.value)
    if isinstance(key, tuple):
        return ",".join(_key(k) for k in key)
    return str(key)


def _write_event(path: str, record: dict[str, Any]) -> None:
    """Append one event line; parent directories are created on demand."""
    line = json.dumps(record, separators=(",", ":"), allow_nan=False, ensure_ascii=False) + "\n"
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line)


class EXAONETabularModel(AbstractTorchModel):
    """Fit an independent context for each AutoGluon classifier.

    Models in one process may reuse device weights for the same checkpoint,
    precision and device. Each predictor owns its own fitted context.
    """

    ag_key = "EXAONETABULAR"
    ag_name = "EXAONETabular"
    ag_priority = 65
    seed_name = "seed"

    default_num_gpus = 1
    minimum_num_gpus = 1
    gpu_strongly_recommended = True
    default_resources_physical_cores_only = True
    _supported_problem_types = ["binary", "multiclass"]
    pin_tensors_on_load = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._init_wrapper_state()

    def _init_wrapper_state(self) -> None:
        self._prepared: tuple[Any, LoaderOutcome] | None = None
        self._outcomes: list[LoaderOutcome] = []
        self._gpu_fit: bool = False
        self._threads: int = 1
        self._event_log_override: Any = _UNSET

    @classmethod
    def _class_tags(cls) -> dict[str, Any]:
        return {"pickles_pretrained_weights": False}

    def _more_tags(self) -> dict[str, Any]:
        return {"can_refit_full": True}

    def _set_default_params(self) -> None:
        self._set_default_param_value(HP.MEMBERS, HP.DEFAULT_MEMBERS)
        self._set_default_param_value(HP.GROUPS, HP.DEFAULT_GROUPS)
        self._set_default_param_value(HP.ADAPTIVE_ENSEMBLE, False)
        self._set_default_param_value(HP.MODEL_SIZE, HP.DEFAULT_MODEL_SIZE)

    @classmethod
    def _estimate_memory_usage_static(cls, *, X: Any, **kwargs: Any) -> int:
        """Estimate memory as four times the frame's deep memory usage plus 8 GiB."""
        frame_bytes = int(X.memory_usage(index=True, deep=True).sum())
        return _ESTIMATE_FACTOR * frame_bytes + _ESTIMATE_CONSTANT

    def _fit(
        self,
        X: Any,
        y: Any,
        num_cpus: Any = None,
        num_gpus: Any = None,
        **kwargs: Any,
    ) -> None:
        with _restore_torch_threads(), timing.region("wrapper.fit"):
            self._fit_wrapped(X, y, num_cpus, num_gpus)

    def _fit_wrapped(self, X: Any, y: Any, num_cpus: Any, num_gpus: Any) -> None:
        gpu = num_gpus is not None and num_gpus != 0
        if gpu and not torch.cuda.is_available():
            raise AssertionError(
                "a GPU was requested for the fit, but the tensor library reports no accelerator"
            )
        if not gpu:
            self._log_cpu_fallback_warning(num_gpus=0 if num_gpus is None else num_gpus)
        X = self.preprocess(X, y=y)
        labels = np.asarray(y).reshape(-1)
        self.device = _FIT_ACCELERATOR if gpu else _CPU
        self._gpu_fit = gpu
        self._threads = max(1, int(num_cpus)) if num_cpus else 1
        flags = np.asarray(infer_categorical(X), dtype=bool)
        self._become_empty()
        start = time.perf_counter()
        predictor, outcome = self._construct()
        try:
            predictor.fit(X, labels, flags)
        except Exception as error:
            self._emit_failure(
                _EV_FIT_FAILED,
                lambda error=error: {
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "request_summary": _plain(predictor.request_summary),
                },
            )
            raise
        elapsed = time.perf_counter() - start
        self.model = predictor
        path = self._event_log()
        if path is not None:
            self._emit(
                path,
                _EV_FIT,
                {
                    "seconds": elapsed,
                    "loader": outcome.value,
                    "rows": int(labels.shape[0]),
                    "fit_summary": _plain(predictor.fit_summary),
                },
            )

    def _predict_proba(self, X: Any, **kwargs: Any) -> np.ndarray:
        with _restore_torch_threads(), timing.region("wrapper.predict"):
            return self._predict_wrapped(X, **kwargs)

    def _predict_wrapped(self, X: Any, **kwargs: Any) -> np.ndarray:
        X = self.preprocess(X, **kwargs)
        n = len(X)
        if self._gpu_fit and not self._designation().startswith("cuda"):
            raise RuntimeError(
                f"the model was fitted on an accelerator, but its device is {self.device!r}; "
                "change the device to an accelerator to predict"
            )
        if self.model is None:
            raise RuntimeError("the model holds no fitted state (it was never fitted or its fit failed)")
        if isinstance(self.model, Mapping):
            self._restore()
        predictor = self.model
        start = time.perf_counter()
        try:
            result = predictor.predict(X)
        except Exception as error:
            self._emit_failure(
                _EV_PREDICT_FAILED,
                lambda error=error: {
                    "rows": n,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "request_summary": _plain(predictor.request_summary),
                },
            )
            raise
        elapsed = time.perf_counter() - start
        path = self._event_log()
        if path is not None:
            self._emit(
                path,
                _EV_PREDICT,
                {
                    "seconds": elapsed,
                    "rows": n,
                    "request_summary": _plain(predictor.request_summary),
                },
            )
        values = np.asarray(result)
        classes = np.asarray(predictor.classes)
        _check_result(values, n, classes.shape[0])
        return self._scatter(values, classes)

    def _scatter(self, values: np.ndarray, classes: np.ndarray) -> np.ndarray:
        """Align probabilities to AutoGluon class codes, using zero for absent classes."""
        codes = classes.astype(np.intp, copy=False)
        n, k = values.shape
        if self.problem_type == "binary":
            hits = np.flatnonzero(codes == 1)
            if hits.size:
                return values[:, hits[0]]
            return np.zeros(n, dtype=values.dtype)
        count = self.num_classes if self.num_classes is not None else k
        if k == count and np.array_equal(codes, np.arange(count)):
            return values
        full = np.zeros((n, count), dtype=values.dtype)
        full[:, codes] = values
        return full

    def _construct(self) -> tuple[Any, LoaderOutcome]:
        params = self.params
        keep = params.get(HP.KEEP_CONTEXT, True)
        if type(keep) is not bool:
            raise ValueError(f"hyperparameter {HP.KEEP_CONTEXT!r} must be a bool, got {keep!r}")
        path = params.get(HP.CHECKPOINT_PATH)
        if path is None:
            raise KeyError(HP.CHECKPOINT_PATH)
        path = os.fspath(path)
        if not os.path.exists(path):
            raise FileNotFoundError(errno.ENOENT, "checkpoint file not found", path)
        if HP.CHECKPOINT_SHA256 not in params:
            raise KeyError(HP.CHECKPOINT_SHA256)
        digest = params[HP.CHECKPOINT_SHA256]
        members = params.get(HP.MEMBERS, HP.DEFAULT_MEMBERS)
        n_groups = params.get(HP.GROUPS, HP.DEFAULT_GROUPS)

        size = params.get(HP.MODEL_SIZE, HP.DEFAULT_MODEL_SIZE)
        high = params.get(HP.HIGH_PRECISION, False)
        attestation = params.get(HP.ATTESTATION_PATH)
        if attestation is not None:
            attestation = os.fspath(attestation)
        config = PredictorConfig(
            seed=self._model_seed(),
            members=members,
            adaptive_ensemble=params.get(HP.ADAPTIVE_ENSEMBLE, False),
            keep_context=keep,
            high_precision=high,
        )
        validate_groups(config.members, n_groups)
        device = self._torch_device()
        key = (os.path.realpath(path), digest, size, device, high, attestation)

        # This PyTorch setting affects all CPU operations in the worker process.
        if torch.get_num_threads() != self._threads:
            torch.set_num_threads(self._threads)

        with timing.region("wrapper.load_weights"):
            entry = _cache.get(key)
            if entry is None:
                with _cache_lock:
                    entry = _cache.get(key)
                    if entry is None:
                        host = load_host_weights(
                            path,
                            expected_digest=digest,
                            size=size,
                            task="classification",
                            attestation=attestation,
                        )
                        predictor = EnsemblePredictor(host.weights, device, config, n_groups=n_groups)
                        _cache[key] = _CacheEntry(predictor.bundle, host.info)
                        outcome = LoaderOutcome.BUILT
                        self._outcomes.append(outcome)
                        return predictor, outcome
            predictor = EnsemblePredictor(entry.bundle, device, config, n_groups=n_groups)
        outcome = LoaderOutcome.SHARED
        self._outcomes.append(outcome)
        return predictor, outcome

    def _model_seed(self) -> int:
        """Resolve the model seed to an integer."""
        seed = self.random_seed
        if seed is None or isinstance(seed, str) or seed == 0:
            return 0
        return int(seed)

    def _designation(self) -> str:
        device = self.device
        return device if isinstance(device, str) else str(device)

    def _torch_device(self) -> torch.device:
        """Resolve an unspecified CUDA index to the current device."""
        return resolve_device(self._designation())

    def _is_live(self) -> bool:
        model = self.model
        return model is not None and not isinstance(model, Mapping)

    def _become_empty(self) -> None:
        self.model = None
        self._prepared = None

    def _restore(self) -> None:
        """Load the saved fitted state into a live predictor."""
        state = self.model
        if not state:
            raise RuntimeError("the saved model holds no fitted state")
        if self._prepared is not None:
            predictor, outcome = self._prepared
        else:
            predictor, outcome = self._construct()
        start = time.perf_counter()
        device = self._torch_device()
        adopted = dict(state)
        if device.type == "cuda":
            records = adopted.get("records")
            if records:
                adopted["records"] = _map_tensors(records, _Pinner())
        predictor.import_state(adopted)
        elapsed = time.perf_counter() - start
        self.model = predictor
        self._prepared = None
        path = self._event_log()
        if path is not None:
            self._emit(
                path,
                _EV_RESTORE,
                {
                    "loader": outcome.value,
                    "members": _plain(predictor.members),
                    "context_size": _plain(adopted.get("context_size")),
                    "seconds": elapsed,
                },
            )

    def prepare_for_inference(self) -> None:
        """Load weights for a saved model in preparation for state restoration."""
        if not isinstance(self.model, Mapping) or self._prepared is not None:
            return
        start = time.perf_counter()
        with _restore_torch_threads():
            predictor, outcome = self._construct()
        elapsed = time.perf_counter() - start
        self._prepared = (predictor, outcome)
        path = self._event_log()
        if path is not None:
            self._emit(path, _EV_PREPARE, {"seconds": elapsed, "loader": outcome.value})

    def get_device(self) -> str:
        """Return the configured inference device."""
        return self.device

    def set_device(self, device: Any) -> None:
        """Set the device for the next restoration and save any live predictor state."""
        designation = device if isinstance(device, str) else str(device)
        if designation == self.device:
            return
        if self._is_live():
            self.model = self.model.export_state()
        self._prepared = None
        self.device = designation

    def _set_device(self, device: str) -> None:
        self.set_device(device)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(super().__getstate__())
        model = state.get("model")
        if model is not None and not isinstance(model, Mapping):
            state["model"] = model.export_state()
        state["_prepared"] = None
        state["_outcomes"] = []
        return state

    def _event_log(self) -> str | None:
        path = self._event_log_override
        if path is _UNSET:
            path = self.params.get(HP.EVENT_LOG) if self.params else None
        return None if path is None else os.fspath(path)

    def _emit(self, path: str, kind: str, quantities: dict[str, Any]) -> None:
        record = {
            "event": kind,
            "time": time.time(),
            "pid": os.getpid(),
            "model": self.name,
            "checkpoint_sha256": _plain(self.params.get(HP.CHECKPOINT_SHA256)),
        }
        record.update(quantities)
        try:
            _write_event(path, record)
        except Exception as error:  # writing an event never changes the outcome of the operation
            logger.warning("could not write event %r to %s: %s", kind, path, error)

    def _emit_failure(self, kind: str, quantities: Callable[[], dict[str, Any]]) -> None:
        path = self._event_log()
        if path is None:
            return
        try:
            content = quantities()
        except Exception as error:
            logger.warning("could not collect event %r: %s", kind, error)
            return
        self._emit(path, kind, content)

    @property
    def loader_outcomes(self) -> list[LoaderOutcome]:
        """Return a copy of the weight loading history for this model."""
        return list(self._outcomes)

    def live_predictor(self) -> PredictorLike:
        """Return the in-memory predictor, raising if it needs to be restored."""
        if not self._is_live():
            raise RuntimeError("the wrapper holds no live predictor")
        return self.model

    def set_event_log(self, path: str | os.PathLike[str] | None) -> None:
        """Same effect as the hyperparameter ``HP.EVENT_LOG`` for later events."""
        self._event_log_override = None if path is None else os.fspath(path)


def _check_result(values: np.ndarray, rows: int, classes: int) -> None:
    """Validate the probability matrix before scattering it into class order."""
    if values.ndim != 2:
        if not np.isfinite(values).all():
            raise FloatingPointError("the predictor returned a value that is not finite")
        raise ValueError(f"the predictor returned an array of {values.ndim} dimensions, expected 2")
    with np.errstate(over="ignore", invalid="ignore"):
        sums = np.einsum("ij->i", values)  # faster than sum(axis=1) for short rows
    if not np.isfinite(sums).all():
        if not np.isfinite(values).all():
            raise FloatingPointError("the predictor returned a value that is not finite")
        raise ValueError("a row of the predictor's result has a sum that is not a finite number")
    if sums.size and (sums.max() - 1 > _ROW_SUM_BOUND or 1 - sums.min() > _ROW_SUM_BOUND):
        raise ValueError("a row of the predictor's result does not sum to one")
    if values.shape != (rows, classes):
        raise ValueError(f"the predictor returned shape {values.shape}, expected {(rows, classes)}")
