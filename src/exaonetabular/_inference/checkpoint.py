"""Read verified checkpoint bytes and build device-resident weights.

Hash and deserialize the same captured bytes so a file replacement between
verification and loading cannot change the model.
"""

from __future__ import annotations

import enum
import errno
import json
import math
import mmap
import os
import queue
import re
import stat
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from types import TracebackType
from typing import Any, BinaryIO, NamedTuple, TypeVar

import torch

from exaonetabular._inference import timing
from exaonetabular._inference.common import ModelDescription, PrecisionConfig, StageDims
from exaonetabular._inference.device import resolve_device
from exaonetabular._inference.model import attention as _attention
from exaonetabular._inference.model.params import CellParameters, ContextParameters, TokenParameters

__all__ = [
    "ATTESTATION_KEYS",
    "CONTENT_SUFFIX",
    "ENGINE_LABEL",
    "METADATA_SETTINGS",
    "METADATA_STEP",
    "ROLE_ROTARY_FREQUENCIES",
    "CheckpointStage",
    "HostLoad",
    "HostWeights",
    "InfoRecord",
    "IoRecord",
    "RuntimeHandle",
    "VerifiedFile",
    "WeightBundle",
    "attach",
    "build_bundle",
    "failed_stage",
    "load_host_weights",
    "validate_settings",
    "verified_open",
    "warmup_parameters",
]

#: safetensors metadata key holding the settings record as JSON text
METADATA_SETTINGS: str = "settings"
#: optional decimal step counter on older checkpoints
METADATA_STEP: str = "step"
#: suffix of the content-addressed file: ``<digest>`` + CONTENT_SUFFIX
CONTENT_SUFFIX: str = ".safetensors"
#: item names of the attestation document (digest, source path, identity)
ATTESTATION_KEYS: dict[str, str] = {"digest": "sha256", "source": "source", "identity": "identity"}
#: item names of the identity object, in the order inode, size, ctime_ns, mtime_ns
IDENTITY_KEYS: tuple[str, str, str, str] = ("inode", "size", "ctime_ns", "mtime_ns")
#: the constant engine label of the info record
ENGINE_LABEL: str = "exaonetabular._inference"
ROLE_ROTARY_FREQUENCIES: str = "row/rotary-frequencies"

TASKS: tuple[str, str] = ("classification", "regression")


class CheckpointStage(enum.Enum):
    """Checkpoint loading stage associated with a failure."""

    VERIFICATION = "verification"
    SETTINGS = "settings"
    WEIGHTS = "weight loading"
    ATTACH = "attach"


def failed_stage(error: BaseException) -> CheckpointStage | None:
    """Return the checkpoint stage recorded on an exception, if available."""
    stage = getattr(error, "checkpoint_stage", None)
    return stage if isinstance(stage, CheckpointStage) else None


def _mark(error: BaseException, stage: CheckpointStage) -> BaseException:
    """Attach ``stage`` to ``error`` unless it already carries one."""
    if not isinstance(getattr(error, "checkpoint_stage", None), CheckpointStage):
        try:
            setattr(error, "checkpoint_stage", stage)
        except (AttributeError, TypeError):  # pragma: no cover - exotic exception types
            pass
    return error


_Error = TypeVar("_Error", bound=Exception)


def _fail(kind: type[_Error], stage: CheckpointStage, message: str) -> _Error:
    error = kind(message)
    _mark(error, stage)
    return error


@contextmanager
def _staged(stage: CheckpointStage) -> Iterator[None]:
    """Record the failing stage and release any tensors retained by the traceback."""
    try:
        yield
    except Exception as error:
        _mark(error, stage)
        traceback.clear_frames(error.__traceback__)
        raise


class IoRecord(NamedTuple):
    """File verification and deserialization metrics."""

    #: ``"full digest"`` or ``"attestation"``
    mode: str
    digest_computations: int
    digest_seconds: float
    resolved_path: str
    #: 0 until host load adds its part
    deserialisations: int = 0
    deserialise_seconds: float = 0.0


class InfoRecord(NamedTuple):
    """Digest, metadata and host I/O measurements for a loaded checkpoint."""

    #: lexical form of the path as given
    path: str
    digest: str
    step: int | None
    io: IoRecord
    #: Original settings before defaults are applied.
    settings: Mapping[str, Any]
    parameter_count: int
    engine: str = ENGINE_LABEL
    stable_cell_residual: bool = True


class VerifiedFile(NamedTuple):
    """Verified checkpoint stream, its digest and the recorded I/O measurements."""

    #: readable binary content of the verified file, positioned at its first byte
    file: BinaryIO
    digest: str
    io: IoRecord


MODE_FULL_DIGEST = "full digest"
MODE_ATTESTATION = "attestation"


def _path_text(path: object, what: str) -> str:
    try:
        text = os.fspath(path)  # type: ignore[call-overload]
    except TypeError:
        raise _fail(
            TypeError, CheckpointStage.VERIFICATION, f"{what} must be a path, got {path!r}"
        ) from None
    if isinstance(text, bytes):
        text = os.fsdecode(text)
    return text


def _lexical(path: str) -> str:
    """Remove redundant separators and current-directory components without resolving symlinks."""
    parts = [part for part in path.split("/") if part not in ("", ".")]
    joined = "/".join(parts)
    if path.startswith("/"):
        return "/" + joined
    return joined or "."


_CHUNK = 8 << 20  # read granularity of the digest pass
_RING = 4  # buffers in flight in the streaming (non-capturing) pass
_THREAD_MIN = 24 << 20  # below this size the pass runs in the calling thread
_HUGE_MIN = 4 << 20  # host buffers from this size on are anonymous mappings


def _host_buffer(size: int) -> Any:
    """A writable host buffer of ``size`` bytes, freed when the last reference goes."""
    if size < _HUGE_MIN:
        return bytearray(size)
    buffer = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    advice = getattr(mmap, "MADV_HUGEPAGE", None)
    if advice is not None:
        try:
            buffer.madvise(advice)
        except OSError:  # pragma: no cover - kernel without THP
            pass
    return buffer


def _read_into(fd: int, view: memoryview, offset: int) -> int:
    return os.preadv(fd, [view], offset)


class _Pump:
    """Pass chunks from the reader to the hashing thread, followed by a final ``None``."""

    def __init__(self) -> None:
        self.items: queue.SimpleQueue[tuple[memoryview, int] | None] = queue.SimpleQueue()
        self.error: BaseException | None = None


def _digest_stream(fd: int, size_hint: int) -> str:
    """Stream the file through reusable buffers to compute its SHA-256 digest."""
    import hashlib

    hasher = hashlib.sha256()
    if size_hint < _THREAD_MIN:
        buffer = bytearray(_CHUNK)
        view = memoryview(buffer)
        offset = 0
        while True:
            n = _read_into(fd, view, offset)
            if n == 0:
                break
            hasher.update(view[:n])
            offset += n
        return hasher.hexdigest()

    pump = _Pump()
    free: queue.SimpleQueue[memoryview] = queue.SimpleQueue()
    for _ in range(_RING):
        free.put(memoryview(bytearray(_CHUNK)))
    stop = threading.Event()

    def reader() -> None:
        offset = 0
        try:
            while not stop.is_set():
                view = free.get()
                n = _read_into(fd, view, offset)
                if n == 0:
                    break
                pump.items.put((view, n))
                offset += n
        except BaseException as error:  # handed to the hashing thread
            pump.error = error
        finally:
            pump.items.put(None)

    thread = threading.Thread(target=reader, name="exaonetabular._inference-digest", daemon=True)
    thread.start()
    try:
        while True:
            item = pump.items.get()
            if item is None:
                break
            view, n = item
            hasher.update(view[:n])
            free.put(view)
    finally:
        stop.set()
        free.put(memoryview(bytearray(0)))  # unblock a waiting reader
        thread.join()
    if pump.error is not None:
        raise pump.error
    return hasher.hexdigest()


def _read_all(fd: int, size_hint: int, hasher: Any | None) -> tuple[Any, int]:
    """Read the whole file behind ``fd`` into one private host buffer.

    Hash large files concurrently with the read. The returned length counts
    the bytes read, even if the file size changes after the first size check.
    """
    size = max(size_hint, 0)
    buffer = _host_buffer(size)
    whole = memoryview(buffer)
    extra: list[bytes] = []
    total = 0

    def fill(post: Callable[[memoryview, int], None]) -> int:
        offset = 0
        while offset < size:
            n = _read_into(fd, whole[offset : min(size, offset + _CHUNK)], offset)
            if n == 0:
                return offset
            post(whole[offset : offset + n], n)
            offset += n
        # Check for bytes appended after fstat.
        while True:
            chunk = os.pread(fd, _CHUNK, offset)
            if not chunk:
                return offset
            extra.append(chunk)
            post(memoryview(chunk), len(chunk))
            offset += len(chunk)

    if hasher is None:
        total = fill(lambda view, n: None)
    elif size < _THREAD_MIN:
        total = fill(lambda view, n: hasher.update(view))
    else:
        pump = _Pump()
        result = [0]

        def reader() -> None:
            try:
                result[0] = fill(lambda view, n: pump.items.put((view, n)))
            except BaseException as error:  # handed to the hashing thread
                pump.error = error
            finally:
                pump.items.put(None)

        thread = threading.Thread(target=reader, name="exaonetabular._inference-read", daemon=True)
        thread.start()
        try:
            while True:
                item = pump.items.get()
                if item is None:
                    break
                hasher.update(item[0])
        finally:
            thread.join()
        if pump.error is not None:
            raise pump.error
        total = result[0]

    if extra:
        grown = _host_buffer(total)
        target = memoryview(grown)
        target[:size] = whole[:size]
        position = size
        for chunk in extra:
            target[position : position + len(chunk)] = chunk
            position += len(chunk)
        target.release()
        whole.release()
        return grown, total
    whole.release()
    return buffer, total


_HEX64 = re.compile(r"[0-9a-f]{64}")
_WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH


def _open_readonly(path: str) -> int:
    """Open the file without blocking on special files."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    return os.open(path, flags)


def _clear_nonblock(fd: int) -> None:
    try:
        import fcntl

        fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) & ~os.O_NONBLOCK)
    except (ImportError, OSError, AttributeError):  # pragma: no cover
        pass


def _identity(st: os.stat_result) -> tuple[int, int, int, int]:
    return (st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns)


class _VerifiedScope(AbstractContextManager[VerifiedFile]):
    """Keep the checkpoint open while verifying and optionally capturing its contents."""

    def __init__(
        self,
        path: str,
        expected: object,
        attestation: str | None,
        capture: bool,
    ) -> None:
        self._path = path
        self._expected = expected
        self._attestation = attestation
        self._capture = capture
        self._fd = -1
        self._file: BinaryIO | None = None
        self._identity: tuple[int, int, int, int] | None = None
        self._buffer: Any = None
        self._length = 0
        self._size = 0
        self._region: Any = None
        self._content_path = ""

    # -- entry --------------------------------------------------------------
    def __enter__(self) -> VerifiedFile:
        region = timing.region("checkpoint.verify")
        region.__enter__()
        try:
            with _staged(CheckpointStage.VERIFICATION):
                if self._attestation is None:
                    result = self._enter_full()
                else:
                    result = self._enter_attested(self._attestation)
        except BaseException:
            self._close()
            region.__exit__(None, None, None)
            raise
        self._region = region
        return result

    def _enter_full(self) -> VerifiedFile:
        fd = _open_readonly(self._path)
        self._fd = fd
        st = os.fstat(fd)
        if stat.S_ISDIR(st.st_mode):
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), self._path)
        _clear_nonblock(fd)
        self._size = st.st_size
        resolved = os.path.realpath(self._path)
        start = time.perf_counter()
        if self._capture:
            import hashlib

            hasher = hashlib.sha256()
            self._buffer, self._length = _read_all(fd, st.st_size, hasher)
            digest = hasher.hexdigest()
        else:
            digest = _digest_stream(fd, st.st_size)
        seconds = time.perf_counter() - start
        expected = self._expected
        if expected is not None and (type(expected) is not str or expected != digest):
            self._buffer = None
            raise ValueError(
                f"checkpoint digest mismatch: expected {expected!r}, computed {digest!r} ({self._path})"
            )
        io = IoRecord(MODE_FULL_DIGEST, 1, max(0.0, seconds), resolved)
        return VerifiedFile(self._hand_out(), digest, io)

    def _enter_attested(self, attestation: str) -> VerifiedFile:
        # Resolve symlinks before looking up adjacent content by digest.
        document_path = os.path.realpath(attestation, strict=True)
        with open(document_path, "rb") as handle:
            raw = handle.read()
        try:
            document = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"attestation document is not valid JSON: {attestation}") from error
        if not isinstance(document, dict):
            raise ValueError(f"attestation document is not a JSON object: {attestation}")
        missing = [key for key in ATTESTATION_KEYS.values() if key not in document]
        if missing:
            raise ValueError(f"attestation document lacks item(s) {missing}: {attestation}")
        digest = document[ATTESTATION_KEYS["digest"]]
        source = document[ATTESTATION_KEYS["source"]]
        identity = document[ATTESTATION_KEYS["identity"]]

        if type(digest) is not str or _HEX64.fullmatch(digest) is None:
            raise ValueError(f"attested digest is not 64 lower-case hexadecimal characters: {digest!r}")
        expected = self._expected
        if type(expected) is not str or expected != digest:
            raise ValueError(f"attested digest {digest!r} does not equal the expected digest {expected!r}")

        directory = os.path.dirname(document_path)
        content_path = os.path.join(directory, digest + CONTENT_SUFFIX)
        requested = os.path.realpath(self._path)
        matches = requested == content_path
        if not matches and type(source) is str and ".." not in source.split("/"):
            matches = requested == _lexical(source)
        if not matches:
            raise ValueError(
                f"requested checkpoint path {self._path!r} matches neither the attested source "
                f"{source!r} nor the content-addressed file {content_path!r}"
            )

        attested = _attested_identity(identity)

        fd = _open_readonly(content_path)
        self._fd = fd
        st = os.fstat(fd)
        if stat.S_ISDIR(st.st_mode):
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), content_path)
        _check_permissions(st, content_path)
        if _identity(st) != attested:
            raise ValueError(
                f"identity of {content_path!r} {_identity(st)} differs from the attested identity {attested}"
            )
        _clear_nonblock(fd)
        self._identity = attested
        self._content_path = content_path
        self._size = st.st_size
        io = IoRecord(MODE_ATTESTATION, 0, 0.0, content_path)
        return VerifiedFile(self._hand_out(), digest, io)

    def _hand_out(self) -> BinaryIO:
        # Keep the original descriptor open for the exit check even if the caller
        # closes the returned file object.
        user_fd = os.dup(self._fd)
        try:
            os.lseek(user_fd, 0, os.SEEK_SET)
            handle = os.fdopen(user_fd, "rb")
        except BaseException:
            os.close(user_fd)
            raise
        self._file = handle
        return handle  # type: ignore[return-value]

    # -- content for host load ---------------------------------------------
    def content(self) -> tuple[Any, int]:
        """``(buffer, length)``: the verified content in a private host buffer."""
        if self._buffer is None:
            self._buffer, self._length = _read_all(self._fd, self._size, None)
        return self._buffer, self._length

    def release(self) -> None:
        self._buffer = None

    # -- exit ---------------------------------------------------------------
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        region, self._region = self._region, None
        try:
            if exc_type is None and self._identity is not None:
                with _staged(CheckpointStage.VERIFICATION):
                    self._exit_check()
        finally:
            self._close()
            if region is not None:
                region.__exit__(None, None, None)

    def _exit_check(self) -> None:
        st = os.fstat(self._fd)
        path = self._content_path
        _check_permissions(st, path)
        if _identity(st) != self._identity:
            raise ValueError(
                f"the content-addressed file {path!r} changed while it was in use: "
                f"identity {_identity(st)} instead of {self._identity}"
            )

    def _close(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except OSError:  # pragma: no cover
                pass
            self._file = None
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:  # pragma: no cover
                pass
            self._fd = -1


def _attested_identity(identity: object) -> tuple[int, int, int, int]:
    if (
        not isinstance(identity, dict)
        or len(identity) != len(IDENTITY_KEYS)
        or any(key not in identity for key in IDENTITY_KEYS)
    ):
        raise ValueError(
            f"attested identity must hold exactly the items {list(IDENTITY_KEYS)}, got {identity!r}"
        )
    values = tuple(identity[key] for key in IDENTITY_KEYS)
    if any(type(value) is not int for value in values):
        raise ValueError(f"attested identity items must be integers, got {identity!r}")
    return values  # type: ignore[return-value]


def _check_permissions(st: os.stat_result, path: str) -> None:
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"content-addressed file {path!r} is not a regular file")
    if st.st_mode & _WRITE_BITS:
        raise ValueError(f"content-addressed file {path!r} has a write-permission bit set")


def verified_open(
    path: str | os.PathLike[str],
    expected_digest: str | None = None,
    *,
    attestation: str | os.PathLike[str] | None = None,
) -> AbstractContextManager[VerifiedFile]:
    """Verify the file digest or attestation before yielding the open file."""
    text = _path_text(path, "checkpoint path")
    attest = None if attestation is None else _path_text(attestation, "attestation path")
    return _VerifiedScope(text, expected_digest, attest, capture=False)


_INT, _BOOL, _REAL, _MARKER, _MARKER_OR_TRUE = range(5)

_GENERATION = "v2"
_LARGE = "large"
_VARIANT = "log"
_QUANTILES = 999

# Fill missing settings from the supported architecture and reject incompatible overrides.
_FIXED: dict[str, tuple[int, Any]] = {
    "quantile_outputs": (_INT, _QUANTILES),
    "embed_width": (_INT, 256),
    "ff_factor": (_INT, 2),
    "activation": (_MARKER, "gelu"),
    "dropout": (_REAL, 0.0),
    "pre_norm": (_BOOL, True),
    "norm_without_bias": (_BOOL, True),
    "zero_init_outputs": (_BOOL, False),
    "group_size": (_INT, 3),
    "group_mode": (_MARKER, "circular"),
    "column_labels": (_BOOL, True),
    "column_affine": (_BOOL, False),
    "column_layers": (_INT, 6),
    "summary_vectors": (_INT, 256),
    "column_heads": (_INT, 8),
    "column_query_scaling": (_MARKER_OR_TRUE, _VARIANT),
    "column_position_tokens": (_INT, 0),
    "bounded_column_scale": (_BOOL, False),
    "alternate_layer_order": (_BOOL, False),
    "row_layers": (_INT, 6),
    "row_heads": (_INT, 8),
    "row_tokens": (_INT, 4),
    "rotary_base": (_REAL, 100000.0),
    "rotary_adjacent_pairs": (_BOOL, False),
    "context_layers": (_INT, 24),
    "context_heads": (_INT, 16),
    "context_query_scaling": (_MARKER_OR_TRUE, _VARIANT),
}

_SETTING_FIELDS = {"generation", "size", "class_capacity", "recompute", *_FIXED}


def _conforms(rule: int, value: object, canonical: Any) -> bool:
    if rule == _INT:
        return type(value) is int and value == canonical
    if rule == _BOOL:
        return type(value) is bool and value is canonical
    if rule == _REAL:
        return type(value) in (int, float) and value == canonical
    if rule == _MARKER:
        return type(value) is str and value == canonical
    # marker of the supported variant, or exactly the boolean true
    return value is True or (type(value) is str and value == canonical)


def _refuse(message: str) -> ValueError:
    return _fail(
        ValueError,
        CheckpointStage.SETTINGS,
        f"settings record refused: {message}",
    )


def validate_settings(
    record: Mapping[str, Any],
    task: str | None = None,
    size: str | None = None,
) -> dict[str, Any]:
    """Validate checkpoint settings and fill in supported defaults."""
    if not isinstance(record, Mapping):
        raise _refuse(f"expected a mapping, got {type(record).__name__}")
    for key in record:
        if type(key) is not str or key not in _SETTING_FIELDS:
            raise _refuse(f"unknown setting {key!r}")

    stored_size = record.get("size")
    if type(stored_size) is not str or stored_size != _LARGE:
        raise _refuse(f"unsupported checkpoint size {stored_size!r}, expected {_LARGE!r}")
    if size is not None and (type(size) is not str or size != stored_size):
        raise _refuse(f"requested size {size!r} does not match the stored profile {stored_size!r}")

    if "generation" not in record:
        raise _refuse("missing the v1.5 generation marker")
    generation = record["generation"]
    if type(generation) is not str or generation != _GENERATION:
        raise _refuse(f"unsupported generation {generation!r}")

    capacity = record.get("class_capacity", 10)
    if type(capacity) is not int or capacity not in (10, 0):
        raise _refuse(f"class capacity must be the integer 10 or 0, got {capacity!r}")

    if task is not None:
        if type(task) is not str or task not in TASKS:
            raise _refuse(f"unknown task {task!r}")
        if (task == "classification") != (capacity == 10):
            raise _refuse(f"class capacity {capacity} does not fit the task {task!r}")

    recompute = record.get("recompute", False)
    if type(recompute) is not bool:
        raise _refuse(f"recomputation switch must be a boolean, got {recompute!r}")

    result: dict[str, Any] = {
        "generation": _GENERATION,
        "size": _LARGE,
        "class_capacity": capacity,
        "recompute": recompute,
    }
    for name, (rule, canonical) in _FIXED.items():
        if name in record and not _conforms(rule, record[name], canonical):
            raise _refuse(f"{name} = {record[name]!r} differs from the supported value {canonical!r}")
        result[name] = canonical
    return result


# Cell embedding width, group size, periodic frequencies, rank features and class capacity.
_E, _G, _F, _Q, _K = 256, 3, 32, 8, 10
# Layers per axis, summary vectors, column tokens and row tokens.
_L, _M, _U, _T = 6, 256, 8, 4
# Attention heads for columns, rows and context, respectively.
_HC, _HR, _HI = 8, 8, 16
# Context width, context layer count and row gate hidden width.
_D, _LI, _J = 1024, 24, 64
_C = _E // _HR
_ROTARY_BASE = 100000.0

_BLOCK_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("qkv_weight", "query-key-value/weight"),
    ("qkv_bias", "query-key-value/bias"),
    ("output_weight", "attention-output/weight"),
    ("output_bias", "attention-output/bias"),
    ("query_gain", "query-norm/gain"),
    ("context_gain", "context-norm/gain"),
    ("ff_gain", "feedforward-norm/gain"),
    ("ff_in_weight", "feedforward-in/weight"),
    ("ff_in_bias", "feedforward-in/bias"),
    ("ff_out_weight", "feedforward-out/weight"),
    ("ff_out_bias", "feedforward-out/bias"),
)


def _block_shapes(prefix: str, width: int) -> list[tuple[str, tuple[int, ...]]]:
    w = width
    shapes = (
        (3 * w, w), (3 * w,), (w, w), (w,), (w,), (w,), (w,), (2 * w, w), (2 * w,), (w, 2 * w), (w,),
    )
    return [(prefix + suffix, shape) for (_, suffix), shape in zip(_BLOCK_SUFFIXES, shapes)]


def _role_table() -> dict[str, tuple[int, ...]]:
    """Tensor shapes for the large classification checkpoint."""
    roles: list[tuple[str, tuple[int, ...]]] = [
        ("cell/value/weight", (_E, _G)),
        ("cell/value/bias", (_E,)),
        ("cell/periodic-numerical/frequencies", (_G, _F)),
        ("cell/periodic-numerical/weight", (_E, 2 * _F)),
        ("cell/periodic-categorical/frequencies", (_G, _F)),
        ("cell/periodic-categorical/weight", (_E, 2 * _F)),
        ("cell/rank/weight", (_E, _Q * _G)),
        ("cell/missing/weight", (_E, _G)),
        ("cell/label/weight", (_E, _K)),
        ("cell/label/bias", (_E,)),
    ]
    blocks: list[tuple[str, tuple[int, ...]]] = []
    for layer in range(_L):
        blocks.append((f"column/{layer}/summary-vectors", (_M, _E)))
        blocks += _block_shapes(f"column/{layer}/gather/", _E)
        blocks.append((f"column/{layer}/gather/head-scale", (_HC,)))
        blocks += _block_shapes(f"column/{layer}/spread/", _E)
    roles += blocks
    roles += [
        ("column-scale/tokens", (_U, _E)),
        ("column-scale/weight", (_E, _U * _E)),
        ("column-scale/bias", (_E,)),
    ]
    row: list[tuple[str, tuple[int, ...]]] = []
    for layer in range(_L):
        row += _block_shapes(f"row/{layer}/", _E)
        row += [
            (f"row/{layer}/head-scale", (_HR,)),
            (f"row/{layer}/gate-in/weight", (_J, _C)),
            (f"row/{layer}/gate-in/bias", (_J,)),
            (f"row/{layer}/gate-out/weight", (_C, _J)),
            (f"row/{layer}/gate-out/bias", (_C,)),
        ]
    roles += row
    roles += [
        ("row/tokens", (_T, _E)),
        ("row/final-norm/gain", (_E,)),
        ("row/stored-rotary-frequencies", (_C // 2,)),
    ]
    context: list[tuple[str, tuple[int, ...]]] = []
    for layer in range(_LI):
        context += _block_shapes(f"context/{layer}/", _D)
        context.append((f"context/{layer}/head-scale", (_HI,)))
    roles += context
    roles += [
        ("context/final-norm/gain", (_D,)),
        ("context/label/weight", (_D, _K)),
        ("context/label/bias", (_D,)),
        ("head/norm/gain", (_D,)),
        ("head/hidden-in/weight", (2 * _D, _D)),
        ("head/hidden-out/weight", (_D, 2 * _D)),
        ("head/output/weight", (_K, _D)),
        ("head/output/bias", (_K,)),
    ]
    return dict(roles)


_ROLES = _role_table()
_REGRESSION_ROLES = {
    **_ROLES,
    "cell/label/weight": (_E, 1),
    "context/label/weight": (_D, 1),
    "head/output/weight": (_QUANTILES, _D),
    "head/output/bias": (_QUANTILES,),
}


def _numel(shape: tuple[int, ...]) -> int:
    return math.prod(shape)


def _describe(canonical: Mapping[str, Any]) -> ModelDescription:
    """Model description of a validated large checkpoint."""
    capacity = canonical["class_capacity"]
    return ModelDescription(
        size="large",
        embed_width=_E,
        blocks=canonical["column_layers"],
        summary_vectors=canonical["summary_vectors"],
        column_tokens=_U,
        column_heads=canonical["column_heads"],
        row_heads=canonical["row_heads"],
        context_heads=canonical["context_heads"],
        row_tokens=canonical["row_tokens"],
        context_width=_E * canonical["row_tokens"],
        context_layers=canonical["context_layers"],
        ff_factor=canonical["ff_factor"],
        group_size=canonical["group_size"],
        periodic_frequencies=_F,
        rank_features=_Q,
        class_capacity=capacity,
        head_outputs=capacity or canonical["quantile_outputs"],
        recompute=canonical["recompute"],
    )


class HostWeights:
    """Model tensors in host memory, stored in single precision.

    All roles share one flat host tensor backed by the captured checkpoint bytes.
    """

    __slots__ = ("_base", "_description", "_info", "_nbytes", "_offsets", "_tensors")

    def __init__(
        self,
        base: torch.Tensor,
        offsets: Mapping[str, tuple[int, tuple[int, ...]]],
        description: ModelDescription,
        info: InfoRecord | None = None,
    ) -> None:
        self._base = base
        self._offsets = dict(offsets)
        self._tensors = {
            role: base[start : start + _numel(shape)].view(shape)
            for role, (start, shape) in self._offsets.items()
        }
        self._nbytes = 4 * sum(_numel(shape) for _, shape in self._offsets.values())
        self._description = description
        self._info = info

    @property
    def tensors(self) -> Mapping[str, torch.Tensor]:
        """Host tensor for each checkpoint role."""
        return self._tensors

    @property
    def nbytes(self) -> int:
        """Size of the tensor data in bytes."""
        return self._nbytes

    @property
    def description(self) -> ModelDescription:
        return self._description

    @property
    def info(self) -> InfoRecord | None:
        """Metadata from loading this checkpoint."""
        return self._info


class HostLoad(NamedTuple):
    """Verified host tensors, model dimensions and checkpoint metadata."""

    weights: HostWeights
    description: ModelDescription
    info: InfoRecord


def _weights_error(message: str) -> RuntimeError:
    return _fail(RuntimeError, CheckpointStage.WEIGHTS, message)


class _Parsed(NamedTuple):
    """Parsed header and offsets into the checkpoint data buffer."""

    entries: dict[str, Any]
    metadata: dict[str, Any]
    buffer: Any
    data_start: int
    data_length: int


def _deserialise(buffer: Any, length: int) -> _Parsed:
    """Parse the safetensors header in place (no tensor bytes are touched)."""
    view = memoryview(buffer)
    try:
        if length < 8:
            raise _weights_error("checkpoint is too short to be a safetensors file")
        header_length = int.from_bytes(view[:8], "little")
        if header_length > length - 8:
            raise _weights_error("checkpoint header length exceeds the file size")
        try:
            header = json.loads(bytes(view[8 : 8 + header_length]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise _weights_error("checkpoint header is not valid JSON") from error
    finally:
        view.release()
    if not isinstance(header, dict):
        raise _weights_error("checkpoint header is not a JSON object")
    metadata = header.pop("__metadata__", None)
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise _weights_error("checkpoint metadata is not a JSON object")
    data_start = 8 + header_length
    return _Parsed(header, metadata, buffer, data_start, length - data_start)


def _stored_settings(parsed: _Parsed) -> Any:
    if METADATA_SETTINGS not in parsed.metadata:
        raise _refuse("checkpoint is missing the v1.5 settings metadata")
    text = parsed.metadata[METADATA_SETTINGS]
    if type(text) is not str:
        raise _refuse("the stored settings entry is not text")
    try:
        record = json.loads(text)
    except json.JSONDecodeError as error:
        raise _refuse("the stored settings record is not valid JSON") from error
    return record


_STEP = re.compile(r"-?[0-9]+")


def _stored_step(metadata: Mapping[str, Any]) -> int | None:
    if METADATA_STEP not in metadata:
        return None
    text = metadata[METADATA_STEP]
    if type(text) is not str or _STEP.fullmatch(text) is None:
        raise _weights_error(f"checkpoint step counter is not an integer: {text!r}")
    return int(text)


def _match_roles(
    entries: Mapping[str, Any],
    data_length: int,
    roles: Mapping[str, tuple[int, ...]],
) -> dict[str, tuple[int, tuple[int, ...]]]:
    """Validate tensor names, shapes and ranges against the selected model."""
    names = set(entries)
    missing = [role for role in roles if role not in names]
    extra = sorted(names.difference(roles))
    if missing or extra:
        raise _weights_error(
            f"stored weight set does not match: {len(missing)} missing role(s) {missing[:5]}, "
            f"{len(extra)} additional tensor(s) {extra[:5]}"
        )
    offsets: dict[str, tuple[int, tuple[int, ...]]] = {}
    spans: list[tuple[int, int]] = []
    for role, shape in roles.items():
        entry = entries[role]
        if not isinstance(entry, dict):
            raise _weights_error(f"malformed header entry for {role!r}")
        stored = entry.get("shape")
        if (
            not isinstance(stored, list)
            or any(type(n) is not int for n in stored)
            or tuple(stored) != shape
        ):
            raise _weights_error(f"role {role!r} has shape {stored!r}, expected {list(shape)}")
        if entry.get("dtype") != "F32":
            raise _weights_error(f"role {role!r} has element type {entry.get('dtype')!r}, expected F32")
        span = entry.get("data_offsets")
        if (
            not isinstance(span, list)
            or len(span) != 2
            or any(type(n) is not int for n in span)
            or not 0 <= span[0] <= span[1] <= data_length
            or span[1] - span[0] != 4 * _numel(shape)
            or span[0] % 4
        ):
            raise _weights_error(f"role {role!r} has invalid data offsets {span!r}")
        spans.append((span[0], span[1]))
        offsets[role] = (span[0] // 4, shape)
    spans.sort()
    position = 0
    for begin, end in spans:
        if begin != position:
            raise _weights_error("checkpoint data section has gaps or overlapping tensors")
        position = end
    if position != data_length:
        raise _weights_error("checkpoint data section has trailing bytes")
    return offsets


def _host_base(parsed: _Parsed) -> torch.Tensor:
    """The data section as a flat single-precision host tensor (zero-copy when aligned)."""
    count = parsed.data_length // 4
    if count == 0:
        return torch.empty(0, dtype=torch.float32)
    if parsed.data_start % 4 == 0:
        return torch.frombuffer(parsed.buffer, dtype=torch.float32, count=count, offset=parsed.data_start)
    # unusual header padding: realign the data section once
    aligned = _host_buffer(parsed.data_length)
    target = memoryview(aligned)
    source = memoryview(parsed.buffer)
    target[:] = source[parsed.data_start : parsed.data_start + parsed.data_length]
    target.release()
    source.release()
    return torch.frombuffer(aligned, dtype=torch.float32, count=count)


def load_host_weights(
    path: str | os.PathLike[str],
    *,
    task: str = "classification",
    expected_digest: str | None = None,
    size: str | None = None,
    attestation: str | os.PathLike[str] | None = None,
) -> HostLoad:
    """Verify and load the checkpoint into host memory."""
    with _staged(CheckpointStage.WEIGHTS), timing.region("checkpoint.host_load"):
        return _load_host_weights(path, task, expected_digest, size, attestation)


def _load_host_weights(
    path: object,
    task: Any,
    expected_digest: Any,
    size: Any,
    attestation: object,
) -> HostLoad:
    """Verify the file and map its tensor roles into a shared host buffer."""
    text = _path_text(path, "checkpoint path")
    attest = None if attestation is None else _path_text(attestation, "attestation path")
    scope = _VerifiedScope(text, expected_digest, attest, capture=True)
    with scope as verified:
        start = time.perf_counter()
        try:
            buffer, length = scope.content()
            parsed = _deserialise(buffer, length)
        finally:
            scope.release()
            buffer = None
        seconds = time.perf_counter() - start
    if parsed.metadata:
        stored = _stored_settings(parsed)
        canonical = validate_settings(stored, task, size)
    else:
        # The estimator selects the task. _match_roles checks every tensor against it.
        stored = {}
        profile = {"generation": _GENERATION, "size": _LARGE, "class_capacity": 0 if task == "regression" else _K}
        canonical = validate_settings(profile, task, size)
    description = _describe(canonical)
    roles = _ROLES if description.class_capacity else _REGRESSION_ROLES
    offsets = _match_roles(parsed.entries, parsed.data_length, roles)
    step = _stored_step(parsed.metadata)
    start_assembly = time.perf_counter()
    base = _host_base(parsed)
    del parsed
    io = verified.io._replace(
        deserialisations=1,
        deserialise_seconds=max(0.0, seconds + time.perf_counter() - start_assembly),
    )
    info = InfoRecord(
        path=_lexical(text),
        digest=verified.digest,
        step=step,
        io=io,
        settings=stored,
        parameter_count=sum(_numel(shape) for shape in roles.values()),
    )
    weights = HostWeights(base, offsets, description, info)
    return HostLoad(weights, description, info)


_ALIGN = 16  # device placement granularity in elements (64 bytes)


def _align(n: int) -> int:
    return -(-n // _ALIGN) * _ALIGN


def _rotary_frequencies() -> torch.Tensor:
    """``f[j] = theta^(-2j/C)``, ``j = 0 .. C/2 - 1``, single precision on the host."""
    exponents = torch.arange(0, _C // 2, dtype=torch.float64) * (-2.0 / _C)
    return torch.pow(torch.tensor(_ROTARY_BASE, dtype=torch.float64), exponents).to(torch.float32)


def _parse_device(device: torch.device | str) -> torch.device:
    """A ``torch.device`` from the argument, index kept as given (``ValueError`` if invalid)."""
    if isinstance(device, torch.device):
        dev = device
    else:
        if not isinstance(device, str):
            raise ValueError(f"device must be a torch.device or a string, got {device!r}")
        try:
            dev = torch.device(device)
        except (RuntimeError, ValueError) as error:
            raise ValueError(f"invalid device {device!r}") from error
    if dev.type == "cpu":
        return torch.device("cpu")
    return dev


def _precision_of(precision: PrecisionConfig | None) -> PrecisionConfig:
    if precision is None:
        return PrecisionConfig()
    if not isinstance(precision, PrecisionConfig):
        raise ValueError(f"precision must be a PrecisionConfig, got {precision!r}")
    return precision


class _Placement(NamedTuple):
    total: int  # elements of the flat device buffer
    roles: dict[str, tuple[int, tuple[int, ...]]]  # role -> (device offset, shape)
    runs: list[tuple[int, int, int]]  # (host start, device start, elements)
    rotary: int  # device offset of the rotary frequencies


def _place(offsets: Mapping[str, tuple[int, tuple[int, ...]]]) -> _Placement:
    """Device layout: host order, 64-byte aligned starts, contiguous runs coalesced."""
    order = sorted(offsets.items(), key=lambda item: item[1][0])
    roles: dict[str, tuple[int, tuple[int, ...]]] = {}
    runs: list[list[int]] = []
    position = 0
    for role, (host_start, shape) in order:
        n = _numel(shape)
        device_start = _align(position)
        roles[role] = (device_start, shape)
        last = runs[-1] if runs else None
        if last is not None and last[0] + last[2] == host_start and last[1] + last[2] == device_start:
            last[2] += n
        else:
            runs.append([host_start, device_start, n])
        position = device_start + n
    rotary = _align(position)
    copies = [(host, device, count) for host, device, count in runs]
    return _Placement(rotary + _C // 2, roles, copies, rotary)


class WeightBundle:
    """The on-device form of the weight set for one device and one precision configuration.

    Predictors can share the complete bundle. It retains the aligned source
    tensors as well as the buffers prepared for attention and column summaries.
    """

    __slots__ = (
        "_cell",
        "_context",
        "_description",
        "_device",
        "_dims",
        "_flat",
        "_info",
        "_precision",
        "_roles",
        "_rotary",
        "_tokens",
        "__weakref__",
    )

    def __init__(self) -> None:  # filled by build_bundle
        self._cell: CellParameters | None = None
        self._tokens: TokenParameters | None = None
        self._context: ContextParameters | None = None
        self._info: InfoRecord | None = None

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def precision(self) -> PrecisionConfig:
        return self._precision

    @property
    def description(self) -> ModelDescription:
        return self._description

    @property
    def dims(self) -> StageDims:
        """Model dimensions for the selected inference precision."""
        return self._dims

    @property
    def info(self) -> InfoRecord | None:
        """The info record of the cold load that produced the host weight set, if attached."""
        return self._info

    def tensor(self, role: str) -> torch.Tensor:
        """Return the device tensor for the requested checkpoint role."""
        if role == ROLE_ROTARY_FREQUENCIES:
            return self._rotary
        return self._roles[role]

    @property
    def roles(self) -> tuple[str, ...]:
        """Tensor role names held by the bundle."""
        return tuple(self._roles)

    @property
    def cell(self) -> CellParameters:
        assert self._cell is not None
        return self._cell

    @property
    def tokens(self) -> TokenParameters:
        assert self._tokens is not None
        return self._tokens

    @property
    def context(self) -> ContextParameters:
        assert self._context is not None
        return self._context

    def __repr__(self) -> str:
        return f"WeightBundle(device={self._device}, precision={self._precision})"


def _cell_parameters(tensor: Callable[[str], torch.Tensor]) -> CellParameters:
    """Resolve the cell layer's checkpoint roles for inference and kernel warm-up."""
    return CellParameters(
        column_tokens=tensor("column-scale/tokens"),
        row_tokens=tensor("row/tokens"),
        value_weight=tensor("cell/value/weight"),
        value_bias=tensor("cell/value/bias"),
        numeric_frequencies=tensor("cell/periodic-numerical/frequencies"),
        numeric_weight=tensor("cell/periodic-numerical/weight"),
        categorical_frequencies=tensor("cell/periodic-categorical/frequencies"),
        categorical_weight=tensor("cell/periodic-categorical/weight"),
        rank_weight=tensor("cell/rank/weight"),
        missing_weight=tensor("cell/missing/weight"),
        label_weight=tensor("cell/label/weight"),
        label_bias=tensor("cell/label/bias"),
    )


def _block_weights(
    tensor: Callable[[str], torch.Tensor],
    prefix: str,
    **extra: torch.Tensor,
) -> _attention.BlockWeights:
    fields = {field: tensor(prefix + suffix) for field, suffix in _BLOCK_SUFFIXES}
    return _attention.BlockWeights(**fields, **extra)


def _make_blocks(
    tensor: Callable[[str], torch.Tensor],
    *,
    layers: int = _L,
    context_layers: int = _LI,
) -> tuple[TokenParameters, tuple[_attention.Block, ...]]:
    """Use the same block definitions for the checkpoint and a single synthetic layer."""
    BlockConfig, Block, Scaling = _attention.BlockConfig, _attention.Block, _attention.Scaling
    gather_cfg = BlockConfig(width=_E, heads=_HC, rotary=False, scaling=Scaling.LOG)
    spread_cfg = BlockConfig(width=_E, heads=_HC, rotary=False, scaling=Scaling.NONE)
    row_cfg = BlockConfig(width=_E, heads=_HR, rotary=True, scaling=Scaling.GATED_LOG)
    context_cfg = BlockConfig(width=_D, heads=_HI, rotary=False, scaling=Scaling.LOG)

    column = []
    for layer in range(layers):
        prefix = f"column/{layer}/"
        gather = Block(
            gather_cfg, _block_weights(tensor, prefix + "gather/", head_scale=tensor(prefix + "gather/head-scale"))
        )
        spread = Block(spread_cfg, _block_weights(tensor, prefix + "spread/"))
        vectors = tensor(prefix + "summary-vectors").clone()
        column.append(_attention.ColumnLayer(gather, spread, vectors))
    row = []
    for layer in range(layers):
        prefix = f"row/{layer}/"
        row.append(
            Block(
                row_cfg,
                _block_weights(
                    tensor,
                    prefix,
                    head_scale=tensor(prefix + "head-scale"),
                    gate_in_weight=tensor(prefix + "gate-in/weight"),
                    gate_in_bias=tensor(prefix + "gate-in/bias"),
                    gate_out_weight=tensor(prefix + "gate-out/weight"),
                    gate_out_bias=tensor(prefix + "gate-out/bias"),
                ),
            )
        )
    context = []
    for layer in range(context_layers):
        prefix = f"context/{layer}/"
        context.append(
            Block(context_cfg, _block_weights(tensor, prefix, head_scale=tensor(prefix + "head-scale")))
        )
    tokens = TokenParameters(
        column_layers=tuple(column),
        row_blocks=tuple(row),
        scale_weight=tensor("column-scale/weight"),
        scale_bias=tensor("column-scale/bias"),
        row_gain=tensor("row/final-norm/gain"),
    )
    return tokens, tuple(context)


def warmup_parameters(
    device: torch.device,
    *,
    regression: bool,
) -> tuple[CellParameters, TokenParameters, _attention.Block]:
    """Build zero-valued cell parameters and one block of each attention type."""
    shapes = _REGRESSION_ROLES if regression else _ROLES

    def zero(role: str) -> torch.Tensor:
        return torch.zeros(shapes[role], dtype=torch.float32, device=device)

    tokens, (context,) = _make_blocks(zero, layers=1, context_layers=1)
    return _cell_parameters(zero), tokens, context


def build_bundle(
    weights: HostWeights,
    device: torch.device | str,
    precision: PrecisionConfig | None = None,
    *,
    info: InfoRecord | None = None,
) -> WeightBundle:
    """Place the source tensors on the device and prepare the execution buffers."""
    with _staged(CheckpointStage.WEIGHTS), timing.region("checkpoint.device_build"):
        return _build_bundle(weights, device, precision, info)


def _build_bundle(
    weights: HostWeights,
    device: Any,
    precision: Any,
    info: Any,
) -> WeightBundle:
    """Pack source tensors in a flat allocation before preparing the model blocks."""
    if not isinstance(weights, HostWeights):
        raise ValueError(f"weights must be a HostWeights, got {type(weights).__name__}")
    dev = resolve_device(_parse_device(device))
    config = _precision_of(precision)
    if info is not None and not isinstance(info, InfoRecord):
        raise ValueError(f"info must be an InfoRecord, got {type(info).__name__}")
    placement = _place(weights._offsets)
    base = weights._base
    with torch.no_grad():
        flat = torch.empty(placement.total, dtype=torch.float32, device=dev)
        for host_start, device_start, n in placement.runs:
            flat[device_start : device_start + n].copy_(base[host_start : host_start + n])
        rotary = flat[placement.rotary : placement.rotary + _C // 2]
        rotary.copy_(_rotary_frequencies())
        roles = {
            role: flat[start : start + _numel(shape)].view(shape)
            for role, (start, shape) in sorted(
                placement.roles.items(), key=lambda item: _ROLE_ORDER.get(item[0], 0)
            )
        }
        bundle = WeightBundle()
        bundle._device = flat.device
        bundle._precision = config
        bundle._description = weights.description
        bundle._dims = weights.description.stage_dims(config)
        bundle._info = info if info is not None else weights.info
        bundle._flat = flat
        bundle._roles = roles
        bundle._rotary = rotary
        bundle._cell = _cell_parameters(roles.__getitem__)
        bundle._tokens, context = _make_blocks(roles.__getitem__)
        bundle._context = ContextParameters(
            blocks=context,
            final_gain=roles["context/final-norm/gain"],
            label_weight=roles["context/label/weight"],
            label_bias=roles["context/label/bias"],
            head_gain=roles["head/norm/gain"],
            head_hidden_in=roles["head/hidden-in/weight"],
            head_hidden_out=roles["head/hidden-out/weight"],
            head_output_weight=roles["head/output/weight"],
            head_output_bias=roles["head/output/bias"],
            dims=bundle._dims,
            device=flat.device,
        )
        return bundle


_ROLE_ORDER = {role: index for index, role in enumerate(_ROLES)}


@dataclass(frozen=True, kw_only=True)
class RuntimeHandle:
    """Reference a weight bundle on its existing device without copying it."""

    bundle: WeightBundle
    device: torch.device
    precision: PrecisionConfig

    @property
    def dims(self) -> StageDims:
        return self.bundle.dims

    @property
    def cell(self) -> CellParameters:
        return self.bundle.cell

    @property
    def tokens(self) -> TokenParameters:
        return self.bundle.tokens

    @property
    def context(self) -> ContextParameters:
        return self.bundle.context


def _attach_error(message: str) -> ValueError:
    return _fail(ValueError, CheckpointStage.ATTACH, message)


def attach(
    bundle: WeightBundle,
    device: torch.device | str,
    precision: PrecisionConfig | None = None,
) -> RuntimeHandle:
    """Bind a weights bundle after checking its device and precision."""
    with _staged(CheckpointStage.ATTACH):
        if not isinstance(bundle, WeightBundle):
            raise _attach_error(f"expected a WeightBundle, got {type(bundle).__name__}")
        try:
            dev = _parse_device(device)
        except ValueError as error:
            raise _attach_error(str(error)) from error
        own = bundle._device
        if dev.type != own.type or dev.index != own.index or (dev.type != "cpu" and dev.index is None):
            raise _attach_error(f"bundle lives on {own}, requested {dev}")
        try:
            config = _precision_of(precision)
        except ValueError as error:
            raise _attach_error(str(error)) from error
        theirs = bundle._precision
        if (config.column, config.row, config.context) != (theirs.column, theirs.row, theirs.context):
            raise _attach_error(f"bundle was built for {theirs}, requested {config}")
        return RuntimeHandle(bundle=bundle, device=own, precision=theirs)
