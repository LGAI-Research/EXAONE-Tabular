"""Run attention blocks and cache projected context keys and values.

On CUDA, ``Block.auto_tile_limit`` uses the workspace budget to bound tile size.
In mixed-precision mode, ``strict_kernel`` requires flash attention and can
record failures and count successful calls.
"""

from __future__ import annotations

import copy
import enum
import threading
from collections.abc import MutableMapping
from contextlib import AbstractContextManager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final, Literal, NamedTuple, overload

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from exaonetabular._inference.common import PEAK_MODEL_STRICT, Counter, FailureKey, Summary, SummaryKey
from exaonetabular._inference.model import _attention_kernels as _k

__all__ = [
    "AUTO_TILE",
    "Block",
    "BlockConfig",
    "BlockWeights",
    "ColumnLayer",
    "KernelUnavailableError",
    "Scaling",
    "StoredEntry",
    "normalize",
    "strict_kernel",
]

AUTO_TILE: Final = "auto"

_EPS0: Final = 2.0**-23
_EPS1: Final = 1e-6
_ROTARY_BASE: Final = 100000.0
_GATE_HIDDEN: Final = 64
_TILE_CAP: Final = 65535
_FACTOR_HALF: Final = 15
_FACTOR_WIDE: Final = 8


class Scaling(enum.Enum):
    """Query scaling methods supported by an attention block."""

    NONE = "none"
    LOG = "log"
    GATED_LOG = "gated-log"


def _check_int(name: str, value: object, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")


@dataclass(frozen=True, kw_only=True)
class BlockConfig:
    """Block configuration with an equal number of channels per head."""

    width: int
    heads: int
    rotary: bool = False
    scaling: Scaling = Scaling.NONE

    def __post_init__(self) -> None:
        _check_int("width", self.width, 1)
        _check_int("heads", self.heads, 1)
        if type(self.rotary) is not bool:
            raise ValueError(f"rotary must be a bool, got {self.rotary!r}")
        if not isinstance(self.scaling, Scaling):
            raise ValueError(f"scaling must be a Scaling, got {self.scaling!r}")
        if self.width % self.heads:
            raise ValueError("heads must divide width")
        if self.rotary and (self.width // self.heads) % 2:
            raise ValueError("a rotary block needs an even head width")

    @property
    def head_width(self) -> int:
        return self.width // self.heads


class BlockWeights(NamedTuple):
    """Weights for one block, with linear maps stored in output-by-input order."""

    qkv_weight: torch.Tensor
    qkv_bias: torch.Tensor
    output_weight: torch.Tensor
    output_bias: torch.Tensor
    query_gain: torch.Tensor
    context_gain: torch.Tensor
    ff_gain: torch.Tensor
    ff_in_weight: torch.Tensor
    ff_in_bias: torch.Tensor
    ff_out_weight: torch.Tensor
    ff_out_bias: torch.Tensor
    #: per-head coefficient ``(H,)`` for scaling kinds LOG and GATED_LOG
    head_scale: torch.Tensor | None = None
    #: gate layers for GATED_LOG: ``(64, c)``, ``(64,)``, ``(c, 64)``, ``(c,)``
    gate_in_weight: torch.Tensor | None = None
    gate_in_bias: torch.Tensor | None = None
    gate_out_weight: torch.Tensor | None = None
    gate_out_bias: torch.Tensor | None = None


class StoredEntry(NamedTuple):
    """Context keys and values for one block, each of shape ``[..., S, H, c]``."""

    key: torch.Tensor
    value: torch.Tensor


class KernelUnavailableError(RuntimeError):
    """The required attention backend cannot process the supplied inputs."""

    record: dict[str, object]

    def __init__(self, message: str, record: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.record = record if record is not None else {}


class _ScopeState(NamedTuple):
    sink: Summary | None
    counter: Counter | None
    sub_batch: int | None
    high_precision: bool


#: innermost strict scope of the current flow of control (thread / task local)
_SCOPE: ContextVar[_ScopeState | None] = ContextVar("exaonetabular._inference_strict_kernel", default=None)


class _StrictScope(AbstractContextManager[None]):
    __slots__ = ("_state", "_tokens")

    def __init__(self, state: _ScopeState) -> None:
        self._state = state
        self._tokens: list[Any] = []

    def __enter__(self) -> None:
        self._tokens.append(_SCOPE.set(self._state))

    def __exit__(self, *exc: object) -> None:
        _SCOPE.reset(self._tokens.pop())


def strict_kernel(
    *,
    sink: Summary | None = None,
    counter: Counter | None = None,
    sub_batch: int | None = None,
    high_precision: bool = False,
) -> AbstractContextManager[None]:
    """Require flash attention by default and optionally track failures and calls.

    With ``high_precision=True``, PyTorch selects the backend and this scope
    skips failure reporting and call counting.
    """
    if sink is not None and not isinstance(sink, MutableMapping):
        raise ValueError(f"sink must be a mutable mapping or None, got {type(sink).__name__}")
    if counter is not None and not callable(getattr(counter, "increment", None)):
        raise ValueError("counter must provide increment() or be None")
    if sub_batch is not None and type(sub_batch) is not int:
        raise ValueError(f"sub_batch must be an int or None, got {sub_batch!r}")
    if type(high_precision) is not bool:
        raise ValueError(f"high_precision must be a bool, got {high_precision!r}")
    return _StrictScope(_ScopeState(sink, counter, sub_batch, high_precision))


def _tensor_facts(t: torch.Tensor) -> dict[str, object]:
    return {"shape": tuple(t.shape), "dtype": str(t.dtype), "device": str(t.device)}


def _flash_refuses(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Check whether flash attention rejects the inputs after a failed call."""
    try:
        from torch.backends.cuda import SDPAParams, can_use_flash_attention

        try:
            params = SDPAParams(q, k, v, None, 0.0, False, False)
        except TypeError:  # pragma: no cover - older signature
            params = SDPAParams(q, k, v, None, 0.0, False)
        return not can_use_flash_attention(params, False)
    except Exception:  # pragma: no cover - probing unavailable
        return True


def _record_failure(
    state: _ScopeState,
    kind: str,
    err: BaseException,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    amp: str | None,
) -> dict[str, object]:
    record: dict[str, object] = {
        FailureKey.KIND: kind,
        FailureKey.KERNEL: PEAK_MODEL_STRICT,
        FailureKey.QUERY: _tensor_facts(q),
        FailureKey.KEY: _tensor_facts(k),
        FailureKey.VALUE: _tensor_facts(v),
        FailureKey.REASON: f"{type(err).__name__}: {err}".strip() or type(err).__name__,
        FailureKey.SUB_BATCH: state.sub_batch,
    }
    sink = state.sink
    for field, key in (
        (FailureKey.MEMBERS, SummaryKey.MEMBERS),
        (FailureKey.CODE_WORDS, SummaryKey.CODE_WORDS),
        (FailureKey.CHUNK, SummaryKey.CHUNK),
        (FailureKey.STAGE, SummaryKey.STAGE),
    ):
        # Copy the identifiers before the caller updates them in place.
        record[field] = copy.deepcopy(sink.get(key)) if sink is not None else None
    if amp is not None:
        record[FailureKey.AMP_DTYPE] = amp
    if sink is not None:
        sink[SummaryKey.KERNEL_FAILURE] = record
    return record


#: Serialize attention calls because strict mode temporarily changes the
#: process-wide backend selection to allow only flash attention.
_SDPA_LOCK = threading.Lock()


def _amp_text(t: torch.Tensor) -> str | None:
    """Return the CUDA autocast dtype as text, or ``None`` if autocast is inactive."""
    if t.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
        return str(torch.get_autocast_dtype("cuda"))
    return None


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, amp: str | None) -> torch.Tensor:
    state = _SCOPE.get()
    if state is None or state.high_precision:
        with _SDPA_LOCK:
            return F.scaled_dot_product_attention(q, k, v)
    with _SDPA_LOCK, sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        try:
            out = F.scaled_dot_product_attention(q, k, v)
        except torch.OutOfMemoryError as err:
            _record_failure(state, FailureKey.KIND_OUT_OF_MEMORY, err, q, k, v, amp)
            raise
        except RuntimeError as err:
            # Distinguish unsupported inputs from kernel execution failures.
            if _flash_refuses(q, k, v):
                record = _record_failure(state, FailureKey.KIND_UNSUPPORTED, err, q, k, v, amp)
                raise KernelUnavailableError(
                    f"strict attention kernel unavailable: {err}", record
                ) from err
            _record_failure(state, FailureKey.KIND_EXECUTION, err, q, k, v, amp)
            raise
    if state.counter is not None:
        state.counter.increment()
    return out


# helpers


def _prod(shape: tuple[int, ...] | torch.Size) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def _compute_dtype(t: torch.Tensor) -> torch.dtype:
    """Resolve the computation dtype from the active CUDA autocast settings."""
    if t.device.type == "cuda" and torch.is_autocast_enabled("cuda") and \
            torch.get_autocast_dtype("cuda") == torch.float16:
        return torch.float16
    return t.dtype


def _flat_run(t: torch.Tensor, nbatch: int, start: int, n: int) -> torch.Tensor:
    """Batch elements ``[start, start + n)`` of ``t`` (``batch + rest``) as ``[n, *rest]``.

    A view when the batch axes merge, otherwise a copy of exactly those elements.
    """
    bshape = tuple(t.shape[:nbatch])
    rest = tuple(t.shape[nbatch:])
    total = _prod(bshape)
    try:
        flat = t.view((total, *rest))
    except RuntimeError:
        if start == 0 and n == total:
            return t.reshape((total, *rest))
        idx = torch.arange(start, start + n, device=t.device)
        return t[torch.unravel_index(idx, bshape)]
    return flat if (start == 0 and n == total) else flat[start:start + n]


def _write_run(t: torch.Tensor, nbatch: int, start: int, n: int, values: torch.Tensor) -> None:
    """Write ``values`` (``[n, *rest]``) into batch elements ``[start, start + n)`` of ``t``."""
    bshape = tuple(t.shape[:nbatch])
    rest = tuple(t.shape[nbatch:])
    try:
        flat = t.view((_prod(bshape), *rest))
    except RuntimeError:
        idx = torch.arange(start, start + n, device=t.device)
        t[torch.unravel_index(idx, bshape)] = values.to(t.dtype)
        return
    flat[start:start + n].copy_(values)


def _norm_torch(
    x: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    gain: torch.Tensor | None = None,
) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    if gain is not None:
        y = y * gain.float()
    return y.to(out_dtype)


class _Rows:
    """Rows of a strided or broadcast tensor with shape ``batch + [T, K]``."""

    __slots__ = ("t", "nbatch", "tokens", "_desc", "_done")

    def __init__(self, t: torch.Tensor, nbatch: int) -> None:
        self.t = t
        self.nbatch = nbatch
        self.tokens = t.shape[-2]
        self._desc: _k.RowDesc | None = None
        self._done = False

    def desc(self) -> _k.RowDesc | None:
        if not self._done:
            self._desc = _k.row_desc(self.t, self.nbatch) if self.t.shape[-1] <= _k.MAX_ROW else None
            self._done = True
        return self._desc

    def gather(self, start: int, n: int) -> torch.Tensor:
        """Rows of batch elements ``[start, start + n)`` as ``[n * T, K]``."""
        return _flat_run(self.t, self.nbatch, start, n).reshape(-1, self.t.shape[-1])


def _gelu_(t: torch.Tensor) -> torch.Tensor:
    return torch.ops.aten.gelu_(t)


# the block


class _Piece(NamedTuple):
    """Inputs and settings shared by all tiles in one evaluation."""

    cd: torch.dtype
    batch: tuple[int, ...]
    n_total: int
    q_len: int
    s_len: int
    self_mode: bool
    x_rows: _Rows            # query expanded to the call batch
    x_own: _Rows             # query on its own batch
    z_rows: _Rows | None     # context tensor expanded to the call batch
    z_own: _Rows | None      # context tensor on its own batch
    entry_in: StoredEntry | None
    entry_out: StoredEntry | None
    out_rows: _Rows
    bq: tuple[int, ...]
    bz: tuple[int, ...]
    hw: _HalfWeights | None
    amp: str | None


class _HalfWeights(NamedTuple):
    """Half-precision weights used by the fused kernels for one call."""

    #: ``[3C, C]`` query-key-value matrix (gains folded)
    qkv: torch.Tensor
    #: (Wo^T, bo, Wu^T, bu, Wd^T, bd), matrices half and transposed, biases single
    post: tuple[torch.Tensor, ...] | None


class Block:
    """An immutable block that applies attention followed by a feed-forward layer."""

    __slots__ = (
        "_config", "_device", "_flat", "_w_qkv", "_b_qkv", "_w_o", "_b_o", "_w_up", "_b_up",
        "_w_dn", "_b_dn", "_coef", "_gate", "_theta", "_kernels", "_fused",
    )

    def __init__(self, config: BlockConfig, weights: BlockWeights) -> None:
        """Build the block from weights that reside on its device."""
        if not isinstance(config, BlockConfig):
            raise ValueError("config must be a BlockConfig")
        if not isinstance(weights, BlockWeights):
            raise ValueError("weights must be a BlockWeights")
        c_w, h_n, c_h = config.width, config.heads, config.head_width
        needed: dict[str, tuple[int, ...]] = {
            "qkv_weight": (3 * c_w, c_w), "qkv_bias": (3 * c_w,),
            "output_weight": (c_w, c_w), "output_bias": (c_w,),
            "query_gain": (c_w,), "context_gain": (c_w,), "ff_gain": (c_w,),
            "ff_in_weight": (2 * c_w, c_w), "ff_in_bias": (2 * c_w,),
            "ff_out_weight": (c_w, 2 * c_w), "ff_out_bias": (c_w,),
        }
        optional: dict[str, tuple[int, ...]] = {
            "head_scale": (h_n,),
            "gate_in_weight": (_GATE_HIDDEN, c_h), "gate_in_bias": (_GATE_HIDDEN,),
            "gate_out_weight": (c_h, _GATE_HIDDEN), "gate_out_bias": (c_h,),
        }
        if config.scaling is not Scaling.NONE and weights.head_scale is None:
            raise ValueError("scaling kinds log and gated log need head_scale")
        if config.scaling is Scaling.GATED_LOG and any(
            getattr(weights, n) is None for n in ("gate_in_weight", "gate_in_bias",
                                                    "gate_out_weight", "gate_out_bias")
        ):
            raise ValueError("gated log scaling needs the four gate tensors")
        device = weights.qkv_weight.device if isinstance(weights.qkv_weight, torch.Tensor) else None
        present: list[tuple[str, torch.Tensor]] = []
        for name, shape in (*needed.items(), *optional.items()):
            t = getattr(weights, name)
            if t is None:
                continue
            if not isinstance(t, torch.Tensor):
                raise ValueError(f"weight {name} must be a tensor")
            if t.dtype != torch.float32:
                raise ValueError(f"weight {name} must be float32, got {t.dtype}")
            if t.device != device:
                raise ValueError(f"weight {name} is on {t.device}, expected {device}")
            if tuple(t.shape) != shape:
                raise ValueError(f"weight {name} must have shape {shape}, got {tuple(t.shape)}")
            present.append((name, t))
        assert device is not None
        half = c_h // 2 if config.rotary else 0
        total = sum(t.numel() for _, t in present) + half
        flat = torch.empty(total, dtype=torch.float32, device=device)
        views: dict[str, torch.Tensor] = {}
        pos = 0
        with torch.no_grad():
            for name, t in present:
                v = flat[pos:pos + t.numel()].view(t.shape)
                v.copy_(t)
                views[name] = v
                pos += t.numel()
            # fold the gains into the matrices that read the normalised vectors
            w_qkv = views["qkv_weight"]
            w_qkv[:c_w].mul_(views["query_gain"])
            w_qkv[c_w:].mul_(views["context_gain"])
            views["ff_in_weight"].mul_(views["ff_gain"])
            theta = None
            if config.rotary:
                theta = flat[pos:pos + half]
                host = torch.tensor(
                    [_ROTARY_BASE ** (-2.0 * j / c_h) for j in range(half)], dtype=torch.float64
                ).to(torch.float32)
                theta.copy_(host)
        set_ = object.__setattr__
        set_(self, "_config", config)
        set_(self, "_device", device)
        set_(self, "_flat", flat)
        set_(self, "_w_qkv", w_qkv)
        set_(self, "_b_qkv", views["qkv_bias"])
        set_(self, "_w_o", views["output_weight"])
        set_(self, "_b_o", views["output_bias"])
        set_(self, "_w_up", views["ff_in_weight"])
        set_(self, "_b_up", views["ff_in_bias"])
        set_(self, "_w_dn", views["ff_out_weight"])
        set_(self, "_b_dn", views["ff_out_bias"])
        set_(self, "_coef", views.get("head_scale") if config.scaling is not Scaling.NONE else None)
        gate = None
        if config.scaling is Scaling.GATED_LOG:
            gate = (views["gate_in_weight"], views["gate_in_bias"],
                    views["gate_out_weight"], views["gate_out_bias"])
        set_(self, "_gate", gate)
        set_(self, "_theta", theta)
        set_(self, "_kernels", bool(
            _k.HAVE_TRITON and device.type == "cuda" and c_h % 2 == 0 and c_w <= _k.MAX_ROW
        ))
        set_(self, "_fused", bool(self._kernels and _k.fused_ok(c_w, h_n)))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Block is immutable")

    def __repr__(self) -> str:
        cfg = self._config
        return (f"Block(width={cfg.width}, heads={cfg.heads}, rotary={cfg.rotary}, "
                f"scaling={cfg.scaling.value}, device={self._device})")

    @property
    def config(self) -> BlockConfig:
        return self._config

    @property
    def width(self) -> int:
        """Number of channels in the block."""
        return self._config.width

    @property
    def heads(self) -> int:
        """Number of attention heads."""
        return self._config.heads

    @property
    def scaling(self) -> Scaling:
        return self._config.scaling

    @property
    def device(self) -> torch.device:
        return self._device

    def auto_tile_limit(
        self,
        *,
        accelerator: bool,
        element_size: int,
        query_len: int,
        context_len: int | None,
        work_tile_bytes: int | None = None,
    ) -> int:
        """Calculate the tile limit from the available workspace."""
        if type(accelerator) is not bool:
            raise ValueError(f"accelerator must be a bool, got {accelerator!r}")
        _check_int("element_size", element_size, 1)
        _check_int("query_len", query_len, 0)
        if context_len is not None:
            _check_int("context_len", context_len, 0)
        if work_tile_bytes is not None:
            _check_int("work_tile_bytes", work_tile_bytes, 0)
        if not accelerator:
            return _TILE_CAP
        if work_tile_bytes is None:
            from exaonetabular._inference.planning import budget

            work_tile_bytes = int(budget.work_tile_limit(self._device))
        factor = _FACTOR_HALF if element_size <= 2 else _FACTOR_WIDE
        need = factor * max(query_len, context_len or 0) * element_size * self._config.width
        return min(max(work_tile_bytes // max(need, 1), 1), _TILE_CAP)

    @overload
    def evaluate(
        self,
        query: torch.Tensor,
        context: torch.Tensor | StoredEntry | None = None,
        *,
        tile_limit: int | Literal["auto"] | None = None,
        out: torch.Tensor | None = None,
        want_entry: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def evaluate(
        self,
        query: torch.Tensor,
        context: torch.Tensor | None = None,
        *,
        tile_limit: int | Literal["auto"] | None = None,
        out: torch.Tensor | None = None,
        want_entry: Literal[True],
    ) -> tuple[torch.Tensor, StoredEntry]: ...

    def evaluate(
        self,
        query: torch.Tensor,
        context: torch.Tensor | StoredEntry | None = None,
        *,
        tile_limit: int | Literal["auto"] | None = None,
        out: torch.Tensor | None = None,
        want_entry: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, StoredEntry]:
        """Run a transformer block and optionally return its context keys and values."""
        grad = torch.is_grad_enabled()
        if out is not None and grad:
            raise RuntimeError("evaluate with a destination requires gradient recording to be disabled")
        if type(want_entry) is not bool:
            raise ValueError(f"want_entry must be a bool, got {want_entry!r}")
        is_entry = isinstance(context, StoredEntry)
        if want_entry and is_entry:
            raise ValueError("want_entry cannot be combined with a stored-entry context")
        cfg = self._config
        c_w = cfg.width
        if not isinstance(query, torch.Tensor) or query.dim() < 2 or query.shape[-1] != c_w:
            raise ValueError(f"query must be a tensor [..., Q, {c_w}]")
        if not query.is_floating_point():
            raise ValueError("query must be a floating tensor")
        cd = _compute_dtype(query)
        if is_entry:
            key, value = context.key, context.value  # type: ignore[union-attr]
            shape_tail = (cfg.heads, cfg.head_width)
            for t in (key, value):
                if not isinstance(t, torch.Tensor) or t.dim() < 3 or tuple(t.shape[-2:]) != shape_tail:
                    raise ValueError(f"stored entry tensors must be [..., S, {cfg.heads}, {cfg.head_width}]")
            if key.shape[-3] != value.shape[-3] or key.shape[-3] < 1:
                raise ValueError("stored entry key and value need the same S >= 1")
            if key.dtype != cd or value.dtype != cd:
                raise ValueError(
                    f"stored entry dtype {key.dtype}/{value.dtype} differs from the compute precision {cd}"
                )
        elif context is not None:
            if not isinstance(context, torch.Tensor) or context.dim() < 2 or context.shape[-1] != c_w:
                raise ValueError(f"context must be a tensor [..., S, {c_w}], a StoredEntry or None")
            if context.dtype != query.dtype or context.device != query.device:
                raise ValueError("context must have the dtype and device of the query")
        if out is not None and (not isinstance(out, torch.Tensor) or out.device != query.device):
            raise ValueError("out must be a tensor on the query's device")
        limit = self._effective_limit(tile_limit, query, context)
        amp = _amp_text(query)
        guard_grad = torch.no_grad() if grad else None
        amp_off = (torch.autocast(query.device.type, enabled=False)
                   if torch.is_autocast_enabled(query.device.type) else None)
        if guard_grad is None and amp_off is None:
            return self._evaluate(query, context, limit, out, want_entry, cd, amp)
        try:
            if guard_grad is not None:
                guard_grad.__enter__()
            if amp_off is not None:
                amp_off.__enter__()
            return self._evaluate(query, context, limit, out, want_entry, cd, amp)
        finally:
            if amp_off is not None:
                amp_off.__exit__(None, None, None)
            if guard_grad is not None:
                guard_grad.__exit__(None, None, None)

    def _effective_limit(
        self,
        tile_limit: object,
        query: torch.Tensor,
        context: torch.Tensor | StoredEntry | None,
    ) -> int:
        """Resolve an explicit or automatically computed tile limit."""
        if tile_limit is None:
            return _TILE_CAP
        if tile_limit == AUTO_TILE and isinstance(tile_limit, str):
            accel = query.device.type == "cuda"
            if accel and torch.is_autocast_enabled("cuda") and \
                    torch.get_autocast_dtype("cuda") == torch.float16:
                esize = 2
            else:
                esize = query.element_size()
            if context is None:
                s_len = None
            elif isinstance(context, StoredEntry):
                s_len = context.key.shape[-3]
            else:
                s_len = context.shape[-2]
            return self.auto_tile_limit(accelerator=accel, element_size=esize,
                                        query_len=query.shape[-2], context_len=s_len)
        if type(tile_limit) is not int or tile_limit < 0:
            raise ValueError(f"tile_limit must be None, an int >= 0 or {AUTO_TILE!r}, got {tile_limit!r}")
        return _TILE_CAP if tile_limit == 0 else min(tile_limit, _TILE_CAP)

    def _evaluate(
        self,
        query: torch.Tensor,
        context: torch.Tensor | StoredEntry | None,
        limit: int,
        out: torch.Tensor | None,
        want_entry: bool,
        cd: torch.dtype,
        amp: str | None,
    ) -> torch.Tensor | tuple[torch.Tensor, StoredEntry]:
        cfg = self._config
        c_w, h_n, c_h = cfg.width, cfg.heads, cfg.head_width
        q_len = query.shape[-2]
        bq = tuple(query.shape[:-2])
        entry_in: StoredEntry | None = None
        ctx: torch.Tensor | None = None
        if context is None:
            self_mode = True
        elif isinstance(context, StoredEntry):
            self_mode = False
            entry_in = context
        else:
            self_mode = context is query or (
                context.data_ptr() == query.data_ptr() and context.shape == query.shape
                and context.stride() == query.stride()
            )
            ctx = None if self_mode else context
        if self_mode:
            bz, s_len = bq, q_len
        elif entry_in is not None:
            bz = tuple(torch.broadcast_shapes(entry_in.key.shape[:-3], entry_in.value.shape[:-3]))
            s_len = entry_in.key.shape[-3]
        else:
            assert ctx is not None
            bz, s_len = tuple(ctx.shape[:-2]), ctx.shape[-2]
        batch = tuple(torch.broadcast_shapes(bq, bz))
        n_total = _prod(batch)
        res_dtype = out.dtype if out is not None else torch.promote_types(query.dtype, cd)
        if out is not None and query.numel() > 0 and n_total > 0 and \
                tuple(out.shape) != (*batch, q_len, c_w):
            raise ValueError(f"out must have shape {(*batch, q_len, c_w)}, got {tuple(out.shape)}")

        entry_out: StoredEntry | None = None
        if want_entry:
            eshape = (*bz, s_len, h_n, c_h)
            entry_out = StoredEntry(
                torch.empty(eshape, dtype=cd, device=query.device),
                torch.empty(eshape, dtype=cd, device=query.device),
            )

        if query.numel() == 0 or n_total == 0:
            if entry_out is not None:
                src = query if self_mode else ctx
                assert src is not None
                self._project_into(_Rows(src, len(bz)), 0, _prod(bz), entry_out, 0, cd,
                                   self._half_weights(cd, post=False))
            if out is not None:
                result = out
            elif query.numel() == 0:
                result = torch.empty(query.shape, dtype=res_dtype, device=query.device)
            else:
                result = torch.empty((*batch, q_len, c_w), dtype=res_dtype, device=query.device)
            return (result, entry_out) if want_entry else result

        result = out if out is not None else torch.empty(
            (*batch, q_len, c_w), dtype=res_dtype, device=query.device)
        nb = len(batch)
        x_rows = _Rows(query.expand(*batch, q_len, c_w), nb)
        x_own = _Rows(query, len(bq))
        z_rows = z_own = None
        if ctx is not None:
            z_rows = _Rows(ctx.expand(*batch, s_len, c_w), nb)
            z_own = _Rows(ctx, len(bz))
        piece = _Piece(cd, batch, n_total, q_len, s_len, self_mode, x_rows, x_own, z_rows, z_own,
                       entry_in, entry_out, _Rows(result, nb), bq, bz,
                       self._half_weights(cd, post=c_w in _k.FUSED_WIDTHS), amp)

        untiled = n_total <= limit or (want_entry and bz != batch)
        if untiled:
            self._run(piece, 0, n_total, True)
        else:
            for start in range(0, n_total, limit):
                self._run(piece, start, min(limit, n_total - start), False)
        return (result, entry_out) if entry_out is not None else result

    def _norm(self, rows: _Rows, start: int, n: int, cd: torch.dtype) -> torch.Tensor:
        """Return the selected rows after RMS normalization in dtype ``cd``."""
        count = n * rows.tokens
        k = rows.t.shape[-1]
        if self._kernels:
            desc = rows.desc()
            if desc is not None:
                dst = torch.empty((count, k), dtype=cd, device=self._device)
                if count:
                    _k.row_norm(desc, start, count, dst, None, _EPS0)
                return dst
        return _norm_torch(rows.gather(start, n), _EPS0, cd)

    def _heads(
        self,
        src: torch.Tensor,
        ld_in: int,
        col_in: int,
        dst: torch.Tensor,
        ld_out: int,
        col_out: int,
        n_rows: int,
        n_tok: int,
        s_len: int,
        query_side: bool,
    ) -> None:
        cfg = self._config
        h_n, c_h = cfg.heads, cfg.head_width
        scale = 0
        if query_side and cfg.scaling is not Scaling.NONE:
            scale = 2 if cfg.scaling is Scaling.GATED_LOG else 1
        log_s = _k.log_tokens(s_len)
        if n_rows == 0:
            return
        if self._kernels:
            _k.heads(src, ld_in, col_in, dst, ld_out, col_out, n_rows, n_tok, h_n, c_h,
                     rotary=cfg.rotary, scale=scale, coef=self._coef, log_s=log_s,
                     theta=self._theta, gate=self._gate if scale == 2 else None, eps=_EPS1)
            return
        view_in = src.as_strided((n_rows, h_n, c_h), (ld_in, c_h, 1), src.storage_offset() + col_in)
        u = view_in.float()
        if cfg.rotary:
            half = c_h // 2
            assert self._theta is not None
            pos = (torch.arange(n_rows, device=src.device) % n_tok).float()
            ang = pos[:, None] * self._theta[None, :]
            cs, sn = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
            u1, u2 = u[..., :half], u[..., half:]
            u = torch.cat((u1 * cs - u2 * sn, u2 * cs + u1 * sn), dim=-1)
        u = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + _EPS1)
        if scale:
            assert self._coef is not None
            factor = (self._coef.float() * log_s)[:, None]
            if scale == 2:
                assert self._gate is not None
                w1, b1, w2, b2 = self._gate
                g = F.linear(F.gelu(F.linear(u, w1, b1)), w2, b2)
                u = u * factor * (1.0 + torch.tanh(g))
            else:
                u = u * factor
        view_out = dst.as_strided((n_rows, h_n, c_h), (ld_out, c_h, 1), dst.storage_offset() + col_out)
        view_out.copy_(u)

    def _linear(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
        cd: torch.dtype,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if cd != torch.float32:
            w = w.to(cd)
            b = b.to(cd)
        if out is None:
            return F.linear(x, w, b)
        return torch.addmm(b, x, w.t(), out=out)

    def _half_weights(self, cd: torch.dtype, post: bool) -> _HalfWeights | None:
        """Return half-precision weights when the fused kernels apply."""
        if not self._fused or cd != torch.float16:
            return None
        qkv = self._w_qkv.to(torch.float16)
        if not post:
            return _HalfWeights(qkv, None)

        def t16(w: torch.Tensor) -> torch.Tensor:
            return torch.empty((w.shape[1], w.shape[0]), dtype=torch.float16,
                               device=w.device).copy_(w.t())

        return _HalfWeights(qkv, (t16(self._w_o), self._b_o, t16(self._w_up), self._b_up,
                                  t16(self._w_dn), self._b_dn))

    def _proj(
        self,
        src: _Rows,
        start: int,
        n: int,
        segs: list[tuple[int, torch.Tensor, int, int]],
        s_len: int,
        cd: torch.dtype,
        hw: _HalfWeights | None,
    ) -> None:
        """Normalize and project the rows, then prepare the attention heads."""
        count = n * src.tokens
        if count == 0:
            return
        cfg = self._config
        c_w = cfg.width
        if hw is not None and (_k.PROJ_ROTARY or not cfg.rotary):
            desc = src.desc()
            if desc is not None:
                sel: list[tuple[Any, ...] | None] = [None, None, None]
                for part, buf, ld, col in segs:
                    lo = part * c_w
                    sel[part] = (hw.qkv[lo:lo + c_w], self._b_qkv[lo:lo + c_w], buf, ld, col)
                scale = 0 if cfg.scaling is Scaling.NONE else (
                    2 if cfg.scaling is Scaling.GATED_LOG else 1)
                _k.project(desc, start, count, sel[0], sel[1], sel[2], cfg.heads,
                           rotary=cfg.rotary, scale=scale, coef=self._coef,
                           log_s=_k.log_tokens(s_len), theta=self._theta,
                           gate=self._gate if scale == 2 else None, eps0=_EPS0, eps1=_EPS1)
                return
        u = self._norm(src, start, n, cd)
        first, last = segs[0][0], segs[-1][0]
        buf0, ld0 = segs[0][1], segs[0][2]
        if len(segs) > 1 and all(b is buf0 for _, b, _, _ in segs) and ld0 == len(segs) * c_w:
            lo, hi = first * c_w, (last + 1) * c_w
            self._linear(u, self._w_qkv[lo:hi], self._b_qkv[lo:hi], cd, out=buf0)
        else:
            for part, buf, _, _ in segs:
                lo = part * c_w
                self._linear(u, self._w_qkv[lo:lo + c_w], self._b_qkv[lo:lo + c_w], cd, out=buf)
        del u
        for part, buf, ld, col in segs:
            if part < 2:
                self._heads(buf, ld, col, buf, ld, col, count, src.tokens, s_len, part == 0)

    def _project_into(
        self,
        rows: _Rows,
        start: int,
        n: int,
        entry: StoredEntry,
        e_start: int,
        cd: torch.dtype,
        hw: _HalfWeights | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project keys and values into the dense tensors of ``entry``.

        Read ``n`` batch elements starting at ``start`` and write the projections
        starting at ``e_start``. Return views of the updated keys and values.
        """
        c_w = self._config.width
        s_len = rows.tokens
        count = n * s_len
        r0 = e_start * s_len
        k2 = entry.key.view(-1, c_w)[r0:r0 + count]
        v2 = entry.value.view(-1, c_w)[r0:r0 + count]
        self._proj(rows, start, n, [(1, k2, c_w, 0), (2, v2, c_w, 0)], s_len, cd, hw)
        return k2, v2

    @staticmethod
    def _sdpa_view(
        buf: torch.Tensor,
        ld: int,
        col: int,
        n_own: int,
        tokens: int,
        h_n: int,
        c_h: int,
        own_batch: tuple[int, ...] | None,
        batch: tuple[int, ...],
    ) -> torch.Tensor:
        """``[n, T, H, c]`` view of head rows; expanded to the call batch for own-batch rows."""
        v = buf.as_strided((n_own, tokens, h_n, c_h), (tokens * ld, ld, c_h, 1),
                           buf.storage_offset() + col)
        if own_batch is None:
            return v
        v = v.view(*own_batch, tokens, h_n, c_h).expand(*batch, tokens, h_n, c_h)
        return _flat_run(v, len(batch), 0, _prod(batch))

    def _run(self, p: _Piece, start: int, n: int, untiled: bool) -> None:
        cfg = self._config
        c_w, h_n, c_h = cfg.width, cfg.heads, cfg.head_width
        cd, hw, dev = p.cd, p.hw, self._device
        q_len, s_len = p.q_len, p.s_len
        nb = len(p.batch)

        # ---- query side (and, when self-attending, the context side) ----
        if untiled:
            q_src, q_start, q_n = p.x_own, 0, _prod(p.bq)
            q_expand = p.bq if q_n != p.n_total else None
        else:
            q_src, q_start, q_n = p.x_rows, start, n
            q_expand = None
        q_rows = q_n * q_len
        if p.self_mode:
            if p.entry_out is not None:
                qb = torch.empty((q_rows, c_w), dtype=cd, device=dev)
                r0 = (0 if untiled else start) * s_len
                kb = p.entry_out.key.view(-1, c_w)[r0:r0 + q_rows]
                vb = p.entry_out.value.view(-1, c_w)[r0:r0 + q_rows]
                self._proj(q_src, q_start, q_n, [(0, qb, c_w, 0), (1, kb, c_w, 0), (2, vb, c_w, 0)],
                           s_len, cd, hw)
                bufs = ((qb, c_w, 0), (kb, c_w, 0), (vb, c_w, 0))
            else:
                ld = 3 * c_w
                qkv = torch.empty((q_rows, ld), dtype=cd, device=dev)
                self._proj(q_src, q_start, q_n, [(0, qkv, ld, 0), (1, qkv, ld, c_w), (2, qkv, ld, 2 * c_w)],
                           s_len, cd, hw)
                bufs = ((qkv, ld, 0), (qkv, ld, c_w), (qkv, ld, 2 * c_w))
            q4, k4, v4 = (self._sdpa_view(b, ld_, col, q_n, q_len, h_n, c_h, q_expand, p.batch)
                          for b, ld_, col in bufs)
            del bufs
        else:
            qb = torch.empty((q_rows, c_w), dtype=cd, device=dev)
            self._proj(q_src, q_start, q_n, [(0, qb, c_w, 0)], s_len, cd, hw)
            q4 = self._sdpa_view(qb, c_w, 0, q_n, q_len, h_n, c_h, q_expand, p.batch)
            del qb
            # ---- context side ----
            if p.entry_in is not None:
                ek = p.entry_in.key.expand(*p.batch, s_len, h_n, c_h)
                ev = p.entry_in.value.expand(*p.batch, s_len, h_n, c_h)
                k4 = _flat_run(ek, nb, start, n)
                v4 = _flat_run(ev, nb, start, n)
            else:
                if untiled:
                    assert p.z_own is not None
                    z_src, z_start, z_n = p.z_own, 0, _prod(p.bz)
                    z_expand = p.bz if z_n != p.n_total else None
                else:
                    assert p.z_rows is not None
                    z_src, z_start, z_n = p.z_rows, start, n
                    z_expand = None
                if p.entry_out is not None:
                    kb, vb = self._project_into(z_src, z_start, z_n, p.entry_out, z_start, cd, hw)
                    k4 = self._sdpa_view(kb, c_w, 0, z_n, s_len, h_n, c_h, z_expand, p.batch)
                    v4 = self._sdpa_view(vb, c_w, 0, z_n, s_len, h_n, c_h, z_expand, p.batch)
                else:
                    ld = 2 * c_w
                    kv = torch.empty((z_n * s_len, ld), dtype=cd, device=dev)
                    self._proj(z_src, z_start, z_n, [(1, kv, ld, 0), (2, kv, ld, c_w)], s_len, cd, hw)
                    k4 = self._sdpa_view(kv, ld, 0, z_n, s_len, h_n, c_h, z_expand, p.batch)
                    v4 = self._sdpa_view(kv, ld, c_w, z_n, s_len, h_n, c_h, z_expand, p.batch)
                    del kv

        o = _attend(q4.transpose(1, 2), k4.transpose(1, 2), v4.transpose(1, 2), p.amp)
        del q4, k4, v4
        rows = n * q_len
        o2 = o.transpose(1, 2).reshape(rows, c_w)
        del o
        out_rows = p.out_rows
        if hw is not None and hw.post is not None:
            xd, od = p.x_rows.desc(), out_rows.desc()
            if xd is not None and od is not None:
                _k.post(xd, start, o2, hw.post, od, rows, _EPS0)
                return
        a = self._linear(o2, self._w_o, self._b_o, cd)
        del o2
        hn = self._residual(p.x_rows, out_rows, start, n, a, cd)
        del a
        up = self._linear(hn, self._w_up, self._b_up, cd)
        del hn
        _gelu_(up)
        # Keep the down projection separate from the residual update to avoid
        # the extra workspace that an in-place addmm can allocate.
        down = self._linear(up, self._w_dn, self._b_dn, cd)
        del up
        self._add(out_rows, start, n, down)

    def _residual(
        self,
        x_rows: _Rows,
        out_rows: _Rows,
        start: int,
        n: int,
        a: torch.Tensor,
        cd: torch.dtype,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Write the sum with optional bias and return the normalized sum before bias."""
        rows = n * x_rows.tokens
        if self._kernels:
            xd, od = x_rows.desc(), out_rows.desc()
            if xd is not None and od is not None:
                hn = torch.empty_like(a)
                _k.residual_norm(xd, start, a, od, start, rows, hn, _EPS0, bias)
                return hn
        nb = x_rows.nbatch
        h = x_rows.gather(start, n).float() + a.float()
        hb = h if bias is None else h + bias.float()
        _write_run(out_rows.t, nb, start, n, hb.view(n, x_rows.tokens, -1).to(out_rows.t.dtype))
        del hb
        return _norm_torch(h, _EPS0, cd)

    def _add(self, out_rows: _Rows, start: int, n: int, d: torch.Tensor) -> None:
        rows = n * out_rows.tokens
        if self._kernels:
            od = out_rows.desc()
            if od is not None:
                _k.residual_add(od, start, d, rows)
                return
        nb = out_rows.nbatch
        y = out_rows.gather(start, n).float() + d.float()
        _write_run(out_rows.t, nb, start, n, y.view(n, out_rows.tokens, -1).to(out_rows.t.dtype))

    def project_context(
        self,
        context: torch.Tensor,
        *,
        key_out: torch.Tensor | None = None,
        value_out: torch.Tensor | None = None,
    ) -> StoredEntry:
        """Project context keys and values, using supplied destinations when available."""
        cfg = self._config
        c_w = cfg.width
        if not isinstance(context, torch.Tensor) or context.dim() < 2 or context.shape[-1] != c_w:
            raise ValueError(f"context must be a tensor [..., S, {c_w}]")
        if (key_out is None) != (value_out is None):
            raise ValueError("key_out and value_out are given together or not at all")
        cd = _compute_dtype(context)
        bz = tuple(context.shape[:-2])
        s_len = context.shape[-2]
        eshape = (*bz, s_len, cfg.heads, cfg.head_width)
        if key_out is not None and value_out is not None:
            for t in (key_out, value_out):
                if not isinstance(t, torch.Tensor) or tuple(t.shape) != eshape or t.dtype != cd \
                        or t.device != context.device:
                    raise ValueError(f"entry destinations must be {cd} tensors of shape {eshape}")
        grad = torch.is_grad_enabled()
        amp = torch.is_autocast_enabled(context.device.type)
        with torch.no_grad() if grad else _null(), \
                torch.autocast(context.device.type, enabled=False) if amp else _null():
            dense = key_out is None or (key_out.is_contiguous() and value_out is not None
                                        and value_out.is_contiguous())
            if dense and key_out is not None and value_out is not None:
                entry = StoredEntry(key_out, value_out)
            else:
                entry = StoredEntry(torch.empty(eshape, dtype=cd, device=context.device),
                                    torch.empty(eshape, dtype=cd, device=context.device))
            self._project_into(_Rows(context, len(bz)), 0, _prod(bz), entry, 0, cd,
                               self._half_weights(cd, post=False))
            if key_out is not None and value_out is not None and not dense:
                key_out.copy_(entry.key)
                value_out.copy_(entry.value)
                entry = StoredEntry(key_out, value_out)
        return entry


class _null(AbstractContextManager[None]):
    def __exit__(self, *exc: object) -> None:
        return None


class ColumnLayer(NamedTuple):
    """Gather and spread blocks and learned summary vectors for one column layer."""

    #: first step: summary vectors attend to the context rows (LOG scaling)
    gather: Block
    #: second step: all rows attend to the updated summary vectors (no scaling)
    spread: Block
    #: learned summary vectors ``[m, C]``, single precision
    summary_vectors: torch.Tensor


def normalize(input: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """Apply RMS normalization along the last axis."""
    if not isinstance(input, torch.Tensor) or not input.is_floating_point() or input.dim() < 1:
        raise ValueError("input must be a floating tensor [..., K]")
    k = input.shape[-1]
    if not isinstance(gain, torch.Tensor) or not gain.is_floating_point() or tuple(gain.shape) != (k,):
        raise ValueError(f"gain must be a floating vector of length {k}")
    out = torch.empty(input.shape, dtype=input.dtype, device=input.device)
    if input.numel() == 0:
        return out
    if _k.HAVE_TRITON and input.device.type == "cuda" and gain.device == input.device \
            and k <= _k.MAX_ROW:
        src = input if input.dim() >= 2 else input.view(1, k)
        desc = _k.row_desc(src, src.dim() - 2)
        if desc is None:
            src = src.contiguous()
            desc = _k.row_desc(src, src.dim() - 2)
        if desc is not None:
            rows = input.numel() // k
            _k.row_norm(desc, 0, rows, out.view(rows, k), gain, _EPS0)
            return out
    with torch.no_grad():
        out.copy_(_norm_torch(input, _EPS0, input.dtype, gain.to(input.device)))
    return out
