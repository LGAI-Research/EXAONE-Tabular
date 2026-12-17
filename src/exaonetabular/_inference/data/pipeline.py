"""Fit shared column transforms and prepare each ensemble member's view.

The pipeline fits numerical transforms on the shared context pool. Member
views select and reorder columns, apply sign flips, and cast the result
to the model input dtype. Column-major float64 buffers keep per-column
reductions and rank searches contiguous. A shared lookup table encodes
categorical columns.
"""

from __future__ import annotations

import enum
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import torch

from exaonetabular._inference.data import _pipeline_ops as _ops
from exaonetabular._inference.data.table import EncodedLabels, EncodedTable

__all__ = [
    "COLUMN_CAP",
    "IDENTITY",
    "POWER",
    "ROBUST",
    "RANK",
    "ColumnOrigin",
    "ColumnRole",
    "MemberView",
    "PreparedPool",
    "PreprocessingPipeline",
    "prepare_pool",
    "validate_gather_index",
]

COLUMN_CAP: int = 500

# Transform IDs are part of each serialized member view.
IDENTITY = 0
POWER = 1
ROBUST = 2
RANK = 3
_OPTIONS = RANK + 1

_COUNT_THRESHOLD = 50
_STATE_FORMAT = 1
#: device-to-host copies above this size use the page-locked staging buffer
_STAGING_MIN_BYTES = 1 << 20
_STAGING_BYTES = 16 << 20


class ColumnRole(enum.Enum):
    VALUE = "value"
    COUNT = "count"


class ColumnOrigin(NamedTuple):
    #: index of the input feature column the output position derives from
    column: int
    role: ColumnRole


class MemberView(NamedTuple):
    """One member view.  All tensors are in host memory."""

    #: float32 ``(Rm, Wm)``
    features: torch.Tensor
    #: int32 class codes or float32 continuous targets, shape ``(Rm,)``
    labels: torch.Tensor
    #: host array of the ``n`` class labels; position k = label that code k stands for in this member
    classes: np.ndarray
    #: bool ``(Wm,)``
    categorical: torch.Tensor
    #: ``Wm`` origins
    origins: tuple[ColumnOrigin, ...]
    #: transform option ``o(m)``
    option: int


# host helpers
def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


def _fitted_list(values: np.ndarray, used: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted used values and, per input entry, its index in that list (-1 if unused)."""
    values = np.asarray(values)
    where_used = np.flatnonzero(used)
    kept = values[where_used]
    order = np.argsort(kept, kind="stable")
    rank = np.full(values.shape[0], -1, dtype=np.int64)
    rank[where_used[order]] = np.arange(where_used.shape[0], dtype=np.int64)
    return kept[order], rank


def _is_plain_numeric(arr: np.ndarray) -> bool:
    return arr.dtype.kind in "biuf"


def _map_to_fitted(values: np.ndarray, fitted: np.ndarray) -> np.ndarray:
    """Index of every value in the sorted fitted list, -1 when absent."""
    values = np.asarray(values)
    out = np.full(values.shape[0], -1, dtype=np.int64)
    if values.shape[0] == 0 or fitted.shape[0] == 0:
        return out
    if _is_plain_numeric(values) and _is_plain_numeric(fitted):
        pos = np.searchsorted(fitted, values)
        pos_c = np.minimum(pos, fitted.shape[0] - 1)
        hit = fitted[pos_c] == values
        out[hit] = pos_c[hit]
        return out
    index = {}
    for i, v in enumerate(fitted.tolist()):
        index.setdefault(v, i)
    for i, v in enumerate(values.tolist()):
        try:
            out[i] = index.get(v, -1)
        except TypeError:  # unhashable value: cannot be a fitted category
            out[i] = -1
    return out


def _positions(row_positions: Any, members: int, n_rows: int) -> list[np.ndarray] | None:
    if row_positions is None:
        return None
    if len(row_positions) != members:
        raise ValueError(f"row_positions: expected {members} sequences, got {len(row_positions)}")
    out = []
    for seq in row_positions:
        if isinstance(seq, torch.Tensor):
            arr = seq.detach().to("cpu").numpy()
        else:
            arr = np.asarray(seq)
        if arr.size == 0:
            arr = arr.astype(np.int64)
        if arr.ndim != 1 or arr.dtype.kind not in "iu":
            raise ValueError("row_positions: every sequence must be one-dimensional integers")
        arr = arr.astype(np.int64)
        if arr.size and (arr.min() < 0 or arr.max() >= n_rows):
            raise ValueError(f"row_positions: positions must lie in [0, {n_rows})")
        out.append(arr)
    return out


# fitted state
class _Fitted:
    """Fitted state shared by all query transforms."""

    __slots__ = (
        "cap",
        "cat_columns",
        "classes",
        "code_keep",
        "count_cols",
        "count_offsets",
        "count_table",
        "decisions",
        "device",
        "fitted_lists",
        "flags",
        "gather_index",
        "gather_sign",
        "layout",
        "lut_cache",
        "members",
        "num_columns",
        "num_keep",
        "options",
        "power",
        "rank",
        "robust",
        "sigma",
        "std",
        "width",
        "width_member",
        "width_numeric",
    )

    def __init__(self) -> None:
        self.lut_cache: tuple[Any, Any, torch.Tensor] | None = None


def _derived_table(
    fitted: _Fitted,
    numeric: torch.Tensor,
    aligned: torch.Tensor | None,
    *,
    rows: int,
) -> torch.Tensor:
    """Retained derived columns ``(W, rows)`` float64 in layout order."""
    dev = fitted.device
    out = torch.empty((fitted.width, rows), dtype=torch.float64, device=dev)
    wn = fitted.width_numeric
    if wn:
        num_t = numeric.t()
        if wn == numeric.shape[1]:
            out[:wn].copy_(num_t)
        else:
            out[:wn].copy_(num_t[fitted.num_keep])
    n_count = fitted.count_cols.shape[0]
    if n_count:
        idx = aligned[fitted.count_cols].add_(fitted.count_offsets[:, None])
        out[wn : wn + n_count].copy_(fitted.count_table[idx])
    if fitted.code_keep.shape[0]:
        out[wn + n_count :].copy_(aligned[fitted.code_keep])
    return out


def _option_stack(fitted: _Fitted, x: torch.Tensor) -> torch.Tensor:
    """Standardised and hard-clipped ``x`` (W, R) -> ``(O, W, R)`` option outputs, sigma-clipped."""
    o_used = fitted.options
    w, r = x.shape
    u = torch.empty((o_used, w, r), dtype=torch.float64, device=x.device)
    if o_used == 1 and fitted.robust is not None:
        _ops.robust_apply(x, *fitted.robust, out=u[0])
    else:
        u[IDENTITY].copy_(x)
    if o_used > POWER:
        a, mean_g, sd_g = fitted.power
        _ops.power_apply(x, a, mean_g, sd_g, out=u[POWER])
    if o_used > ROBUST:
        med, d = fitted.robust
        _ops.robust_apply(x, med, d, out=u[ROBUST])
    if o_used > RANK:
        _ops.rank_apply(x, fitted.rank, out=u[RANK])
    lo, hi = fitted.sigma
    _ops.sigma_apply_(u, lo, hi)
    return u


def _transposed32(u: torch.Tensor) -> torch.Tensor:
    """Option stack ``(O, W, R)`` float64 -> ``(R, O*W)`` float32."""
    o_used, w, r = u.shape
    ut = torch.empty((r, o_used * w), dtype=torch.float32, device=u.device)
    ut.copy_(u.view(o_used * w, r).t())
    return ut


def _members_from_stack(
    fitted: _Fitted,
    ut: torch.Tensor,
    rows: list[torch.Tensor] | None,
    *,
    first: int = 0,
    stop: int | None = None,
) -> torch.Tensor:
    """Member rows, stacked along axis 0, float32 ``(sum Rm, Wm)``."""
    r, ow = ut.shape
    stop = fitted.members if stop is None else stop
    m_count = stop - first
    wm = fitted.width_member
    lengths = [r] * m_count if rows is None else [int(t.shape[0]) for t in rows]
    out = torch.empty((sum(lengths), wm), dtype=torch.float32, device=ut.device)
    start = 0
    for m in range(m_count):
        part = out[start : start + lengths[m]]
        cols = fitted.gather_index[first + m]
        if rows is None:
            torch.index_select(ut, 1, cols, out=part)
        elif lengths[m] * ow <= r * wm:
            torch.index_select(ut.index_select(0, rows[m]), 1, cols, out=part)
        else:
            torch.index_select(ut.index_select(1, cols), 0, rows[m], out=part)
        if rows is not None:
            part.mul_(fitted.gather_sign[first + m])
        start += lengths[m]
    if rows is None:
        out.view(m_count, r, wm).mul_(fitted.gather_sign[first:stop, None, :])
    return out


def _to_host(t: torch.Tensor) -> torch.Tensor:
    """Copy to ordinary host memory of exactly the tensor's size."""
    if t.device.type == "cpu":
        return t
    nbytes = t.numel() * t.element_size()
    if t.device.type != "cuda" or nbytes <= _STAGING_MIN_BYTES:
        return t.to("cpu")
    src = t.contiguous().view(-1).view(torch.uint8)
    dst = torch.empty(t.shape, dtype=t.dtype)
    dst_bytes = dst.view(-1).view(torch.uint8)
    chunk = min(nbytes, _STAGING_BYTES)
    stage = torch.empty(chunk, dtype=torch.uint8, pin_memory=True)
    stream = torch.cuda.current_stream(t.device)
    for start in range(0, nbytes, chunk):
        stop = min(start + chunk, nbytes)
        part = stage[: stop - start]
        part.copy_(src[start:stop], non_blocking=True)
        stream.synchronize()
        dst_bytes[start:stop].copy_(part)
    return dst


def validate_gather_index(state: dict[str, Any], planes: tuple[int, ...], *, name: str) -> None:
    """Check that each member selects the saved columns from its expected transform plane."""
    width = _check_int("width", state.get("width"), 0)
    kept = _check_int("width_member", state.get("width_member"), 0)
    members = len(planes)
    index = state.get("gather_index")
    decisions = state.get("decisions")
    orders = decisions.get("column_orders") if isinstance(decisions, dict) else None
    if (
        state.get("members") != members or state.get("options") != max(planes) + 1
        or kept != min(width, _check_int("cap", state.get("cap"), 1))
        or not isinstance(orders, torch.Tensor) or orders.dtype != torch.int64 or orders.shape != (members, width)
        or not isinstance(index, torch.Tensor) or index.dtype != torch.int64 or index.shape != (members, kept)
    ):
        raise ValueError(f"invalid {name} gather index")
    columns = orders[:, :kept]
    expected = torch.tensor(planes, device=orders.device)[:, None] * width + columns
    if not bool(((columns >= 0) & (columns < width)).all()) or not torch.equal(index, expected):
        raise ValueError(f"invalid {name} gather index")


def _validate_robust_plane(state: dict[str, Any]) -> None:
    """Check the compact transform before copying its host tensors to the device."""
    width = state["width"]

    def has_pair(name: str, shape: tuple[int, ...]) -> bool:
        pair = state.get(name)
        return isinstance(pair, (list, tuple)) and len(pair) == 2 and all(
            isinstance(t, torch.Tensor) and t.dtype == torch.float64 and t.shape == shape for t in pair
        )

    if (
        state.get("members") != 1 or state.get("power") is not None or state.get("rank") is not None
        or not has_pair("robust", (width,)) or not has_pair("sigma", (1, width))
    ):
        raise ValueError("invalid single-member Robust statistics")
    median, scale = state["robust"]
    lo, hi = state["sigma"]
    # robust_fit returns two NaNs for a retained column with no observations (e.g. a one-row pool).
    valid = (torch.isfinite(median) & torch.isfinite(scale) & (scale > 0)) | (median.isnan() & scale.isnan())
    if not bool(valid.all()) or not bool((torch.isfinite(lo) & torch.isfinite(hi) & (lo <= hi)).all()):
        raise ValueError("invalid single-member Robust statistics")
    # Fast stores its only transform in plane zero.
    validate_gather_index(state, (0,), name="single-member Robust")


class PreprocessingPipeline:
    """The fitted pipeline state object and its two operations."""

    __slots__ = ("_state",)

    def __init__(self) -> None:
        """Create an unfitted pipeline."""
        self._state: _Fitted | None = None

    # fit
    def fit(
        self,
        table: EncodedTable,
        target: EncodedLabels | torch.Tensor,
        *,
        members: int,
        generator: torch.Generator,
        cap: int = COLUMN_CAP,
        options: Sequence[int] | None = None,
        row_positions: Sequence[torch.Tensor | np.ndarray | Sequence[int]] | None = None,
        prepared: PreparedPool | None = None,
        columns_per_batch: int | None = None,
        members_per_batch: int | None = None,
    ) -> list[MemberView]:
        """Fit on the candidate pool and return the ``members`` member views."""
        m_count = _check_int("members", members, 1)
        cap = _check_int("cap", cap, 1)
        if options is None:
            choices = np.arange(m_count, dtype=np.int64) % _OPTIONS
        else:
            choices = np.asarray(options)
            if (choices.shape != (m_count,) or choices.dtype.kind not in "iu"
                    or np.any(choices < 0) or np.any(choices >= _OPTIONS)):
                raise ValueError(f"options must specify one integer in [0, {_OPTIONS}) per member")
            choices = choices.astype(np.int64, copy=False)
        if prepared is None:
            prepared = prepare_pool(table, target, cap=cap)
        elif prepared.table is not table or prepared.target is not target or prepared.state.cap != cap:
            raise ValueError("the prepared pool must match the table, target and cap")
        if not prepared.values:
            raise ValueError("the prepared pool has already been used")
        positions = _positions(row_positions, m_count, table.numeric.shape[0])
        columns = max(1, prepared.state.width) if columns_per_batch is None else _check_int(
            "columns_per_batch", columns_per_batch, 1
        )
        batch = m_count if members_per_batch is None else _check_int("members_per_batch", members_per_batch, 1)

        with torch.autocast(device_type=table.numeric.device.type, enabled=False), torch.no_grad():
            state, views = _fit(prepared, choices, positions, generator, columns, batch)
        self._state = state
        return views

    # query transform
    def transform(self, table: EncodedTable) -> list[torch.Tensor]:
        """Query transform: ``members`` float32 ``(Q, Wm)`` tensors on the pipeline's device."""
        st = self._state
        if st is None:
            raise RuntimeError("the pipeline has not been fitted")
        flags = np.asarray(table.flags, dtype=bool).reshape(-1)
        if flags.shape != st.flags.shape or not np.array_equal(flags, st.flags):
            raise ValueError("query table: columns differ from the fitted table")
        dev = st.device
        numeric = table.numeric
        q_rows = int(numeric.shape[0])
        if q_rows == 0 or st.width_member == 0:
            return [
                torch.empty((q_rows, st.width_member), dtype=torch.float32, device=dev)
                for _ in range(st.members)
            ]
        with torch.autocast(device_type=dev.type, enabled=False), torch.no_grad():
            numeric = numeric.to(dev)
            aligned = None
            if st.cat_columns:
                lut = _query_lut(st, table.categories)
                aligned = _align(table.codes.to(dev), lut)
            x = _derived_table(st, numeric, aligned, rows=q_rows)
            del aligned
            mu, scale = st.std
            _ops.standardize_apply_(x, mu, scale)
            u = _option_stack(st, x)
            del x
            ut = _transposed32(u)
            del u
            out = _members_from_stack(st, ut, None)
        return list(out.view(st.members, q_rows, st.width_member).unbind(0))

    def _need(self) -> _Fitted:
        if self._state is None:
            raise RuntimeError("the pipeline has not been fitted")
        return self._state

    @property
    def fitted(self) -> bool:
        return self._state is not None

    @property
    def members(self) -> int:
        return self._need().members

    @property
    def cap(self) -> int:
        return self._need().cap

    @property
    def layout(self) -> tuple[ColumnOrigin, ...]:
        """Return the column origins before member-specific reordering."""
        return self._need().layout

    @property
    def width(self) -> int:
        """Number of retained columns before applying the member width limit."""
        return self._need().width

    @property
    def numeric_width(self) -> int:
        """Number of retained numerical columns."""
        return self._need().width_numeric

    @property
    def member_width(self) -> int:
        """Number of columns in each member view."""
        return self._need().width_member

    @property
    def device(self) -> torch.device:
        return self._need().device

    # Fitted state serialization
    def state_dict(self) -> dict[str, Any]:
        """Plain-data state (host tensors, numpy arrays, built-ins), decisions included."""
        st = self._need()

        def host(t: torch.Tensor) -> torch.Tensor:
            return t.detach().to("cpu", copy=True)

        signs, orders, offsets = st.decisions
        return {
            "format": _STATE_FORMAT,
            "members": st.members,
            "cap": st.cap,
            "flags": st.flags.copy(),
            "num_columns": list(st.num_columns),
            "cat_columns": list(st.cat_columns),
            "fitted_lists": [np.array(v, copy=True) for v in st.fitted_lists],
            "classes": np.array(st.classes, copy=True),
            "width": st.width,
            "width_numeric": st.width_numeric,
            "width_member": st.width_member,
            "options": st.options,
            "layout": [(o.column, o.role.value) for o in st.layout],
            "num_keep": host(st.num_keep),
            "count_cols": host(st.count_cols),
            "count_offsets": host(st.count_offsets),
            "count_table": host(st.count_table),
            "code_keep": host(st.code_keep),
            "std": [host(t) for t in st.std],
            "power": [host(t) for t in st.power] if st.power is not None else None,
            "robust": [host(t) for t in st.robust] if st.robust is not None else None,
            "rank": (
                [host(st.rank.values), host(st.rank.probs), host(st.rank.count)]
                if st.rank is not None
                else None
            ),
            "sigma": [host(t) for t in st.sigma],
            "gather_index": host(st.gather_index),
            "gather_sign": host(st.gather_sign),
            "decisions": {
                "signs": signs.clone(),
                "column_orders": orders.clone(),
                "class_offsets": offsets.clone(),
            },
        }

    @classmethod
    def from_state(cls, state: dict[str, Any], device: torch.device | str) -> PreprocessingPipeline:
        """Restore fitted statistics on ``device`` without drawing new random values."""
        if not isinstance(state, dict) or state.get("format") != _STATE_FORMAT:
            raise ValueError("unknown pipeline state format")
        if state.get("options") == 1 and state.get("robust") is not None:
            _validate_robust_plane(state)
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())

        def put(t: Any) -> torch.Tensor:
            return torch.as_tensor(t).to(dev, copy=True)

        st = _Fitted()
        st.device = dev
        st.members = int(state["members"])
        st.cap = int(state["cap"])
        st.flags = np.asarray(state["flags"], dtype=bool).copy()
        st.num_columns = tuple(int(c) for c in state["num_columns"])
        st.cat_columns = tuple(int(c) for c in state["cat_columns"])
        st.fitted_lists = tuple(np.array(v, copy=True) for v in state["fitted_lists"])
        st.classes = np.array(state["classes"], copy=True)
        st.width = int(state["width"])
        st.width_numeric = int(state["width_numeric"])
        st.width_member = int(state["width_member"])
        st.options = int(state["options"])
        st.layout = tuple(ColumnOrigin(int(c), ColumnRole(r)) for c, r in state["layout"])
        st.num_keep = put(state["num_keep"])
        st.count_cols = put(state["count_cols"])
        st.count_offsets = put(state["count_offsets"])
        st.count_table = put(state["count_table"])
        st.code_keep = put(state["code_keep"])
        st.std = tuple(put(t) for t in state["std"])
        st.power = tuple(put(t) for t in state["power"]) if state["power"] is not None else None
        st.robust = tuple(put(t) for t in state["robust"]) if state["robust"] is not None else None
        if state["rank"] is not None:
            v, p, c = (put(t) for t in state["rank"])
            st.rank = _ops.RankKnots(v, p, c)
        else:
            st.rank = None
        st.sigma = tuple(put(t) for t in state["sigma"])
        st.gather_index = put(state["gather_index"])
        st.gather_sign = put(state["gather_sign"])
        dec = state["decisions"]
        st.decisions = (
            torch.as_tensor(dec["signs"]).to("cpu", torch.int64, copy=True),
            torch.as_tensor(dec["column_orders"]).to("cpu", torch.int64, copy=True),
            torch.as_tensor(dec["class_offsets"]).to("cpu", torch.int64, copy=True),
        )
        obj = cls()
        obj._state = st
        return obj


# categorical alignment
def _align(codes: torch.Tensor, lut: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Aligned codes ``(Cc, R)`` int64 through a flat lookup table."""
    flat, starts = lut
    return flat[_flat_index(codes, starts)]


def _flat_index(codes: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
    """``(Cc, R)`` int64 positions in a flat per-column table: ``start + 1 + max(code, -1)``."""
    idx = codes.t().to(torch.int64).clamp_min_(-1)
    return idx.add_(starts[:, None] + 1)


def _query_lut(st: _Fitted, categories: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat table input code -> fitted code for the lists of ``categories`` (cached by identity)."""
    lists = tuple(categories.lists)
    cache = st.lut_cache
    if cache is not None and cache[0] is categories and len(cache[1]) == len(lists) and all(
        a is b for a, b in zip(cache[1], lists, strict=True)
    ):
        return cache[2]
    if len(lists) != len(st.cat_columns):
        raise ValueError("query table: number of category lists differs from the fitted table")
    sizes = [int(np.asarray(v).shape[0]) for v in lists]
    starts = np.zeros(len(sizes), dtype=np.int64)
    if sizes:
        starts[1:] = np.cumsum(np.asarray(sizes, dtype=np.int64) + 1)[:-1]
    total = int(sum(sizes) + len(sizes))
    flat = np.full(total, -1, dtype=np.int64)
    for j, (vals, fitted) in enumerate(zip(lists, st.fitted_lists, strict=True)):
        flat[starts[j] + 1 : starts[j] + 1 + sizes[j]] = _map_to_fitted(vals, fitted)
    packed = torch.from_numpy(np.concatenate([flat, starts]))
    packed = packed.to(st.device, non_blocking=False)
    pair = (packed[:total], packed[total:])
    st.lut_cache = (categories, lists, pair)
    return pair


class PreparedPool(NamedTuple):
    """Shared fit data ready for a single ensemble, before drawing member randomness."""

    table: EncodedTable
    target: EncodedLabels | torch.Tensor
    state: _Fitted
    values: list[torch.Tensor]
    base: torch.Tensor
    layout_cat: np.ndarray

    @property
    def member_width(self) -> int:
        return self.state.width_member


def prepare_pool(
    table: EncodedTable,
    target: EncodedLabels | torch.Tensor,
    *,
    cap: int = COLUMN_CAP,
) -> PreparedPool:
    """Determine the actual width once on the full pool, independently of ensemble size."""
    cap = _check_int("cap", cap, 1)
    numeric, codes = table.numeric, table.codes
    flags = np.asarray(table.flags, dtype=bool).reshape(-1)
    n_rows = int(numeric.shape[0])
    if numeric.ndim != 2 or codes.ndim != 2 or codes.shape[0] != n_rows:
        raise ValueError("table: numeric and codes must be two-dimensional with equal row counts")
    if n_rows < 1:
        raise ValueError("table: the candidate pool needs at least one row")
    if int(flags.sum()) != codes.shape[1] or flags.shape[0] != numeric.shape[1] + codes.shape[1]:
        raise ValueError("table: flags do not match the numeric and categorical columns")
    target_values = target if isinstance(target, torch.Tensor) else target.codes
    if target_values.reshape(-1).shape[0] != n_rows:
        raise ValueError("target: one value per pool row is required")
    with torch.autocast(device_type=numeric.device.type, enabled=False), torch.no_grad():
        return _prepare_pool(table, flags, target, cap)


def _prepare_pool(
    table: EncodedTable,
    flags: np.ndarray,
    target: EncodedLabels | torch.Tensor,
    cap: int,
) -> PreparedPool:
    numeric = table.numeric
    dev = numeric.device
    n_rows, n_num = int(numeric.shape[0]), int(numeric.shape[1])
    codes = table.codes.to(dev)
    n_cat = int(codes.shape[1])
    lists = tuple(np.asarray(v) for v in (table.categories.lists if n_cat else ()))
    if len(lists) != n_cat:
        raise ValueError("table: one category list per categorical column is required")
    regression = isinstance(target, torch.Tensor)
    if regression:
        class_values = np.empty(0, dtype=np.int64)
        target_values = target.to(dev).reshape(-1)
    else:
        class_values = np.asarray(target.classes).reshape(-1)
        target_values = target.codes.to(dev).reshape(-1)

    # ---- step 1: category and class counts (one bincount, one read-back) ----
    sizes = np.asarray([v.shape[0] for v in lists], dtype=np.int64)
    starts = np.zeros(n_cat, dtype=np.int64)
    if n_cat:
        starts[1:] = np.cumsum(sizes + 1)[:-1]
    cat_total = int(sizes.sum() + n_cat)
    starts_dev = torch.from_numpy(starts).to(dev)
    n_cls_in = int(class_values.shape[0])
    flat_parts = []
    cat_idx = None
    if n_cat:
        cat_idx = _flat_index(codes, starts_dev)  # (Cc, N)
        flat_parts.append(cat_idx.reshape(-1))
    if not regression:
        flat_parts.append(target_values.to(torch.int64) + cat_total)
    if flat_parts:
        counts = torch.bincount(torch.cat(flat_parts), minlength=cat_total + n_cls_in)
        counts_h = counts.cpu().numpy()
        del counts
    else:
        counts_h = np.empty(0, dtype=np.int64)
    del flat_parts

    # ---- host: fitted category lists, lookup tables, count tables ----
    fitted_lists = []
    flat_lut = np.full(cat_total, -1, dtype=np.int64)
    count_cols_l: list[int] = []
    count_offsets_l: list[int] = []
    count_values: list[np.ndarray] = []
    count_pos = 0
    for j in range(n_cat):
        s = int(starts[j])
        block = counts_h[s + 1 : s + 1 + sizes[j]]
        fl, rank = _fitted_list(lists[j], block > 0)
        fitted_lists.append(fl)
        flat_lut[s + 1 : s + 1 + sizes[j]] = rank
        k = fl.shape[0]
        if k > _COUNT_THRESHOLD:
            per_code = np.zeros(k, dtype=np.int64)
            used = rank >= 0
            per_code[rank[used]] = block[used]
            count_cols_l.append(j)
            count_offsets_l.append(count_pos + 1)  # slot 0 of the block: aligned code -1
            count_values.append(np.concatenate([[counts_h[s]], per_code]))
            count_pos += k + 1
    cls_counts = counts_h[cat_total : cat_total + n_cls_in]
    classes, cls_rank = _fitted_list(class_values, cls_counts > 0)

    # ---- step 2: derived columns before constant removal (W0, N) ----
    num_columns = tuple(int(c) for c in np.flatnonzero(~flags))
    cat_columns = tuple(int(c) for c in np.flatnonzero(flags))
    n_count = len(count_cols_l)
    w0 = n_num + n_count + n_cat
    aligned = None
    lut_dev = torch.from_numpy(np.concatenate([flat_lut, cls_rank])).to(dev)
    if n_cat:
        aligned = lut_dev[cat_idx]
        del cat_idx
    count_table = torch.log(
        torch.from_numpy(
            np.concatenate(count_values).astype(np.float32) if count_values else np.zeros(0, np.float32)
        )
        .to(dev)
        .add_(1.0)
    ).to(torch.float64)
    count_cols = torch.tensor(count_cols_l, dtype=torch.int64, device=dev)
    count_offsets = torch.tensor(count_offsets_l, dtype=torch.int64, device=dev)

    proto = _Fitted()
    proto.device = dev
    proto.width = w0
    proto.width_numeric = n_num
    proto.num_keep = torch.arange(n_num, device=dev)
    proto.count_cols = count_cols
    proto.count_offsets = count_offsets
    proto.count_table = count_table
    proto.code_keep = torch.arange(n_cat, device=dev)
    x0 = _derived_table(proto, numeric, aligned, rows=n_rows)

    if n_rows >= 2 and w0:
        const = (x0 == x0[:, :1]).all(-1) | torch.isnan(x0).all(-1)
        keep_h = ~const.cpu().numpy()
    else:
        keep_h = np.ones(w0, dtype=bool)

    keep_num = np.flatnonzero(keep_h[:n_num])
    keep_cnt = np.flatnonzero(keep_h[n_num : n_num + n_count])
    keep_code = np.flatnonzero(keep_h[n_num + n_count :])
    wn = int(keep_num.shape[0])
    width = int(keep_h.sum())
    wm = min(width, cap)
    layout = tuple(
        [ColumnOrigin(num_columns[i], ColumnRole.VALUE) for i in keep_num]
        + [ColumnOrigin(cat_columns[count_cols_l[i]], ColumnRole.COUNT) for i in keep_cnt]
        + [ColumnOrigin(cat_columns[i], ColumnRole.VALUE) for i in keep_code]
    )
    layout_cat = np.zeros(width, dtype=bool)
    layout_cat[wn + keep_cnt.shape[0] :] = True

    st = _Fitted()
    st.device = dev
    st.cap = cap
    st.flags = flags.copy()
    st.num_columns = num_columns
    st.cat_columns = cat_columns
    st.fitted_lists = tuple(fitted_lists)
    st.classes = classes
    st.width = width
    st.width_numeric = wn
    st.width_member = wm
    st.layout = layout
    st.num_keep = torch.from_numpy(keep_num).to(dev)
    st.count_cols = count_cols[torch.from_numpy(keep_cnt).to(dev)] if n_count else count_cols
    st.count_offsets = count_offsets[torch.from_numpy(keep_cnt).to(dev)] if n_count else count_offsets
    st.count_table = count_table
    st.code_keep = torch.from_numpy(keep_code).to(dev)
    if n_cat:
        st.lut_cache = (
            table.categories,
            tuple(table.categories.lists),
            (lut_dev[:cat_total], starts_dev),
        )

    if width != n_num + n_count + n_cat:
        x0 = x0[torch.from_numpy(np.flatnonzero(keep_h)).to(dev)]
    base = target_values if regression else lut_dev[cat_total:][target_values.to(torch.int64)]
    return PreparedPool(table, target, st, [x0], base, layout_cat)


def _fit(
    prepared: PreparedPool,
    choices: np.ndarray,
    positions: list[np.ndarray] | None,
    generator: torch.Generator,
    columns_per_batch: int,
    members_per_batch: int,
) -> tuple[_Fitted, list[MemberView]]:
    st = prepared.state
    m_count = len(choices)
    st.members = m_count
    # A single Robust member keeps option ID 2 but occupies plane zero.
    robust_only = m_count == 1 and choices[0] == ROBUST
    st.options = 1 if robust_only else int(choices.max()) + 1
    dev = st.device
    width, wm, wn = st.width, st.width_member, st.width_numeric
    n_num = len(st.num_columns)
    n_cls = len(st.classes)
    if n_cls:
        blocks = -(-m_count // n_cls)
        shuffled = [
            torch.randperm(n_cls, generator=generator, device=generator.device)
            for _ in range(blocks)
        ]
        offsets = torch.cat(shuffled)[:m_count].cpu().numpy()
    else:
        offsets = np.zeros(m_count, dtype=np.int64)

    if n_num:
        # Keep each member's draw separate to preserve the seeded stream.
        draws = torch.cat([
            torch.empty((1, wn), device=generator.device, dtype=torch.float64).bernoulli_(
                0.5, generator=generator
            )
            for _ in range(m_count)
        ])
        signs = np.where(draws.cpu().numpy() == 0, 1, -1)
    else:
        signs = np.empty((m_count, 0), dtype=np.int64)
    permutations = torch.stack([
        torch.randperm(width, generator=generator, device=generator.device)
        for _ in range(2)
    ])
    b_perm, r_perm = permutations.cpu().numpy()
    mm = np.arange(m_count, dtype=np.int64)[:, None]
    orders = b_perm[(mm - r_perm[None, :]) % width] if width else np.zeros((m_count, 0), np.int64)

    st.decisions = (
        torch.from_numpy(signs.copy()),
        torch.from_numpy(orders.copy()),
        torch.from_numpy(offsets.copy()),
    )

    kept_order = orders[:, :wm]
    gidx = kept_order if robust_only else choices[:, None] * width + kept_order
    sign_full = np.ones((m_count, width), dtype=np.float32)
    if wn:
        sign_full[:, :wn] = signs
    gsign = np.take_along_axis(sign_full, kept_order, axis=1) if wm else np.zeros((m_count, 0), np.float32)
    st.gather_index = torch.from_numpy(gidx).to(dev)
    st.gather_sign = torch.from_numpy(np.ascontiguousarray(gsign)).to(dev)

    ut = _transposed32(_fit_chain(st, prepared.values, columns_per_batch, robust_only=robust_only))
    views = _member_views(
        st, ut, prepared.base, offsets, positions, prepared.layout_cat, kept_order, choices, members_per_batch
    )
    return st, views


def _fit_quantiles(
    st: _Fitted,
    x: torch.Tensor,
    nan_mask: torch.Tensor,
    cnt: torch.Tensor,
    groups: Sequence[slice],
) -> None:
    """Sort whole columns in batches. Write each set of knots into its final storage."""
    for group in groups:
        srt = _ops.sorted_with_sentinel(x[group], nan_mask[group])
        robust = _ops.robust_fit(srt, cnt[group])
        rank = _ops.rank_fit(srt, cnt[group]) if st.options > RANK else None
        del srt
        if len(groups) == 1:
            st.robust, st.rank = robust, rank
            return
        if st.robust is None:
            st.robust = (x.new_empty(st.width), x.new_empty(st.width))
            if rank is not None:
                shape = (st.width, rank.values.shape[1])
                st.rank = _ops.RankKnots(x.new_empty(shape), x.new_empty(shape), cnt.new_empty(st.width))
        for target, source in zip(st.robust, robust, strict=True):
            target[group].copy_(source)
        if rank is not None:
            st.rank.values[group].copy_(rank.values)
            st.rank.probs[group].copy_(rank.probs)
            st.rank.count[group].copy_(rank.count)
        del robust, rank


def _fit_chain(
    st: _Fitted,
    holder: list[torch.Tensor],
    columns: int,
    *,
    robust_only: bool,
) -> torch.Tensor:
    """Fit the shared option stack, bounding sort and transform workspaces by column.

    Float reductions keep the original tensor shapes. Changing the CUDA reduction
    order can flip near ties in the power transform's likelihood search.
    """
    x = holder.pop()
    groups = [slice(None)] if columns >= st.width else [
        slice(first, first + columns) for first in range(0, st.width, columns)
    ]
    st.std = _ops.standardize_fit(x)
    _ops.standardize_apply_(x, *st.std)
    nan_mask = torch.isnan(x)
    fin = ~nan_mask
    cnt = fin.sum(-1)
    o_used = st.options
    st.power = st.robust = st.rank = None
    if o_used > POWER:
        st.power = _ops.power_fit(x, fin, fin.to(torch.float64), cnt)
    if robust_only or o_used > ROBUST:
        _fit_quantiles(st, x, nan_mask, cnt, groups)
    del nan_mask

    u = x.new_empty((o_used,) + tuple(x.shape))
    if robust_only:
        for group in groups:
            _ops.robust_apply(x[group], *(p[group] for p in st.robust), out=u[0, group])
    else:
        u[IDENTITY].copy_(x)
    del x
    for group in groups:
        if o_used > POWER:
            _ops.power_apply(u[IDENTITY, group], *(p[group] for p in st.power), out=u[POWER, group])
        if o_used > ROBUST:
            _ops.robust_apply(u[IDENTITY, group], *(p[group] for p in st.robust), out=u[ROBUST, group])
        if o_used > RANK:
            rank = _ops.RankKnots(st.rank.values[group], st.rank.probs[group], st.rank.count[group])
            _ops.rank_apply(u[IDENTITY, group], rank, out=u[RANK, group])

    lo, hi = st.sigma = _ops.sigma_fit(u, fin, cnt)
    del fin
    for group in groups:
        _ops.sigma_apply_(u[:, group], lo[:, group], hi[:, group])
    return u


def _member_views(
    st: _Fitted,
    ut: torch.Tensor,
    base: torch.Tensor,
    offsets: np.ndarray,
    positions: list[np.ndarray] | None,
    layout_cat: np.ndarray,
    kept_order: np.ndarray,
    choices: np.ndarray,
    members_per_batch: int,
) -> list[MemberView]:
    """Gather consecutive members and transfer each batch before materialising the next."""
    dev = ut.device
    n_rows = int(ut.shape[0])
    classes = st.classes
    n_cls = int(classes.shape[0])
    views = []
    for first in range(0, st.members, members_per_batch):
        stop = min(first + members_per_batch, st.members)
        if positions is None:
            lengths = [n_rows] * (stop - first)
            rows = None
            flat_rows = torch.arange(n_rows, device=dev).repeat(stop - first)
        else:
            batch = positions[first:stop]
            lengths = [int(p.shape[0]) for p in batch]
            flat_rows = torch.from_numpy(np.concatenate(batch)).to(dev)
            rows = list(torch.split(flat_rows, lengths))
        feats = _members_from_stack(st, ut, rows, first=first, stop=stop)
        if n_cls:
            member_of_row = torch.from_numpy(np.repeat(offsets[first:stop], lengths)).to(dev)
            labels = torch.remainder(base[flat_rows] - member_of_row, n_cls).to(torch.int32)
        else:
            labels = base[flat_rows]
        feat_list = torch.split(_to_host(feats), lengths)
        label_list = torch.split(_to_host(labels), lengths)
        del feats, labels
        for m in range(first, stop):
            order = kept_order[m]
            f = int(offsets[m])
            views.append(
                MemberView(
                    features=feat_list[m - first],
                    labels=label_list[m - first],
                    classes=classes[(np.arange(n_cls) + f) % n_cls] if n_cls else classes.copy(),
                    categorical=torch.from_numpy(layout_cat[order].copy()),
                    origins=tuple(st.layout[int(i)] for i in order),
                    option=int(choices[m]),
                )
            )
    return views
