"""Encode numerical and categorical columns for model input.

Categorical values are aligned on the host. Each row code indexes its
column's category list. The code ``-1`` represents a missing or unknown value.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import torch
from pandas.api.types import infer_dtype

__all__ = [
    "CategoryState",
    "EncodedLabels",
    "EncodedTable",
    "check_category_lists",
    "check_code_range",
    "encode_fit",
    "encode_labels",
    "encode_query",
    "infer_categorical",
]

_MIN_ROWS = 151  # minimum rows for the low-cardinality rule
_MIN_DISTINCT = 2
_MAX_DISTINCT = 3
_PREFIX_ROWS = 1024  # row prefix sufficient for an early negative decision
_PROBE_ROWS = 16  # cheap first probe inside the prefix (any negative is final)
_MISSING = -1

_TORCH_CAST_TYPES = (np.dtype(np.float64), np.dtype(np.float32))
_BOOL_DOMAIN = np.array([False, True])
_INT8_DOMAIN = np.arange(-128, 128, dtype=np.int8)  # index = value + 128
_UINT8_DOMAIN = np.arange(0, 256, dtype=np.uint8)


# public containers
class CategoryState:
    """The fitted category lists of the categorical feature columns."""

    __slots__ = ("lists",)

    lists: tuple[np.ndarray, ...]

    def __init__(self, lists: Sequence[np.ndarray]) -> None:
        if isinstance(lists, (str, bytes)) or not isinstance(lists, Sequence):
            raise TypeError("lists must be a sequence of one-dimensional arrays")
        owned = []
        for j, values in enumerate(lists):
            arr = _list_array(values)
            if arr.ndim != 1:
                raise ValueError(f"fitted list {j} is not one-dimensional")
            arr = arr.copy()
            arr.flags.writeable = False
            owned.append(arr)
        self.lists = tuple(owned)

    @property
    def sizes(self) -> tuple[int, ...]:
        """``n_j`` per categorical column."""
        return tuple(int(arr.shape[0]) for arr in self.lists)

    def state_dict(self) -> dict[str, Any]:
        """Serialize the fitted category lists as plain data."""
        entries: list[dict[str, Any]] = []
        for arr in self.lists:
            if arr.dtype == object:
                entries.append({"kind": "text", "values": [str(v) for v in arr]})
            else:
                entries.append({"kind": "number", "values": arr.copy()})
        return {"format": 1, "lists": entries}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> CategoryState:
        if not isinstance(state, dict) or set(state) != {"format", "lists"}:
            raise ValueError("not a CategoryState state")
        if state["format"] != 1:
            raise ValueError(f"unknown CategoryState format {state['format']!r}")
        lists = []
        for entry in state["lists"]:
            kind = entry["kind"]
            if kind == "text":
                arr = np.empty(len(entry["values"]), dtype=object)
                arr[:] = [str(v) for v in entry["values"]]
            elif kind == "number":
                arr = np.asarray(entry["values"])
                if arr.dtype.kind not in "biuf":
                    raise ValueError("numeric fitted list with a non-numeric dtype")
            else:
                raise ValueError(f"unknown fitted-list kind {kind!r}")
            lists.append(arr)
        return cls(lists)

    def __repr__(self) -> str:
        return f"CategoryState(sizes={self.sizes})"


class EncodedTable(NamedTuple):
    """A feature table on a device."""

    #: float32 ``(R, Cn)``, row-major contiguous; column k = k-th column with flag ``False``.
    numeric: torch.Tensor
    #: int32 ``(R, Cc)``, row-major contiguous; negative = missing or unknown.
    codes: torch.Tensor
    #: bool ``(C,)`` host array: the categorical flag of every feature column.
    flags: np.ndarray
    categories: CategoryState


class EncodedLabels(NamedTuple):
    """Class labels and their integer codes."""

    #: one-dimensional host array of the distinct class labels in ascending order,
    #: in the value type of the labels given.
    classes: np.ndarray
    #: int32 ``(R,)`` on the device: position of the row's label in ``classes``.
    codes: torch.Tensor


# helpers: values and kinds
def _list_array(values: Any) -> np.ndarray:
    """Convert category values to a numeric or object array on the host."""
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy()
    if isinstance(values, (pd.Index, pd.Series, pd.api.extensions.ExtensionArray)):
        values = values.to_numpy()
    arr = np.asarray(values)
    kind = arr.dtype.kind
    if kind in "biuf":
        return arr
    if kind == "O":
        if all(type(v) is str for v in arr.ravel()):
            return arr
        out = np.empty(arr.shape, dtype=object)
        out[...] = [str(v) if isinstance(v, str) else v for v in arr.ravel()]
        return out
    if kind == "U":
        return arr.astype(object)
    if kind == "S":
        out = np.empty(arr.shape, dtype=object)
        out[...] = [v.decode("utf-8") for v in arr.ravel()]
        return out
    raise TypeError(f"a category list must hold numbers or text, not {arr.dtype}")


def _normalise_values(values: np.ndarray) -> np.ndarray:
    """Distinct/declared values as numbers or as an object array of ``str``."""
    if values.dtype.kind in "biuf":
        return values
    obj = np.asarray(values, dtype=object)
    if obj.shape[0] == 0:
        return obj
    inferred = infer_dtype(obj, skipna=False)
    if inferred == "string":
        if not all(type(v) is str for v in obj):
            obj = np.array([str(v) for v in obj], dtype=object)
        return obj
    if inferred == "boolean":
        return obj.astype(bool)
    if inferred == "integer":
        return obj.astype(np.int64)
    if inferred in ("floating", "mixed-integer-float"):
        return obj.astype(np.float64)
    raise TypeError(f"values of kind {inferred!r} are neither numbers nor text")


def _is_text(values: np.ndarray) -> bool:
    return values.dtype == object


def _numeric_common_type(a: np.dtype, b: np.dtype) -> np.dtype:
    if a == b:
        return a
    if a.kind == "f" or b.kind == "f":
        return np.dtype(np.float64)
    wide_unsigned = (a.kind == "u" and a.itemsize == 8) or (b.kind == "u" and b.itemsize == 8)
    if wide_unsigned:
        if a.kind in "bu" and b.kind in "bu":
            return np.dtype(np.uint64)
        return np.dtype(np.float64)
    return np.dtype(np.int64)


def _match(fitted: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Position in ``fitted`` (ascending, distinct) of each value, ``-1`` if absent."""
    n = fitted.shape[0]
    if _is_text(fitted):
        pos = pd.Index(fitted, dtype=object).get_indexer(values)
        return pos.astype(np.int32, copy=False)
    ct = _numeric_common_type(fitted.dtype, values.dtype)
    ref = fitted.astype(ct, copy=False)
    probe = values.astype(ct, copy=False)
    pos = np.searchsorted(ref, probe)
    hit = ref[np.minimum(pos, n - 1)] == probe
    hit &= pos < n
    return np.where(hit, pos, _MISSING).astype(np.int32)


def _distinct_positions(values: np.ndarray) -> np.ndarray:
    """Indices ordering distinct values ascending (numbers or code points)."""
    if values.shape[0] <= 1:
        return np.arange(values.shape[0], dtype=np.intp)
    return np.argsort(values, kind="stable")


# column families
_F_REAL, _F_INT, _F_BOOL, _F_CAT, _F_TEXT, _F_OBJECT, _F_DATE, _F_BAD = range(8)


def _family(dtype: Any) -> int:
    if isinstance(dtype, np.dtype):
        kind = dtype.kind
        if kind == "f":
            return _F_REAL
        if kind in "iu":
            return _F_INT
        if kind == "b":
            return _F_BOOL
        if kind == "O":
            return _F_OBJECT
        if kind == "M":
            return _F_DATE
        return _F_BAD  # complex, time differences, bytes, void ...
    if isinstance(dtype, pd.CategoricalDtype):
        return _F_CAT
    if isinstance(dtype, pd.StringDtype):
        return _F_TEXT
    if isinstance(dtype, (pd.PeriodDtype, pd.DatetimeTZDtype)):
        return _F_DATE
    return _F_BAD


def _column(frame: pd.DataFrame, position: int) -> pd.Series:
    """The column at ``position``."""
    if frame.columns.is_unique:
        series = frame[frame.columns[position]]
        if isinstance(series, pd.Series):
            return series
    return frame.iloc[:, position]


def _column_domain(series: pd.Series, family: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """``(row codes, domain, every domain value used)`` of one column.

    Row codes index ``domain``; ``-1`` marks a missing entry.
    """
    if family == _F_CAT:
        cat = series.array
        cats = cat.categories
        domain = _normalise_values(cats.to_numpy())
        return cat.codes, domain, False
    if family in (_F_TEXT, _F_OBJECT):
        source = series.to_numpy() if family == _F_OBJECT else series.array
        codes, uniques = pd.factorize(source)
        uniques = np.asarray(uniques, dtype=object)
        return codes, _normalise_values(uniques), True
    x = series.to_numpy()
    kind = x.dtype.kind
    if kind == "b":
        return x.view(np.uint8), _BOOL_DOMAIN, False
    if kind in "iu":
        if x.dtype.itemsize == 1:
            if kind == "i":
                return np.bitwise_xor(x.view(np.uint8), np.uint8(128)), _INT8_DOMAIN, False
            return x, _UINT8_DOMAIN, False
        if x.shape[0] == 0:
            return np.empty(0, np.intp), x[:0], True
        lo = x.min()
        hi = x.max()
        span = int(hi) - int(lo) + 1
        if span <= max(4096, 2 * x.shape[0]):
            if kind == "u":
                idx = x - lo
            else:
                idx = x.astype(np.int64, copy=False) - np.int64(lo)
            return idx, _int_range(lo, span, x.dtype), False
    codes, uniques = pd.factorize(x)
    return codes, np.asarray(uniques), True


def _int_range(lo: Any, span: int, dtype: np.dtype) -> np.ndarray:
    """``lo, lo + 1, ..., lo + span - 1`` in ``dtype``, exact at the ends of its range."""
    if dtype.kind == "u":
        return (np.arange(span, dtype=np.uint64) + np.uint64(lo)).astype(dtype)
    return (np.arange(span, dtype=np.int64) + np.int64(lo)).astype(dtype)


def _check_flags(flags: Sequence[bool] | np.ndarray, columns: int) -> np.ndarray:
    arr = np.asarray(flags)
    if arr.ndim != 1:
        raise ValueError("the flag vector must be one-dimensional")
    if arr.shape[0] != columns:
        raise ValueError(
            f"flag vector has {arr.shape[0]} entries but the frame has {columns} columns"
        )
    if arr.dtype != np.bool_:
        if arr.shape[0] and not all(isinstance(v, (bool, np.bool_)) for v in arr.tolist()):
            raise ValueError("the flag vector must hold booleans")
        arr = arr.astype(np.bool_)
    return arr.copy()


def _check_frame(frame: Any) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"expected a pandas DataFrame, got {type(frame).__name__}")
    return frame


# Column kinds
def _distinct_capped(block: np.ndarray, real: bool) -> np.ndarray:
    """Distinct entries per row of ``block`` (one column per row), capped at 4.

    Missing (NaN) entries count as one distinct entry together; reals are
    compared as numbers.
    """
    m = block.shape[0]
    if real:
        missing = np.isnan(block)
        count = missing.any(axis=1).astype(np.int64)
        remaining = ~missing
    else:
        count = np.zeros(m, np.int64)
        remaining = np.ones(block.shape, dtype=bool)
    rows = np.arange(m)
    for _ in range(_MAX_DISTINCT):
        present = remaining.any(axis=1)
        if not present.any():
            break
        count += present
        pick = block[rows, remaining.argmax(axis=1)]
        remaining &= block != pick[:, None]
    count += remaining.any(axis=1)
    return np.minimum(count, _MAX_DISTINCT + 1)


def _low_cardinality(frame: pd.DataFrame, positions: list[int], target: np.dtype) -> np.ndarray:
    """Infer categorical flags for numeric columns with at least 151 rows."""
    real = target.kind == "f"
    rows = frame.shape[0]
    decided = np.zeros(len(positions), dtype=bool)
    undecided = np.arange(len(positions))
    for depth in (_PROBE_ROWS, _PREFIX_ROWS):
        if undecided.size == 0 or depth >= rows:
            break
        cols = [positions[k] for k in undecided]
        part = frame.iloc[:depth].iloc[:, cols].to_numpy(dtype=target)
        counts = _distinct_capped(np.ascontiguousarray(part.T), real)
        undecided = undecided[counts <= _MAX_DISTINCT]
    if undecided.size:
        cols = [positions[k] for k in undecided]
        whole = frame.iloc[:, cols].to_numpy(dtype=target)
        counts = _distinct_capped(np.ascontiguousarray(whole.T), real)
        decided[undecided] = (counts >= _MIN_DISTINCT) & (counts <= _MAX_DISTINCT)
    return decided


def infer_categorical(frame: pd.DataFrame) -> np.ndarray:
    """Infer a categorical flag for each feature column."""
    frame = _check_frame(frame)
    dtypes = list(frame.dtypes)
    flags = np.zeros(len(dtypes), dtype=bool)
    groups: dict[str, list[int]] = {"f": [], "i": [], "u": []}
    for c, dtype in enumerate(dtypes):
        fam = _family(dtype)
        if fam in (_F_BOOL, _F_CAT, _F_TEXT):
            flags[c] = True
        elif fam == _F_OBJECT:
            if infer_dtype(_column(frame, c).to_numpy(), skipna=True) != "string":
                raise TypeError(
                    f"column {c} ({frame.columns[c]!r}) is object-typed but not text"
                )
            flags[c] = True
        elif fam in (_F_REAL, _F_INT):
            groups[dtype.kind].append(c)
        elif fam == _F_DATE:
            pass
        else:
            raise TypeError(f"column {c} ({frame.columns[c]!r}) has unsupported type {dtype}")
    if frame.shape[0] < _MIN_ROWS:
        return flags
    targets = {"f": np.dtype(np.float64), "i": np.dtype(np.int64), "u": np.dtype(np.uint64)}
    for kind, positions in groups.items():
        if positions:
            flags[positions] = _low_cardinality(frame, positions, targets[kind])
    return flags


# Table encoding for fitting and prediction
def _host_buffer(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    pin = device.type == "cuda" and shape[0] * (shape[1] if len(shape) > 1 else 1) > 0
    return torch.empty(shape, dtype=dtype, pin_memory=pin)


def _column_runs(positions: list[int]) -> list[tuple[int, int, int]]:
    """Maximal runs of consecutive frame positions as ``(start, stop, block offset)``."""
    runs = []
    k = 0
    while k < len(positions):
        first = positions[k]
        end = k + 1
        while end < len(positions) and positions[end] == first + (end - k):
            end += 1
        runs.append((first, first + (end - k), k))
        k = end
    return runs


def _fill_numeric(sub: pd.DataFrame, target: torch.Tensor) -> None:
    """Cast ``sub`` (R x m) to float32 into the row-major host slice ``target``."""
    kinds = set(sub.dtypes)
    if len(kinds) == 1 and next(iter(kinds)) in _TORCH_CAST_TYPES:
        # reals: cast (round to nearest even) and re-layout in one parallel pass
        source = torch.from_numpy(sub.to_numpy())
    else:
        # integers / booleans / mixed: numpy casts each block directly to float32
        source = torch.from_numpy(sub.to_numpy(dtype=np.float32))
    # the trailing unit axis keeps the copy on the parallel element-wise path
    # (torch's dedicated 2-D same-type transpose copy is single-threaded)
    target.unsqueeze(-1).copy_(source.unsqueeze(-1))


def _numeric_block(
    frame: pd.DataFrame,
    positions: list[int],
    device: torch.device,
) -> torch.Tensor:
    rows = frame.shape[0]
    count = len(positions)
    if count == 0 or rows == 0:
        return torch.empty((rows, count), dtype=torch.float32, device=device)
    host = _host_buffer((rows, count), torch.float32, device)
    runs = _column_runs(positions)
    with np.errstate(over="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)  # read-only source arrays
        if len(runs) <= max(4, count // 64):
            # column slices are views of the frame: no gather copy
            for start, stop, offset in runs:
                sub = frame if stop - start == frame.shape[1] else frame.iloc[:, start:stop]
                _fill_numeric(sub, host[:, offset : offset + stop - start])
        else:
            _fill_numeric(frame.iloc[:, positions], host)
    return host.to(device)


def _code_staging(cc: int, rows: int, device: torch.device) -> tuple[torch.Tensor, np.ndarray]:
    """Column-major (Cc, R) int32 host staging buffer and its numpy view."""
    staged = _host_buffer((cc, rows), torch.int32, device)
    return staged, staged.numpy()


def _code_block(staged: torch.Tensor, device: torch.device) -> torch.Tensor:
    """(Cc, R) host codes -> row-major (R, Cc) int32 on ``device`` (one transfer)."""
    cc, rows = staged.shape
    if cc == 0 or rows == 0:
        return torch.empty((rows, cc), dtype=torch.int32, device=device)
    on_device = staged.to(device)
    if cc == 1:
        return on_device.view(rows, 1)
    out = torch.empty((rows, cc), dtype=torch.int32, device=device)
    out.copy_(on_device.t())
    return out


def _categorical_positions(flags: np.ndarray) -> tuple[list[int], list[int]]:
    cat = np.flatnonzero(flags).tolist()
    num = np.flatnonzero(~flags).tolist()
    return num, cat


def _gather(lut: np.ndarray, codes: np.ndarray, out: np.ndarray) -> None:
    # lut has one trailing -1 slot: code -1 wraps onto it
    np.take(lut, codes, out=out, mode="wrap")


def encode_fit(
    frame: pd.DataFrame,
    flags: Sequence[bool] | np.ndarray,
    device: torch.device | str,
) -> EncodedTable:
    """Encode the training features and return their fitted category lists."""
    frame = _check_frame(frame)
    flag_arr = _check_flags(flags, frame.shape[1])
    device = torch.device(device)
    rows = frame.shape[0]
    num_pos, cat_pos = _categorical_positions(flag_arr)
    dtypes = list(frame.dtypes)

    staged, codes_host = _code_staging(len(cat_pos), rows, device)
    lists: list[np.ndarray] = []
    for j, c in enumerate(cat_pos):
        codes, domain, all_used = _column_domain(_column(frame, c), _family(dtypes[c]))
        size = domain.shape[0]
        if all_used:
            used = np.arange(size, dtype=np.intp)
        else:
            mark = np.zeros(size + 1, dtype=bool)
            mark[codes] = True  # code -1 marks the spare slot
            used = np.flatnonzero(mark[:size])
        values = domain[used]
        order = _distinct_positions(values)
        lists.append(values[order])
        lut = np.full(size + 1, _MISSING, dtype=np.int32)
        lut[used[order]] = np.arange(order.shape[0], dtype=np.int32)
        _gather(lut, codes, codes_host[j])
    state = CategoryState(lists)

    numeric = _numeric_block(frame, num_pos, device)
    code_block = _code_block(staged, device)
    return EncodedTable(numeric, code_block, flag_arr, state)


def encode_query(
    frame: pd.DataFrame,
    flags: Sequence[bool] | np.ndarray,
    state: CategoryState,
    device: torch.device | str,
) -> EncodedTable:
    """Encode query features using the fitted category lists."""
    frame = _check_frame(frame)
    flag_arr = _check_flags(flags, frame.shape[1])
    if not isinstance(state, CategoryState):
        raise TypeError("state must be a CategoryState")
    num_pos, cat_pos = _categorical_positions(flag_arr)
    if len(state.lists) != len(cat_pos):
        raise ValueError(
            f"category state holds {len(state.lists)} lists but {len(cat_pos)} columns "
            "are flagged categorical"
        )
    device = torch.device(device)
    rows = frame.shape[0]
    dtypes = list(frame.dtypes)

    staged, codes_host = _code_staging(len(cat_pos), rows, device)
    for j, c in enumerate(cat_pos):
        fitted = state.lists[j]
        codes, domain, _ = _column_domain(_column(frame, c), _family(dtypes[c]))
        if fitted.shape[0] == 0 or domain.shape[0] == 0:
            codes_host[j] = _MISSING
            continue
        if _is_text(fitted) != _is_text(domain):
            raise NotImplementedError(
                f"categorical column {c} ({frame.columns[c]!r}): "
                + ("text values against a fitted list of numbers"
                   if _is_text(domain) else "numbers against a fitted list of text")
            )
        lut = np.empty(domain.shape[0] + 1, dtype=np.int32)
        lut[:-1] = _match(fitted, domain)
        lut[-1] = _MISSING
        _gather(lut, codes, codes_host[j])

    numeric = _numeric_block(frame, num_pos, device)
    code_block = _code_block(staged, device)
    return EncodedTable(numeric, code_block, flag_arr, state)


# Label encoding
def _label_array(labels: Any) -> np.ndarray:
    if isinstance(labels, torch.Tensor):
        return labels.detach().cpu().numpy()
    if isinstance(labels, (pd.Series, pd.Index)):
        return labels.to_numpy()
    return np.asarray(labels)


def encode_labels(labels: Any, device: torch.device | str) -> EncodedLabels:
    """Return the ordered class list and the code for each label."""
    arr = _label_array(labels)
    if arr.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if arr.shape[0] == 0:
        raise ValueError("labels must not be empty")
    device = torch.device(device)
    kind = arr.dtype.kind
    rows = arr.shape[0]
    if kind == "b":
        idx: np.ndarray = arr.view(np.uint8)
        present = np.bincount(idx, minlength=2) > 0
        used = np.flatnonzero(present)
        classes = _BOOL_DOMAIN[used]
        lut = np.full(2, _MISSING, dtype=np.int32)
        lut[used] = np.arange(used.shape[0], dtype=np.int32)
        codes = lut.take(idx)
    elif kind in "iu" and int(arr.max()) - int(arr.min()) + 1 <= max(4096, 2 * rows):
        lo = arr.min()
        span = int(arr.max()) - int(lo) + 1
        idx = arr - lo if kind == "u" else arr.astype(np.int64, copy=False) - np.int64(lo)
        present = np.bincount(idx, minlength=span) > 0
        used = np.flatnonzero(present)
        classes = (used + int(lo)).astype(arr.dtype) if kind == "i" else (
            used.astype(arr.dtype) + lo)
        lut = np.full(span, _MISSING, dtype=np.int32)
        lut[used] = np.arange(used.shape[0], dtype=np.int32)
        codes = lut.take(idx)
    else:
        if kind in "US":
            first, uniques = pd.factorize(arr.astype(object))
            uniques = np.asarray(uniques, dtype=object)
        else:
            first, uniques = pd.factorize(arr)
            uniques = np.asarray(uniques)
        order = np.argsort(uniques, kind="stable")
        classes = uniques[order]
        if kind in "US":
            classes = classes.astype(arr.dtype)
        rank = np.empty(order.shape[0], dtype=np.int32)
        rank[order] = np.arange(order.shape[0], dtype=np.int32)
        codes = rank.take(first)
    host = torch.from_numpy(np.ascontiguousarray(codes, dtype=np.int32))
    return EncodedLabels(classes, host.to(device))


def check_code_range(codes: torch.Tensor, sizes: Sequence[int]) -> None:
    """Reject codes outside the fitted category lists."""
    block = codes if isinstance(codes, torch.Tensor) else torch.as_tensor(np.asarray(codes))
    limits = np.asarray([int(s) for s in sizes], dtype=np.int64)
    if block.ndim == 1:
        block = block.reshape(-1, 1)
    if block.ndim != 2 or block.shape[1] != limits.shape[0]:
        raise ValueError(
            f"code block of shape {tuple(block.shape)} does not match {limits.shape[0]} list sizes"
        )
    if block.numel() == 0:
        return
    largest = block.amax(dim=0).cpu().numpy().astype(np.int64)
    bad = np.flatnonzero(largest >= limits)
    if bad.size:
        j = int(bad[0])
        raise ValueError(
            f"code {int(largest[j])} in categorical column {j} is out of range "
            f"for a list of {int(limits[j])} values"
        )


def _lists_differ(given: np.ndarray, fitted: np.ndarray) -> bool:
    if _is_text(given) != _is_text(fitted):
        return True
    if given.shape[0] != fitted.shape[0]:
        return True
    if given.shape[0] == 0:
        return False
    if _is_text(given):
        return bool(np.any(given != fitted))
    ct = _numeric_common_type(given.dtype, fitted.dtype)
    return not bool(np.array_equal(given.astype(ct, copy=False), fitted.astype(ct, copy=False)))


def check_category_lists(lists: Sequence[np.ndarray] | CategoryState, state: CategoryState) -> None:
    """Reject category lists that differ from the fitted lists."""
    given = lists.lists if isinstance(lists, CategoryState) else [_list_array(v) for v in lists]
    if len(given) != len(state.lists):
        raise ValueError(
            f"{len(given)} category lists given but {len(state.lists)} were fitted"
        )
    for j, (mine, fitted) in enumerate(zip(given, state.lists)):
        if mine.ndim != 1 or _lists_differ(mine, fitted):
            raise ValueError(f"category list of column {j} differs from the fitted list")
