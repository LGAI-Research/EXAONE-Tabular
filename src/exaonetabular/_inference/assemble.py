"""Aggregate classification and regression predictions across ensemble members.

The fitted model orders its classes by sorted label. For member ``m``,
``L_m[j]`` gives the output column for score column ``j`` in that member.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import ExitStack

import numpy as np
import torch

from exaonetabular._inference.data.regression import QUANTILES, TargetTransform

__all__ = ["assemble", "assemble_regression"]

# Allow for allocator rounding before switching to incremental accumulation.
_INDEX_SLACK_BYTES = 32768


def _member_tensors(
    scores: Sequence[torch.Tensor] | torch.Tensor,
) -> tuple[list[torch.Tensor] | None, torch.Tensor | None]:
    """Return ``(list_of_members, None)`` or ``(None, stacked)`` after shape checks."""
    if isinstance(scores, torch.Tensor):
        if scores.dim() != 3:
            raise ValueError(f"stacked member scores must have shape (M, R, K); got {tuple(scores.shape)}")
        if scores.shape[0] < 1:
            raise ValueError("at least one ensemble member is required")
        return None, scores
    if isinstance(scores, (str, bytes)) or not isinstance(scores, Sequence):
        raise ValueError("member scores must be a sequence of tensors or one stacked tensor")
    members = list(scores)
    if not members:
        raise ValueError("at least one ensemble member is required")
    first = members[0]
    for m, s in enumerate(members):
        if not isinstance(s, torch.Tensor):
            raise ValueError(f"member {m}: scores must be a torch.Tensor, got {type(s).__name__}")
        if s.dim() != 2:
            raise ValueError(f"member {m}: scores must have shape (R, K); got {tuple(s.shape)}")
        if s.shape != first.shape:
            raise ValueError(
                f"member {m}: score shape {tuple(s.shape)} differs from member 0 {tuple(first.shape)}"
            )
        if s.device != first.device:
            raise ValueError(f"member {m}: scores on {s.device}, member 0 on {first.device}")
    return members, None


def _label_orders(member_orders: Sequence[Sequence[int]] | torch.Tensor | np.ndarray) -> np.ndarray:
    """Member label orders as a host ``int64`` array of shape ``(M, K)``."""
    if isinstance(member_orders, torch.Tensor):
        arr = member_orders.detach().cpu().numpy()
    elif isinstance(member_orders, np.ndarray):
        arr = member_orders
    else:
        if isinstance(member_orders, (str, bytes)) or not isinstance(member_orders, Sequence):
            raise ValueError("member label orders must be a sequence of integer sequences")
        rows = [r.detach().cpu().numpy() if isinstance(r, torch.Tensor) else r for r in member_orders]
        try:
            arr = np.asarray(rows)
        except ValueError as exc:  # ragged rows
            raise ValueError("member label orders must all have the same length") from exc
    if arr.dtype == np.bool_ or arr.dtype.kind not in "iu":
        if arr.size == 0 and arr.ndim == 2:
            arr = arr.astype(np.int64)
        else:
            raise ValueError(f"member label orders must hold integer label positions, got dtype {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"member label orders must form an (M, K) table; got shape {arr.shape}")
    return arr.astype(np.int64, copy=False)


def _check_labels(orders: np.ndarray, classes: int) -> None:
    ranked = np.sort(orders, axis=1)
    differs = np.flatnonzero((ranked != ranked[:1]).any(axis=1))
    if differs.size:
        m = int(differs[0])
        raise ValueError(f"member {m} carries a different set of class labels than member 0")
    if not np.array_equal(ranked[0], np.arange(classes, dtype=np.int64)):
        missing = np.setdiff1d(np.arange(classes, dtype=np.int64), ranked[0])
        if missing.size:
            raise ValueError(f"output label position {int(missing[0])} does not occur among the members' labels")
        raise ValueError(
            f"member label orders must be permutations of the label positions 0..{classes - 1}"
        )


def _as_float32(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32:
        return t
    if not t.is_floating_point():
        raise ValueError(f"member scores must be floating point, got {t.dtype}")
    return t.float()


def _combine(
    members: list[torch.Tensor] | None,
    stacked: torch.Tensor | None,
    inverse: np.ndarray,
    rows: int,
    classes: int,
) -> torch.Tensor:
    """Mean aligned score ``Z`` (float32, ``(R, K)``) on the device."""
    if stacked is not None:
        stacked = _as_float32(stacked)
        device = stacked.device
        count = stacked.shape[0]
    else:
        assert members is not None
        members = [_as_float32(s) for s in members]
        device = members[0].device
        count = len(members)

    shared = bool((inverse == inverse[:1]).all())
    if shared:
        order = inverse[0]
        identity = bool((order == np.arange(classes)).all())
        if count == 1:
            z = stacked[0] if stacked is not None else members[0]  # type: ignore[index]
        elif stacked is not None:
            z = stacked.mean(0)
        else:
            block = torch.stack(members, 0)  # type: ignore[arg-type]
            z = block.mean(0)
            del block
        if not identity:
            index = torch.from_numpy(order.astype(np.int32)).to(device)
            z = z.index_select(1, index)
        return z

    index_bytes = 8 * count * classes
    if index_bytes <= 4 * rows * classes + _INDEX_SLACK_BYTES:
        # Gathered: one stacked copy, one aligned copy, mean over members.
        gather_index = torch.from_numpy(inverse).to(device).view(count, 1, classes)
        block = stacked if stacked is not None else torch.stack(members, 0)  # type: ignore[arg-type]
        aligned = torch.gather(block, 2, gather_index.expand(count, rows, classes))
        del block, gather_index
        z = aligned.mean(0)
        del aligned
        return z

    # Accumulated: few rows, many classes.
    index = torch.from_numpy(inverse.astype(np.int32)).to(device)
    source = stacked.unbind(0) if stacked is not None else members
    z = source[0].index_select(1, index[0])  # type: ignore[index]
    for m in range(1, count):
        z.add_(source[m].index_select(1, index[m]))  # type: ignore[index]
    z.mul_(1.0 / count)
    return z


def assemble(
    scores: Sequence[torch.Tensor] | torch.Tensor,
    member_orders: Sequence[Sequence[int]] | torch.Tensor | np.ndarray,
    classes: int,
    first_row: int = 0,
) -> np.ndarray:
    """Return C-contiguous float32 probabilities with shape ``(R, K)``."""
    if type(classes) is bool or not isinstance(classes, (int, np.integer)) or classes < 1:
        raise ValueError(f"classes must be an integer >= 1, got {classes!r}")
    if type(first_row) is bool or not isinstance(first_row, (int, np.integer)) or first_row < 0:
        raise ValueError(f"first_row must be an integer >= 0, got {first_row!r}")
    classes = int(classes)
    first_row = int(first_row)

    members, stacked = _member_tensors(scores)
    count = stacked.shape[0] if stacked is not None else len(members)  # type: ignore[arg-type]
    shape = (
        tuple(stacked.shape[1:])
        if stacked is not None
        else tuple(members[0].shape)  # type: ignore[index]
    )

    orders = _label_orders(member_orders)
    if orders.shape[0] != count:
        raise ValueError(f"{orders.shape[0]} member label orders for {count} members")
    if orders.shape[1] != classes:
        raise ValueError(f"member label orders have {orders.shape[1]} labels, the model has {classes}")
    _check_labels(orders, classes)

    rows, width = int(shape[0]), int(shape[1])
    if width != classes:
        raise ValueError(f"member scores have {width} columns, the model has {classes} class labels")
    if rows == 0:
        return np.empty((0, classes), dtype=np.float32)

    inverse = np.argsort(orders, axis=1, kind="stable")

    device_type = (
        stacked.device.type
        if stacked is not None
        else members[0].device.type  # type: ignore[index]
    )
    with ExitStack() as scope:
        if torch.is_grad_enabled():
            scope.enter_context(torch.no_grad())
        if _autocast_active(device_type):
            scope.enter_context(torch.autocast(device_type=device_type, enabled=False))
        z = _combine(members, stacked, inverse, rows, classes)
        size = rows * classes
        # One device buffer holds the probabilities followed by one check
        # value, so that a single transfer brings both to host memory.
        staging = torch.empty(size + 1, dtype=torch.float32, device=z.device)
        probabilities = staging[:size].view(rows, classes)
        torch.softmax(z, 1, out=probabilities)
        del z
        # the result.  A softmax row is either inside [0, 1] or holds NaN;
        # the sum propagates NaN (and any infinity) and is otherwise at most
        # ``R``, so it is finite exactly when every probability is.
        torch.sum(probabilities, dim=(0, 1), out=staging[size])
        del probabilities
        # Single bulk transfer; synchronises with the device.
        host = staging.cpu().numpy()
        del staging

    check = float(host[size])
    result = host[:size].reshape(rows, classes)
    if not math.isfinite(check):
        raise FloatingPointError(
            f"non-finite class probabilities in request rows [{first_row}, {first_row + rows}) "
            f"(rows {first_row} to {first_row + rows}, end exclusive)"
        )
    return result


def _autocast_active(device_type: str) -> bool:
    try:
        return bool(torch.is_autocast_enabled(device_type))
    except TypeError:  # older signature without a device argument
        if device_type == "cuda":
            return bool(torch.is_autocast_enabled())
        return False


# Size of one float64 quantile tile before sorting.
_REGRESSION_TILE_BYTES = 8 << 20


def _regression_tile_rows(members: int) -> int:
    return max(1, _REGRESSION_TILE_BYTES // (8 * members * QUANTILES))


def regression_assembly_workspace(rows: int, members: int) -> int:
    """Host workspace for inversion, sorting and the finite-value check."""
    tile_rows = min(rows, _regression_tile_rows(members))
    return tile_rows * QUANTILES * (9 * members + 8)


def assemble_regression(
    scores: torch.Tensor,
    transforms: Sequence[TargetTransform],
    first_row: int = 0,
) -> np.ndarray:
    """Return the mean quantile of the member-trimmed distribution for each row."""
    members, rows, channels = scores.shape
    if not members or len(transforms) != members or channels != QUANTILES:
        raise ValueError(f"invalid regression score shape {tuple(scores.shape)}")
    host = scores.detach().cpu().numpy()
    result = np.empty(rows, dtype=np.float64)
    tail = members // 5
    tile_rows = _regression_tile_rows(members)
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        # The member axis is contiguous so its quantile-wise sort is in place.
        tile = host[:, start:stop].transpose(1, 2, 0).astype(np.float64, order="C")
        for member, transform in enumerate(transforms):
            values = tile[:, :, member]
            transform.invert(values)
            values.sort(axis=1)
        if not np.isfinite(tile).all():
            raise FloatingPointError(
                f"non-finite regression quantiles in request rows [{first_row + start}, {first_row + stop})"
            )
        if tail:
            tile.sort(axis=2)
        kept = tile[:, :, tail : members - tail]
        # Scale before summing to avoid overflow when large finite quantiles agree.
        kept /= (members - 2 * tail) * channels
        result[start:stop] = kept.sum(axis=(1, 2))
    return result
