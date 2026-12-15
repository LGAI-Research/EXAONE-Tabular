"""Estimate memory requirements for each step of an inference request."""

from __future__ import annotations

from collections.abc import Callable

from exaonetabular._inference.common import StageDims, WeightSet
from exaonetabular._inference.planning.budget import MemoryBudget, Requirement
from exaonetabular._inference.planning.intsearch import code_word_count

__all__ = [
    "PeakProvider",
    "StageProvider",
    "code_words",
    "code_table_requirement",
    "decode_requirement",
    "guard_model_load",
    "guard_pipeline_fit",
    "host_cache_requirement",
    "model_load_requirement",
    "model_requirement",
    "output_requirement",
    "pass_inputs_requirement",
    "pipeline_fit_requirement",
    "query_transform_requirement",
    "replay_requirement",
]

StageProvider = Callable[[int, int, int, int, bool], Requirement]
PeakProvider = Callable[[int, int, int, int], int]

STAGE_MODEL_LOAD: str = "model load"
STAGE_PIPELINE_FIT: str = "pipeline fit"

_OTHER_64MIB = 67108864
_OTHER_32MIB = 33554432
_RANK_CAP = 8192
_CANDIDATE_CLASS_LIMIT = 200
_MIN_CLASS = 4096


def model_load_requirement(weight_bytes: int) -> Requirement:
    """Estimate the device memory required to load model weights."""
    if weight_bytes < 0:
        raise ValueError(f"weight bytes must be >= 0, got {weight_bytes!r}")
    x = 4 * weight_bytes
    return Requirement(x + (x + 7) // 8, _OTHER_64MIB)


def pipeline_fit_requirement(n: int, w: int, members: int) -> Requirement:
    """Estimate the memory required to fit ensemble preprocessing."""
    if n < 0 or w < 0 or members < 0:
        raise ValueError(f"pipeline-fit sizes must be >= 0, got n={n!r}, w={w!r}, E={members!r}")
    # Only the rank tables use a capped row count.
    x = members * (320 * n * (w if w > 1 else 1) + 128 * (n if n < _RANK_CAP else _RANK_CAP) * w + 64 * n)
    return Requirement(x + (x + 7) // 8, _OTHER_64MIB)


def query_transform_requirement(n: int, w: int, members: int) -> Requirement:
    """Estimate the memory required to transform the query rows."""
    return Requirement(64 * n * (w if w > 1 else 1) * (members + 4), _OTHER_64MIB)


def code_words(classes: int, capacity: int) -> int:
    """Return the number of code words needed to represent the classes."""
    return code_word_count(classes, capacity)


def code_table_requirement(
    classes: int,
    capacity: int,
    members: int,
    s: int,
) -> Requirement:
    """Estimate the memory used for label code tables and context labels."""
    if classes <= capacity:
        return Requirement(8 * members * s, 0)
    k = code_word_count(classes, capacity)
    retained = 8 * members * (k * classes + s)
    if classes <= _CANDIDATE_CLASS_LIMIT:
        return Requirement(1600 * classes * (k + classes) + retained, _OTHER_32MIB)
    return Requirement(32 * k * classes + retained, _OTHER_32MIB)


def decode_requirement(n: int, K: int, classes: int, n_full: int = 0) -> Requirement:  # noqa: N803
    """Estimate the memory used to decode class scores."""
    return Requirement(4 * (n * K * (20 + 3 * classes) + n_full * classes), 0)


def output_requirement(n: int, channels: int, members: int) -> Requirement:
    """Estimate the memory used to combine ensemble predictions."""
    return Requirement(24 * n * channels * members, 0)


def pass_inputs_requirement(s: int, q: int, f: int, b: int) -> Requirement:
    """Estimate the memory required for one batch of model inputs."""
    return Requirement(b * (4 * (s + q) * f + 16 * s + f), 0)


def model_requirement(
    s: int,
    q: int,
    f: int,
    b: int,
    capture: bool,
    *,
    stage: StageProvider,
) -> Requirement:
    """Estimate the peak device memory for the model and its input batch."""
    st = stage(s, q, f, b, capture)
    return Requirement(st.allocator + b * (4 * (s + q) * f + 16 * s + f), st.other)


class _Geometry:
    """Model dimensions used to size cache storage and replay buffers."""

    __slots__ = (
        "c",
        "col_products",
        "col_sum",
        "col_max",
        "ctx_max",
        "ctx_sum",
        "ctx_widths",
        "d",
        "d_x",
        "g",
        "h_col",
        "h_row",
        "m_1",
        "peak_layers",
        "r",
    )

    def __init__(self, dims: StageDims) -> None:
        self.g = dims.group_size
        self.d = dims.embed_width
        self.d_x = dims.row_width
        self.c = dims.column_extra
        self.r = dims.row_tokens
        self.h_col = dims.spread_heads
        self.h_row = dims.row_heads
        columns = dims.column_layers
        blocks = dims.context_blocks
        self.m_1 = columns[0][0] if columns else 0
        # Group column layers by the number of key or value elements per feature.
        products: dict[int, int] = {}
        for m, v in columns:
            mv = m * v
            products[mv] = products.get(mv, 0) + 1
        self.col_products = tuple(products.items())
        self.col_sum = sum(mv * n for mv, n in self.col_products)
        self.col_max = max(products) if products else None
        # Count context layers by key and value width and keep the first index of each distinct block.
        widths: dict[int, int] = {}
        first_of: dict[object, int] = {}
        for j, block in enumerate(blocks):
            x = block.V
            widths[x] = widths.get(x, 0) + 1
            if block not in first_of:
                first_of[block] = j
        self.ctx_widths = tuple(widths.items())
        self.ctx_sum = sum(x * n for x, n in self.ctx_widths)
        self.ctx_max = max(widths) if widths else None
        self.peak_layers = tuple(first_of.values())


_GEOMETRY: dict[int, tuple[StageDims, _Geometry]] = {}
_GEOMETRY_LIMIT = 64


def _geometry(dims: StageDims) -> _Geometry:
    entry = _GEOMETRY.get(id(dims))
    if entry is not None and entry[0] is dims:
        return entry[1]
    geo = _Geometry(dims)
    if len(_GEOMETRY) >= _GEOMETRY_LIMIT:
        _GEOMETRY.clear()
    # The entry keeps ``dims`` alive, so its id cannot be reused while cached.
    _GEOMETRY[id(dims)] = (dims, geo)
    return geo


def _kappa(x: int) -> int:
    """Round up to a power of two with a minimum allocation of 4096 bytes."""
    if x <= _MIN_CLASS:
        return _MIN_CLASS
    return 1 << (x - 1).bit_length()


def host_cache_requirement(
    s: int,
    members: int,
    width: int,
    code_words: int,
    dims: StageDims,
    element_size: int,
) -> tuple[int, int]:
    """Return stored and total required host bytes for all member and code-word pairs."""
    if not members:
        return (0, 0)
    geo = _geometry(dims)
    u = element_size
    g = geo.g
    ms = s if s < _RANK_CAP else _RANK_CAP
    du = geo.d * u
    rank_per_f = 12 * g * ms
    col_products = geo.col_products

    # The size of the context keys and values is independent of the feature count.
    su = s * u
    ctx_stored = 2 * su * geo.ctx_sum
    ctx_pinned = 0
    for x, n in geo.ctx_widths:
        ctx_pinned += n * _kappa(su * x)
    ctx_pinned *= 2
    # Each column stores a categorical flag, cell statistics, keys, values and a scale.
    per_f = 1 + 4 * g + rank_per_f + 2 * u * geo.col_sum + du

    f = width
    units = members * code_words
    p = _kappa(f) + _kappa(4 * f * g) + _kappa(rank_per_f * f) + _kappa(f * du)
    p += 2 * sum(n * _kappa(f * u * mv) for mv, n in col_products)
    stored = units * (per_f * f + ctx_stored)
    pinned = units * (p + ctx_pinned)

    biggest = max(f, 4 * f * g, rank_per_f * f, f * du)
    if geo.col_max is not None:
        biggest = max(biggest, f * geo.col_max * u)
    if geo.ctx_max is not None:
        biggest = max(biggest, su * geo.ctx_max)
    top2 = 2 * _kappa(biggest)
    return (stored, pinned + (stored if stored > top2 else top2))


def _peak(peak: PeakProvider, layers: tuple[int, ...], b: int, t: int, s: int) -> int:
    best = 0
    for j in layers:
        value = peak(j, b, t, s)
        if value > best:
            best = value
    return best


def replay_requirement(
    *,
    q: int,
    e: int,
    t: int,
    n_total: int,
    s: int,
    f: int,
    w: int,
    members: int,
    classes: int,
    code_words: int,
    dims: StageDims,
    peak: PeakProvider,
    buffer_bytes: int,
    regression: bool = False,
) -> tuple[int, Requirement]:
    """Return host and device memory requirements for replaying a query chunk."""
    geo = _geometry(dims)
    E = members  # noqa: N806
    C = classes  # noqa: N806

    host = 0 if regression else 4 * n_total * E * (f + 2 * C + 10 * code_words)

    qa = 64 * q * (w if w > 1 else 1) * (E + 4)
    dec = 4 * q * (code_words * (20 + 3 * C) + C) if code_words > 1 else 0
    out = 0 if regression else 24 * q * C * E
    head = qa
    if dec > head:
        head = dec
    if out > head:
        head = out
    inputs = 12 * e * q * f

    d_x = geo.d_x
    pk = _peak(peak, geo.peak_layers, e, t, s)
    g = geo.g
    d = geo.d
    c = geo.c
    r = geo.r
    qc = q + c
    fr = f + r
    res = 4 * e * qc * fr * d
    lay = max(
        e * (1024 * g + 40 * d),
        192 * e * g * s,
        128 * (qc + geo.m_1) * d + 12 * qc * geo.m_1 * geo.h_col,
        256 * fr * d + 12 * fr * fr * geo.h_row,
        e * q * (32 * r * d + 16 * d_x),
    )
    a1 = res + lay
    a2 = e * q * (8 * d_x + 4 * C) + pk
    return (host, Requirement(buffer_bytes + max(head, inputs + max(a1, a2)), _OTHER_64MIB))


def guard_model_load(budget: MemoryBudget | None, weights: WeightSet) -> None:
    """Check that the model weights fit a supplied budget."""
    if budget is None:
        return
    seen: set[int] = set()
    total = 0
    for tensor in weights.tensors.values():
        key = id(tensor)
        if key in seen:
            continue
        seen.add(key)
        total += tensor.numel() * tensor.element_size()
    budget.guard(model_load_requirement(total), STAGE_MODEL_LOAD)


def guard_pipeline_fit(
    budget: MemoryBudget | None,
    n: int,
    w: int,
    members: int,
) -> None:
    """Check that preprocessing can be fitted within the supplied budget."""
    if budget is None:
        return
    budget.for_execution().guard(pipeline_fit_requirement(n, w, members), STAGE_PIPELINE_FIT)
