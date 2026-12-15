"""Compare one full-pool fit to forced column and member partitions at the same S and E."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

from exaonetabular._inference.data import _pipeline_ops, pipeline, regression, sampling, table
from exaonetabular._inference.planning.budget import MemoryBudget, Reading, ResourceError
from exaonetabular._inference.planning.preprocessing import plan_preprocessing
from exaonetabular._inference.planning.request_req import pipeline_fit_requirement


def _budget(cap):
    return MemoryBudget(cap, lambda: Reading(128 << 30, 0, 0), margin=0)


def test_member_batches_first_then_full_pool_column_batches():
    rows, columns, categorical, members = 200_000, 500, 75, 16
    one = pipeline_fit_requirement(rows, columns, 1).allocator
    args = rows, columns, categorical, members
    assert plan_preprocessing(_budget(3 * one), *args) == (575, 3)
    split = plan_preprocessing(_budget(one // 2), *args)
    assert split.members_per_batch == 1
    assert 0 < split.columns_per_batch < columns
    with pytest.raises(ResourceError, match="pipeline fit"):
        plan_preprocessing(_budget(1), *args)


def test_fit_rechecks_live_budget_for_the_planned_batch():
    need = pipeline_fit_requirement(100, 8, 8)
    live = Mock(return_value=Reading(need.total - 1, 0, 0))
    frozen = MemoryBudget(2 << 30, live, read_allocator=lambda: Reading(0, 0, 0)).freeze(
        Reading(2 << 30, 0, 0)
    )
    with pytest.raises(ResourceError, match="pipeline fit"):
        plan_preprocessing(frozen, 100, 8, 3, 8)
    live.assert_called_once()


def test_column_partition_cannot_shrink_the_full_width_reductions():
    n, width = 25_290, 598
    # A single column sort fits, but the full option stack and sigma workspace do not.
    with pytest.raises(ResourceError, match="pipeline fit"):
        plan_preprocessing(_budget(64 * n * width), n, width, 0, 16)
    split = plan_preprocessing(_budget(128 * n * width), n, width, 0, 16)
    assert 0 < split.columns_per_batch < width
    assert split.members_per_batch == 1


def test_odd_column_batches_preserve_reduction_shapes(monkeypatch):
    # A batch of 37 shifts the alignment of temporary rows on alternating batches.
    # The shortened last batch also changes CUDA's reduction launch configuration.
    n, width = 2050, 80
    frame = pd.DataFrame(np.random.default_rng(392).normal(size=(n, width)))
    frame.iloc[::31, ::7] = np.nan
    encoded = table.encode_fit(frame, np.zeros(width, dtype=bool), "cpu")
    target = table.encode_labels(np.arange(n) % 13, "cpu")

    def fit(columns):
        pipe = pipeline.PreprocessingPipeline()
        views = pipe.fit(
            encoded, target, members=4, generator=torch.Generator().manual_seed(17),
            columns_per_batch=columns, members_per_batch=3,
        )
        return pipe.state_dict(), views

    baseline, expected = fit(width)
    calls = {}

    def trace(name):
        original = getattr(_pipeline_ops, name)
        calls[name] = []

        def record(x, *args, **kwargs):
            calls[name].append(tuple(x.shape))
            return original(x, *args, **kwargs)

        monkeypatch.setattr(_pipeline_ops, name, record)

    batched = ("sorted_with_sentinel", "rank_fit", "rank_apply", "robust_apply", "power_apply")
    for name in (*batched, "standardize_fit", "power_fit", "sigma_fit", "sigma_apply_"):
        trace(name)
    state, actual = fit(37)
    assert calls["standardize_fit"] == calls["power_fit"] == [(width, n)]
    assert calls["sigma_fit"] == [(4, width, n)]
    for name in batched:
        assert calls[name] == [(37, n), (37, n), (6, n)]
    assert calls["sigma_apply_"] == [(4, 37, n), (4, 37, n), (4, 6, n)]
    for key in ("std", "power", "robust", "rank", "sigma"):
        for a, b in zip(baseline[key], state[key], strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    for a, b in zip(expected, actual, strict=True):
        torch.testing.assert_close(a.features, b.features, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("continuous", [False, True])
@pytest.mark.parametrize("partition_columns", [False, True])
def test_full_pool_statistics_draws_and_queries(monkeypatch, continuous, partition_columns):
    # The large pool crosses both the rank knot limit and a power search schedule boundary.
    n = 8209 if partition_columns else 271
    i = np.arange(n)
    frame = pd.DataFrame({
        0: i,
        1: np.where(i % 13, np.sin(i), np.nan),
        2: np.where(i % 7, i % 67, np.nan),
        3: np.ones(n),
        4: np.where(i % 4, "red", "blue"),
        5: i % 9,
        6: np.nan,
        7: i ** 2,
    })
    flags = np.array([False, False, True, False, True, False, False, False])
    encoded = table.encode_fit(frame, flags, "cpu")
    query = frame.iloc[:23].copy()
    query.iloc[0, 4] = "unknown"
    test = table.encode_query(query, flags, encoded.categories, "cpu")
    e, seed = 8, 912
    s = n // 2 + 1 if partition_columns else n
    if continuous:
        _, target = regression.standardize_pool(i ** 2, torch.device("cpu"))
        selected = sampling.select_regression_rows(n, s, e, seed)
    else:
        target = table.encode_labels(i % 13, "cpu")
        selected = sampling.select_context_rows(i % 13, s, e, seed)
    cap = 5

    def fit(**kwargs):
        generator = torch.Generator().manual_seed(seed)
        if continuous:
            regression.draw_signs(e, torch.device("cpu"), generator)
        pipe = pipeline.PreprocessingPipeline()
        views = pipe.fit(
            encoded, target, members=e, generator=generator, cap=cap,
            row_positions=selected.member_positions, **kwargs,
        )
        return pipe, views, generator.get_state()

    whole, expected, rng = fit()
    assert whole.width == 7  # two constant columns removed and one count column added
    assert pipeline.ColumnOrigin(2, pipeline.ColumnRole.COUNT) in whole.layout
    pool = pipeline.prepare_pool(encoded, target, cap=cap)
    assert pool.member_width == cap
    gather = Mock(wraps=pipeline._members_from_stack)
    monkeypatch.setattr(pipeline, "_members_from_stack", gather)
    split, actual, after = fit(
        prepared=pool, columns_per_batch=2 if partition_columns else None, members_per_batch=3
    )
    assert [call.kwargs for call in gather.call_args_list] == [
        {"first": 0, "stop": 3}, {"first": 3, "stop": 6}, {"first": 6, "stop": 8}
    ]
    assert torch.equal(rng, after)
    assert whole.layout == split.layout
    baseline, state = whole.state_dict(), split.state_dict()
    for key in ("num_keep", "count_cols", "count_offsets", "count_table", "code_keep", "gather_index", "gather_sign"):
        assert torch.equal(baseline[key], state[key])
    for key, value in baseline["decisions"].items():
        assert torch.equal(value, state["decisions"][key])
    for key in ("std", "power", "robust", "rank", "sigma"):
        for a, b in zip(baseline[key], state[key], strict=True):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10, equal_nan=True)
    tolerance = 1e-7 if partition_columns else 0
    for left, right in zip(expected, actual, strict=True):
        assert left.features.shape == right.features.shape == (s, cap)
        torch.testing.assert_close(left.features, right.features, rtol=0, atol=tolerance, equal_nan=True)
        assert torch.equal(left.labels, right.labels)
        np.testing.assert_array_equal(left.classes, right.classes)
        assert torch.equal(left.categorical, right.categorical)
        assert left.origins == right.origins and left.option == right.option
    restored = pipeline.PreprocessingPipeline.from_state(state, "cpu")
    reference = torch.stack(whole.transform(test))
    for pipe in (split, restored):
        torch.testing.assert_close(
            torch.stack(pipe.transform(test)), reference, rtol=0, atol=tolerance, equal_nan=True
        )
