"""Fit-time ensemble choice and reuse of the selected context."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch

from exaonetabular._inference.common import Guard, ReuseMode
from exaonetabular._inference.planning import budget, plan, request_req


@pytest.mark.parametrize(
    "cap,limit,expected,probes",
    [
        (64, 64, 64, [64]),
        (32, 64, 32, [32]),
        (64, 63, 32, [64, 32]),
        (32, 31, 16, [32, 16]),
        (64, 8, 8, [64, 32, 16, 8]),
        (32, 7, 8, [32, 16, 8]),
        (24, 20, 16, [24, 16]),
        (3, 1, 3, [3]),
    ],
)
def test_cache_search_reads_free_memory_once(cap, limit, expected, probes):
    free = Mock(return_value=limit * 5)
    cache = Mock(side_effect=lambda s, m, w, k: (m, 4 * m))
    decision = plan.decide_reuse_mode(
        keep_context=True, adaptive_ensemble=True, context_size=500, members=cap, width=17, code_words=8,
        providers=SimpleNamespace(host_free=free, host_cache=cache),
    )
    free.assert_called_once_with()
    assert cache.call_args_list == [call(500, m, 17, 8) for m in probes]
    assert decision.members == expected
    assert decision.mode is (ReuseMode.KEPT if expected <= limit else ReuseMode.PER_REQUEST)
    assert decision.required_host_bytes == 4 * expected
    assert decision.payload_upper_bound == expected
    assert decision.host_free == limit * 5


@pytest.mark.parametrize("regression,words", [(False, 8), (True, 1)])
def test_adaptive_and_fixed_draw_the_same_members_and_restore(monkeypatch, predictor, regression, words):
    # Exercise both the pool and the member draws on a small CPU case.
    size = 20
    monkeypatch.setattr(plan, "CONTEXT_SIZE_LIMIT", size)
    x = np.arange(61, dtype=np.float64)
    features = np.column_stack((x, x**2, np.ones_like(x)))
    labels = x if regression else x.astype(int) % 11
    flags = [False] * 3
    adaptive = predictor(regression, True, members=64)
    fixed = predictor(regression, True, members=16, adaptive_ensemble=False)
    dims = adaptive.bundle.dims
    # Column three is constant and must not contribute to the cache estimate.
    _, required = request_req.host_cache_requirement(size, 16, 2, words, dims, dims.context_element_size)
    free = (required * 5 + 3) // 4
    monkeypatch.setattr(budget, "host_free_bytes", lambda: free)
    adaptive.fit(features, labels, flags)
    fixed.fit(features, labels, flags)
    assert adaptive.config.members == 64
    assert adaptive.members == fixed.members == 16
    assert adaptive.context_size == fixed.context_size == size
    assert adaptive.record_count == 16 * words
    assert adaptive.fit_summary["host_cache_requirement"] == required
    assert adaptive.fit_summary["host_free"] == free
    assert adaptive.fit_summary["reuse_mode"] == ReuseMode.KEPT.value
    assert adaptive.fit_summary["width"] == 2
    assert adaptive.fit_summary["code_words"] == words
    state = adaptive.export_state()
    reference = fixed.export_state()
    assert state["digests"] == reference["digests"]
    assert torch.equal(state["generator_state"], reference["generator_state"])
    assert state.get("target_transforms") == reference.get("target_transforms")
    for got, want in zip(state["views"], reference["views"], strict=True):
        assert torch.equal(got["features"], want["features"])
        assert torch.equal(got["labels"], want["labels"])
    if not regression:
        for got, want in zip(state["code_tables"], reference["code_tables"], strict=True):
            assert torch.equal(got, want)

    query = features[:7]
    expected = fixed.predict(query)
    np.testing.assert_array_equal(adaptive.predict(query), expected)
    # Neither increased RAM nor the original upper bound may change a saved ensemble.
    monkeypatch.setattr(budget, "host_free_bytes", lambda: 128 << 30)
    monkeypatch.setattr(plan, "decide_reuse_mode", Mock(side_effect=AssertionError("reselected ensemble")))
    restored = predictor(regression, True, members=64).import_state(state)
    assert restored.members == 16
    assert restored.record_count == 16 * words
    assert restored.fit_summary == adaptive.fit_summary
    np.testing.assert_array_equal(restored.predict(query), expected)
    assert all(action == "replay" for action, *_ in restored._runner.calls)


@pytest.mark.parametrize(
    "keep,adaptive,expected", [(False, True, 16), (False, False, 16), (True, False, 16), (True, True, 8)]
)
def test_per_request_preserves_selected_layout(monkeypatch, predictor, features, keep, adaptive, expected):
    def make():
        return predictor(keep_context=keep, members=16, adaptive_ensemble=adaptive)

    original = make()
    dims = original.bundle.dims
    _, need = request_req.host_cache_requirement(len(features), 8, 2, 1, dims, dims.context_element_size)
    monkeypatch.setattr(budget, "host_free_bytes", lambda: (5 * need - 1) // 4)
    original.fit(features, np.arange(len(features)) % 2, [False] * 3)
    assert original.fit_summary["members"] == expected
    assert original.fit_summary["reuse_mode"] == ReuseMode.PER_REQUEST.value
    assert original.record_count == 0
    state = original.export_state()
    monkeypatch.setattr(budget, "host_free_bytes", lambda: 128 << 30)
    restored = make().import_state(state)
    assert restored.members == expected
    assert restored.record_count == 0
    np.testing.assert_array_equal(restored.predict(features), original.predict(features))
    assert all(action == "direct" for action, *_ in restored._runner.calls)
    restored.reset()
    assert restored.members == 16


def test_restore_requires_valid_member_count(predictor, features):
    fixed = predictor(members=16, adaptive_ensemble=False)
    fixed.fit(features, np.arange(len(features)) % 2, [False] * 3)
    state = fixed.export_state()
    with pytest.raises(ValueError, match="members"):
        predictor(keep_context=True, members=8).import_state(state)
    with pytest.raises(ValueError, match="members"):
        predictor(keep_context=True, members=32, adaptive_ensemble=False).import_state(state)
    del state["fit_summary"]["members"]
    with pytest.raises(ValueError, match="members"):
        predictor(members=16).import_state(state)


def test_context_size_is_fixed_and_infeasible_layout_fails(monkeypatch, predictor, features):
    assert plan.plan_context_size(rows=50_123, classes=3) == 50_123
    assert plan.plan_context_size(rows=225_000, classes=0) == 100_000
    with pytest.raises(budget.ResourceError, match=Guard.CONTEXT_SIZE_PLANNING):
        plan.plan_context_size(rows=225_000, classes=100_001)
    monkeypatch.setattr(budget, "host_free_bytes", lambda: 0)
    model = predictor(members=8)
    with pytest.raises(budget.ResourceError, match=Guard.CONTEXT_SIZE_PLANNING):
        model.fit(features, np.arange(len(features)) % 2, [False] * 3)
    assert not model.is_fitted
