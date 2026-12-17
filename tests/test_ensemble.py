"""Check arbitrary group counts, shared weights, joint memory planning and restoration."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from exaonetabular import EXAONETabularRegressor
from exaonetabular._inference import timing
from exaonetabular._inference.common import ReuseMode
from exaonetabular._inference.ensemble import EnsemblePredictor
from exaonetabular._inference.planning import budget, plan, request_req
from exaonetabular._inference.predictor import Predictor, PredictorConfig


def test_default_configuration_is_fixed():
    assert not PredictorConfig().adaptive_ensemble


@pytest.mark.parametrize("regression", [False, True])
def test_one_fit_timing_for_all_groups(predictor, features, regression):
    template = predictor(regression, members=24)
    model = EnsemblePredictor(template.bundle, "cpu", template.config, n_groups=3)
    labels = features[:, 0] if regression else np.arange(len(features)) % 3
    with timing.collect(sync=False) as report:
        model.fit(features, labels, [False] * 3)
    assert [g.members for g in model.groups] == [8, 8, 8]
    assert report.calls["predictor.fit"] == 1
    assert report.calls["fit.pipeline"] == 3


@pytest.mark.parametrize(
    "count,n_groups",
    [(4, 1), (16, 1), (16, 2), (24, 1), (24, 3), (32, 1), (32, 2), (32, 4), (32, 8), (40, 5)],
)
@pytest.mark.parametrize("keep", [False, True])
def test_group_predictions_and_restore(monkeypatch, predictor, features, count, n_groups, keep):
    template = predictor(True, keep, members=count, adaptive_ensemble=False)
    config = replace(template.config, seed=2**63 - 1, column_cap=500)
    ensemble = EnsemblePredictor(template.bundle, "cpu", config, n_groups=n_groups)
    labels = features[:, 0]
    model = EXAONETabularRegressor._from_predictor(ensemble).fit(features, labels)
    assert model.n_features_in_ == 3
    assert len(ensemble.groups) == n_groups
    assert ensemble.record_count == (count if keep else 0)
    assert ensemble.members == ensemble.fit_summary["members"] == count
    assert len({id(g._fitted.records) for g in ensemble.groups}) == n_groups
    assert len({id(g._fitted.pipeline) for g in ensemble.groups}) == n_groups
    quarter = count // (4 * n_groups)
    options = (1,) * quarter + (0,) * quarter + (2,) * (2 * quarter)
    references = []
    for index, group in enumerate(ensemble.groups):
        seed = (config.seed + index) % (2**63)
        assert group.bundle is template.bundle
        assert group.config.seed == seed
        assert tuple(v.option for v in group._fitted.views) == options
        baseline = replace(config, seed=seed, members=count // n_groups, options=options)
        reference = Predictor(template.bundle, "cpu", baseline)
        reference.fit(features, labels, [False] * 3)
        for got, expected in zip(group._fitted.views, reference._fitted.views, strict=True):
            assert torch.equal(got.features, expected.features)
        references.append(reference.predict(features))
    expected = np.mean(references, axis=0)
    np.testing.assert_array_equal(model.predict(features), expected)
    state = ensemble.export_state()
    monkeypatch.setattr(plan, "decide_reuse_mode", Mock(side_effect=AssertionError("reselected members")))
    restored = EnsemblePredictor(template.bundle, "cpu", config, n_groups=n_groups).import_state(state)
    assert restored.fit_summary == ensemble.fit_summary
    assert restored.record_count == ensemble.record_count
    np.testing.assert_array_equal(restored.predict(features), expected)
    state["groups"][-1]["views"][0]["option"] = 3
    with pytest.raises(ValueError, match="options"):
        restored.import_state(state)
    assert not restored.is_fitted


@pytest.mark.parametrize(
    "count,n_groups,adaptive,limit,expected",
    [
        (32, 2, True, 32, 32), (32, 2, True, 16, 16), (32, 2, True, 8, 8),
        (24, 3, True, 12, 12), (24, 3, True, 0, 12), (24, 3, False, 0, 24),
        (32, 4, True, 0, 16), (32, 8, True, 0, 32), (4, 1, True, 0, 4),
        (32, 1, True, 0, 8), (32, 2, False, 0, 32), (32, 2, True, 0, 8),
    ],
)
def test_joint_decision(monkeypatch, predictor, features, count, n_groups, adaptive, limit, expected):
    template = predictor(True, True, members=count, adaptive_ensemble=adaptive)
    ensemble = EnsemblePredictor(template.bundle, "cpu", template.config, n_groups=n_groups)
    dims = template.bundle.dims

    def need(total):
        return n_groups * request_req.host_cache_requirement(
            len(features), total // n_groups, 2, 1, dims, dims.context_element_size
        )[1]

    free = (5 * need(limit or expected) + (3 if limit else -1)) // 4
    monkeypatch.setattr(budget, "host_free_bytes", lambda: free)
    calls = Mock(wraps=plan.decide_reuse_mode)
    monkeypatch.setattr(plan, "decide_reuse_mode", calls)
    ensemble.fit(features, features[:, 0], [False] * 3)
    calls.assert_called_once()
    assert ensemble.members == expected
    assert ensemble.record_count == (expected if limit else 0)
    assert ensemble.fit_summary["host_cache_requirement"] == need(expected)
    assert ensemble.fit_summary["host_free"] == free
    quarter = expected // (4 * n_groups)
    for group in ensemble.groups:
        assert group.members == expected // n_groups
        assert group.fit_summary["reuse_mode"] == (ReuseMode.KEPT if limit else ReuseMode.PER_REQUEST).value
        assert [v.option for v in group._fitted.views] == [1] * quarter + [0] * quarter + [2] * (2 * quarter)
    monkeypatch.setattr(budget, "host_free_bytes", lambda: 128 << 30)
    restored = EnsemblePredictor(template.bundle, "cpu", template.config, n_groups=n_groups)
    restored.import_state(ensemble.export_state())
    assert restored.members == expected
    assert restored.record_count == ensemble.record_count
    np.testing.assert_array_equal(restored.predict(features), ensemble.predict(features))
    calls.assert_called_once()


def test_distinct_sampled_pools(monkeypatch, predictor, features):
    monkeypatch.setattr(plan, "CONTEXT_SIZE_LIMIT", 6)
    template = predictor(True, True, members=16)
    ensemble = EnsemblePredictor(template.bundle, "cpu", template.config, n_groups=2)
    ensemble.fit(features, features[:, 0], [False] * 3)
    assert ensemble.context_size == 6
    assert ensemble.groups[0]._fitted.digests != ensemble.groups[1]._fitted.digests


@pytest.mark.parametrize("corrupt", ["groups", "members", "records", "context_size"])
def test_reject_invalid_layout(predictor, features, corrupt):
    template = predictor(False, True, members=24)
    ensemble = EnsemblePredictor(template.bundle, "cpu", template.config, n_groups=3)
    ensemble.fit(features, np.arange(len(features)) % 3, [False] * 3)
    state = ensemble.export_state()
    if corrupt == "groups":
        state["groups"].pop()
    elif corrupt == "records":
        state["records"][-1] = {}
    else:
        state[corrupt] += 1
    restored = EnsemblePredictor(template.bundle, "cpu", template.config, n_groups=3)
    with pytest.raises(ValueError):
        restored.import_state(state)
    assert not restored.is_fitted


@pytest.mark.parametrize("keep", [False, True])
def test_reject_different_cache_policy(predictor, features, keep):
    template = predictor(False, keep, members=12, adaptive_ensemble=False)
    ensemble = EnsemblePredictor(template.bundle, "cpu", template.config, n_groups=3)
    ensemble.fit(features, np.arange(len(features)) % 3, [False] * 3)
    other = replace(template.config, keep_context=not keep)
    restored = EnsemblePredictor(template.bundle, "cpu", other, n_groups=3)
    with pytest.raises(ValueError, match="cache"):
        restored.import_state(ensemble.export_state())
    assert not restored.is_fitted


@pytest.mark.parametrize("damage", ["plane", "column", "range", "shape", "dtype", "orders", "options"])
def test_reject_inconsistent_gather_index(predictor, features, damage):
    template = predictor(members=12, adaptive_ensemble=False)
    config = replace(template.config, column_cap=1)
    model = EnsemblePredictor(template.bundle, "cpu", config, n_groups=3)
    model.fit(features, np.arange(len(features)) % 3, [False] * 3)
    state = model.export_state()
    restored = EnsemblePredictor(template.bundle, "cpu", config, n_groups=3).import_state(state)
    np.testing.assert_array_equal(restored.predict(features), model.predict(features))
    pipe = state["groups"][-1]["pipeline"]
    index = pipe["gather_index"]
    width = pipe["width"]
    assert width == 2 and index.shape == (4, 1)
    if damage == "plane":
        index[0, 0] -= width  # Power to Identity, still in range.
    elif damage == "column":
        index[1, 0] = 1 - index[1, 0]
    elif damage == "range":
        pipe["decisions"]["column_orders"][1, 0] = width
        index[1, 0] = width
    elif damage == "shape":
        pipe["gather_index"] = index.flatten()
    elif damage == "dtype":
        pipe["gather_index"] = index.int()
    elif damage == "orders":
        pipe["decisions"]["column_orders"] = pipe["decisions"]["column_orders"][:, :1]
    else:
        pipe["options"] = 2
    with pytest.raises(ValueError, match="gather index"):
        restored.import_state(state)
    assert not any(group.is_fitted for group in restored.groups)
