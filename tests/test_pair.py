"""Exercise paired predictors and the aggregate cache decision on CPU."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from exaonetabular import EXAONETabularRegressor
from exaonetabular._inference import timing
from exaonetabular._inference.common import ReuseMode
from exaonetabular._inference.pair import PairPredictor
from exaonetabular._inference.planning import budget, plan, request_req
from exaonetabular._inference.predictor import Predictor


@pytest.mark.parametrize(
    "regression,count,error",
    [(False, 3, "even number"), (True, 3, "even number"), (False, 6, "multiple of four")],
)
def test_invalid_member_count(predictor, regression, count, error):
    template = predictor(regression, members=count)
    with pytest.raises(ValueError, match=error):
        PairPredictor(template.bundle, "cpu", template.config)


@pytest.mark.parametrize("regression,count", [(False, 4), (True, 6)])
def test_one_fit_timing_for_both_groups(predictor, features, regression, count):
    template = predictor(regression, members=count)
    pair = PairPredictor(template.bundle, "cpu", template.config)
    labels = features[:, 0] if regression else np.arange(len(features)) % 3
    with timing.collect(sync=False) as report:
        pair.fit(features, labels, [False] * 3)
    assert [group.members for group in pair.groups] == [count // 2] * 2
    assert report.calls["predictor.fit"] == 1
    assert report.calls["fit.pipeline"] == 2


@pytest.mark.parametrize("count", [8, 16, 32])
@pytest.mark.parametrize("keep", [False, True])
def test_group_predictions_and_restore(monkeypatch, predictor, features, count, keep):
    template = predictor(True, keep, members=count, adaptive_ensemble=False)
    config = replace(template.config, seed=2**63 - 1, column_cap=500)
    pair = PairPredictor(template.bundle, "cpu", config)
    labels = features[:, 0]
    model = EXAONETabularRegressor._from_predictor(pair).fit(features, labels)
    assert model.n_features_in_ == 3
    assert pair.groups[0].bundle is pair.groups[1].bundle is template.bundle
    assert pair.record_count == (count if keep else 0)
    assert pair.members == pair.fit_summary["members"] == count
    assert pair.groups[0]._fitted.records is not pair.groups[1]._fitted.records
    quarter = count // 4
    references = []
    for index, group in enumerate(pair.groups):
        seed = 0 if index else config.seed
        options = (1 - index,) * quarter + (2,) * quarter
        assert group.config.seed == seed
        assert tuple(v.option for v in group._fitted.views) == options
        assert group._fitted.pipeline is not pair.groups[1 - index]._fitted.pipeline
        reference = Predictor(template.bundle, "cpu", replace(config, seed=seed, members=count // 2, options=options))
        reference.fit(features, labels, [False] * 3)
        for got, expected in zip(group._fitted.views, reference._fitted.views, strict=True):
            assert torch.equal(got.features, expected.features)
        references.append(reference.predict(features))
    expected = (references[0] + references[1]) * 0.5
    np.testing.assert_array_equal(model.predict(features), expected)
    state = pair.export_state()
    monkeypatch.setattr(plan, "decide_reuse_mode", Mock(side_effect=AssertionError("reselected members")))
    restored = PairPredictor(template.bundle, "cpu", config).import_state(state)
    assert restored.fit_summary == pair.fit_summary
    assert restored.record_count == pair.record_count
    np.testing.assert_array_equal(restored.predict(features), expected)
    state["groups"][1]["views"][0]["option"] = 3
    with pytest.raises(ValueError, match="options"):
        restored.import_state(state)
    assert not restored.is_fitted


@pytest.mark.parametrize("limit,expected", [(32, 32), (16, 16), (8, 8), (0, 8)])
def test_joint_decision(monkeypatch, predictor, features, limit, expected):
    template = predictor(True, True, members=32)
    pair = PairPredictor(template.bundle, "cpu", template.config)
    dims = template.bundle.dims

    def need(count):
        return 2 * request_req.host_cache_requirement(
            len(features), count // 2, 2, 1, dims, dims.context_element_size
        )[1]

    free = (5 * need(limit or 8) + (3 if limit else -1)) // 4
    monkeypatch.setattr(budget, "host_free_bytes", lambda: free)
    calls = Mock(wraps=plan.decide_reuse_mode)
    monkeypatch.setattr(plan, "decide_reuse_mode", calls)
    pair.fit(features, features[:, 0], [False] * 3)
    calls.assert_called_once()
    assert pair.members == expected
    assert pair.record_count == (expected if limit else 0)
    assert pair.fit_summary["host_cache_requirement"] == need(expected)
    assert pair.fit_summary["host_free"] == free
    for index, group in enumerate(pair.groups):
        assert group.members == expected // 2
        assert group.fit_summary["reuse_mode"] == (ReuseMode.KEPT if limit else ReuseMode.PER_REQUEST).value
        assert [v.option for v in group._fitted.views] == [1 - index] * (expected // 4) + [2] * (expected // 4)
    monkeypatch.setattr(budget, "host_free_bytes", lambda: 128 << 30)
    restored = PairPredictor(template.bundle, "cpu", template.config).import_state(pair.export_state())
    assert restored.members == expected
    assert restored.record_count == pair.record_count
    np.testing.assert_array_equal(restored.predict(features), pair.predict(features))
    calls.assert_called_once()


def test_distinct_sampled_pools(monkeypatch, predictor, features):
    monkeypatch.setattr(plan, "CONTEXT_SIZE_LIMIT", 6)
    template = predictor(True, True, members=16)
    pair = PairPredictor(template.bundle, "cpu", template.config)
    pair.fit(features, features[:, 0], [False] * 3)
    assert pair.context_size == 6
    assert pair.groups[0]._fitted.digests != pair.groups[1]._fitted.digests
