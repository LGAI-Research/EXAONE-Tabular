"""Exercise paired classifiers with stratified preprocessing, CPU scores and class alignment."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from exaonetabular import EXAONETabularClassifier
from exaonetabular._inference import assemble
from exaonetabular._inference.common import ReuseMode
from exaonetabular._inference.data import codes, sampling
from exaonetabular._inference.pair import PairPredictor
from exaonetabular._inference.planning import budget, plan, request_req


@pytest.mark.parametrize("count", [8, 16, 32])
@pytest.mark.parametrize("keep", [False, True])
def test_independent_classifiers(monkeypatch, predictor, features, count, keep):
    template = predictor(keep_context=keep, members=count, adaptive_ensemble=False)
    config = replace(template.config, seed=2**63 - 1, column_cap=500)
    pair = PairPredictor(template.bundle, "cpu", config)
    labels = np.array(["red", "green", "blue"])[np.arange(len(features)) % 3]
    model = EXAONETabularClassifier._from_predictor(pair).fit(features, labels)
    np.testing.assert_array_equal(model.classes_, np.unique(labels))
    power, identity = pair.groups
    assert power.bundle is identity.bundle is template.bundle
    assert power._fitted.pipeline is not identity._fitted.pipeline
    assert power._fitted.records is not identity._fitted.records
    assert not torch.equal(power._fitted.generator_state, identity._fitted.generator_state)
    assert pair.record_count == (count if keep else 0)
    for unit, record in power._fitted.records.items():
        assert record is not identity._fitted.records[unit]
    for index, group in enumerate(pair.groups):
        assert group.config.seed == (0 if index else config.seed)
        assert group.members == count // 2
        assert [v.option for v in group._fitted.views] == [1 - index] * (count // 4) + [2] * (count // 4)

    original = assemble.assemble
    means = []

    def observe(scores, member_orders, classes, first_row=0):
        aligned = np.take_along_axis(scores.numpy(), np.argsort(member_orders)[:, None, :], axis=2)
        means.append(aligned.astype(np.float64).mean(axis=0))
        return original(scores, member_orders, classes, first_row)

    monkeypatch.setattr(assemble, "assemble", observe)
    query = features[:7]
    result = model.predict_proba(query)
    assert len(means) == 2
    assert any(np.any(g._fitted.orders[0] != g._fitted.orders[1:]) for g in pair.groups)

    def softmax(values):
        exps = np.exp(values - values.max(axis=1, keepdims=True))
        return exps / exps.sum(axis=1, keepdims=True)

    expected = (softmax(means[0]) + softmax(means[1])) / 2
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)
    assert not np.allclose(expected, softmax(np.mean(means, axis=0)))
    np.testing.assert_array_equal(model.predict(query), model.classes_[expected.argmax(axis=1)])
    state = pair.export_state()
    assert state["format"] == "exaonetabular-classification-pair-2"
    restored = PairPredictor(template.bundle, "cpu", config).import_state(state)
    assert restored.fit_summary == pair.fit_summary
    assert restored.record_count == pair.record_count
    np.testing.assert_array_equal(restored.predict(query), result)


@pytest.mark.parametrize("limit", [32, 16, 8, 0])
def test_multi_word_joint_budget(monkeypatch, predictor, features, limit):
    template = predictor(keep_context=True, members=32)
    pair = PairPredictor(template.bundle, "cpu", template.config)
    dims = template.bundle.dims
    classes = 11
    labels = np.arange(len(features)) % classes
    words = codes.num_code_words(classes)
    assert words > 1
    selected = limit or 8
    per_group = request_req.host_cache_requirement(
        len(features), selected // 2, 2, words, dims, dims.context_element_size
    )[1]
    free = (5 * (2 * per_group) + 3) // 4 - int(not limit)
    monkeypatch.setattr(budget, "host_free_bytes", lambda: free)
    decide = Mock(wraps=plan.decide_reuse_mode)
    monkeypatch.setattr(plan, "decide_reuse_mode", decide)
    pair.fit(features, labels, [False] * 3)
    decide.assert_called_once()
    assert pair.members == selected
    assert pair.record_count == (selected * words if limit else 0)
    assert pair.fit_summary["host_cache_requirement"] == 2 * per_group
    assert pair.fit_summary["host_free"] == free
    for group in pair.groups:
        assert group.fit_summary["code_words"] == words
        assert group.fit_summary["host_cache_requirement"] == per_group
        assert group.fit_summary["reuse_mode"] == (ReuseMode.KEPT if limit else ReuseMode.PER_REQUEST).value
        if not limit:
            assert not group._runner.calls
    query = features[:5]
    result = pair.predict(query)
    assert result.shape == (len(query), classes)
    np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-6)
    monkeypatch.setattr(budget, "host_free_bytes", lambda: 128 << 30)
    restored = PairPredictor(template.bundle, "cpu", template.config).import_state(pair.export_state())
    assert restored.members == selected
    assert restored.record_count == pair.record_count
    np.testing.assert_array_equal(restored.predict(query), result)
    decide.assert_called_once()


def test_stratified_pools_with_different_widths(monkeypatch, predictor, features):
    size = 6
    monkeypatch.setattr(plan, "CONTEXT_SIZE_LIMIT", size)
    template = predictor(keep_context=True, members=8)
    pair = PairPredictor(template.bundle, "cpu", template.config)
    labels = np.arange(len(features)) % 3
    selections = [sampling.select_context_rows(labels, size, 4, seed) for seed in (0, 1)]
    unique_rows = np.setdiff1d(selections[1].pool_rows, selections[0].pool_rows)
    features[unique_rows, 2] = 2
    pair.fit(features, labels, [False] * 3)
    dims = template.bundle.dims
    required = 0
    for width, group, selection in zip((2, 3), pair.groups, selections, strict=True):
        assert group._fitted.digests == sampling.member_digests(selection)
        assert group._fitted.width == width
        required += request_req.host_cache_requirement(size, 4, width, 1, dims, dims.context_element_size)[1]
    assert pair.fit_summary["host_cache_requirement"] == required


def test_inconsistent_pair_state(predictor, features):
    template = predictor(keep_context=True, members=8)
    pair = PairPredictor(template.bundle, "cpu", template.config)
    pair.fit(features, np.arange(len(features)) % 3, [False] * 3)
    state = pair.export_state()
    with pytest.raises(ValueError, match="unsupported paired predictor state"):
        pair.import_state(dict(state, format="exaonetabular-classification-pair-1"))
    state["groups"][1]["classes"] = state["groups"][1]["classes"][::-1]
    with pytest.raises(ValueError, match="classes"):
        pair.import_state(state)
    assert not pair.is_fitted
