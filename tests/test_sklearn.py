"""Contract tests for scikit-learn with a CPU stand-in for the CUDA network."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import get_tags
from sklearn.utils.validation import check_is_fitted

from exaonetabular import EXAONETabularClassifier, EXAONETabularRegressor, _estimator

pytestmark = pytest.mark.parametrize("estimator", [EXAONETabularClassifier, EXAONETabularRegressor])


@pytest.fixture
def checkpoint(estimator, predictor, monkeypatch, tmp_path):
    """Exercise the real checkpoint selection while keeping model loading observable."""
    path = tmp_path / "checkpoint.safetensors"
    path.touch()
    loader = Mock(return_value=predictor(estimator is EXAONETabularRegressor).bundle)
    monkeypatch.setattr(estimator, "_load_network", staticmethod(loader))
    monkeypatch.setattr(_estimator, "resolve_device", lambda device: torch.device("cpu"))
    return path, loader


@pytest.mark.parametrize("preset", ["base", "fast"])
def test_pipeline_and_clone(estimator, preset, checkpoint, features):
    path, loader = checkpoint
    classification = estimator is EXAONETabularClassifier
    labels = np.arange(len(features)) % 3 if classification else features[:, 0]
    model = estimator(weights=path, preset=preset, device="cuda:1")
    pipeline = make_pipeline(StandardScaler(), model)

    assert is_classifier(pipeline) == classification
    assert is_regressor(pipeline) != classification
    assert get_tags(model).input_tags.allow_nan
    assert get_tags(model).input_tags.categorical
    with pytest.raises(NotFittedError):
        check_is_fitted(model)
    with pytest.raises(NotFittedError):
        model.predict(features)
    loader.assert_not_called()

    assert pipeline.fit(features, labels) is pipeline
    check_is_fitted(model)
    check_is_fitted(pipeline)
    assert model.n_features_in_ == features.shape[1]
    query = features[:4]
    predicted = pipeline.predict(query)
    np.testing.assert_array_equal(predicted, model.predict(pipeline[0].transform(query)))
    if classification:
        probabilities = pipeline.predict_proba(query)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(pipeline.classes_[probabilities.argmax(axis=1)], predicted)
    assert np.isfinite(pipeline.score(features, labels))

    copied = clone(pipeline)
    assert copied[-1].get_params() == model.get_params()
    assert copied[-1]._predictor is None
    with pytest.raises(NotFittedError):
        check_is_fitted(copied)
    loader.assert_called_once()

    with pytest.raises(ValueError, match="Invalid parameter"):
        model.set_params(seed=1, unknown=True)
    assert model.is_fitted and model.seed == 0
    np.testing.assert_array_equal(pipeline.predict(query), predicted)

    other = "base" if preset == "fast" else "fast"
    assert model.set_params(preset=other, seed=9) is model
    assert not model.is_fitted and model._predictor is None
    assert model.get_params()["device"] == "cuda:1"
    model.fit(features, labels)
    assert loader.call_count == 2
    assert model._predictor.config.members == (1 if other == "fast" else 32)
    assert model._predictor.config.seed == 9


@pytest.mark.parametrize("count,groups", [(None, 2), (4, 1), (24, 3), (32, 8)])
def test_clone_pretrained_preserves_source_and_layout(estimator, count, groups, checkpoint, features):
    path, loader = checkpoint
    model = estimator.from_pretrained(
        path, device="cuda:0", ensemble_count=count, n_groups=groups, warmup=False
    )
    labels = np.arange(len(features)) % 2
    expected = model.fit(features, labels).predict(features)
    fresh = clone(model)
    assert fresh.weights == path and fresh.device == "cuda:0"
    assert fresh.get_params()["n_groups"] == groups
    assert fresh._predictor is None and not fresh.is_fitted
    loader.assert_called_once()
    np.testing.assert_array_equal(fresh.fit(features, labels).predict(features), expected)
    assert fresh._predictor is not model._predictor
    assert fresh._predictor.config.members == (32 if count is None else count)
    assert len(fresh._predictor.groups) == groups
    assert loader.call_count == 2


def test_changing_groups_requires_refit(estimator, checkpoint, features):
    path, _ = checkpoint
    labels = np.arange(len(features)) % 2
    model = estimator(weights=path, ensemble_count=24).fit(features, labels)
    assert len(model._predictor.groups) == 2
    model.set_params(n_groups=3)
    with pytest.raises(NotFittedError):
        model.predict(features)
    model.fit(features, labels)
    assert [group.members for group in model._predictor.groups] == [8, 8, 8]


@pytest.mark.parametrize("preset", ["base", "fast"])
def test_explicit_mask_is_respected_and_copied(estimator, preset, checkpoint, features):
    path, _ = checkpoint
    model = estimator(weights=path, preset=preset)
    labels = np.arange(len(features)) % 2
    mask = np.array([True, False, False])
    model.fit(features, labels, categorical_mask=mask)
    mask[:] = False
    np.testing.assert_array_equal(model._predictor._require_fitted().flags, [True, False, False])
    expected = model.predict(features)
    with pytest.raises(ValueError, match="categorical_mask"):
        model.fit(features, labels, categorical_mask=mask[:-1])
    np.testing.assert_array_equal(model.predict(features), expected)


@pytest.mark.parametrize(
    "mask, error",
    [
        ([True, False, False], TypeError),
        (np.array([1, 0, 0]), TypeError),
        (np.ones((3, 1), dtype=bool), ValueError),
        (np.ones(2, dtype=bool), ValueError),
    ],
)
def test_invalid_mask_fails_before_download(estimator, features, mask, error, monkeypatch):
    prepare = Mock(side_effect=AssertionError("unexpected checkpoint access"))
    monkeypatch.setattr(_estimator.loading, "prepare_checkpoint", prepare)
    with pytest.raises(error, match="categorical_mask"):
        estimator().fit(features, np.arange(len(features)) % 2, categorical_mask=mask)
    prepare.assert_not_called()


def test_pretrained_optional_seed_uses_default(estimator, checkpoint):
    path, _ = checkpoint
    model = estimator.from_pretrained(path, seed=None)
    assert model._predictor.config.seed == 0
    assert clone(model).get_params()["seed"] is None
