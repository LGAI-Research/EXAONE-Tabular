"""Public classifier and regressor initialization, validation, and prediction."""

from inspect import signature
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from exaonetabular import EXAONETabularClassifier, EXAONETabularRegressor, _estimator


class Predictions:
    is_fitted = True
    classes = np.array(["blue", "red"])

    def _require_fitted(self):
        return SimpleNamespace(columns=2)

    def predict(self, frame, row_cap):
        return np.tile([0.25, 0.75], (len(frame), 1))


def test_classifier_predictions_preserve_label_order():
    classifier = EXAONETabularClassifier._from_predictor(Predictions())
    x = np.ones((2, 2))
    np.testing.assert_array_equal(classifier.predict(x), ["red", "red"])
    np.testing.assert_array_equal(classifier.predict_proba(x), [[0.25, 0.75]] * 2)
    assert classifier.predict_proba(x[:0]).shape == (0, 2)
    assert classifier.predict(x[:0]).dtype == classifier.classes_.dtype


@pytest.mark.parametrize("estimator", [EXAONETabularClassifier, EXAONETabularRegressor])
def test_invalid_input(estimator):
    model = estimator._from_predictor(Predictions())
    with pytest.raises(ValueError, match="nonmissing"):
        model.fit(np.ones((2, 2)), [1.0, np.nan])
    with pytest.raises(ValueError, match="width"):
        model.predict(np.ones((2, 3)))


def test_regression_empty_query():
    model = EXAONETabularRegressor._from_predictor(Predictions())
    assert model.predict(np.empty((0, 2))).shape == (0,)


@pytest.fixture
def checkpoint(estimator, tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    path.touch()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(estimator, "_load_network", staticmethod(lambda **kwargs: None))

    def fake_predictor(weights, device, config, *, n_groups=1):
        return SimpleNamespace(config=config, device=device, n_groups=n_groups)

    monkeypatch.setattr(_estimator, "Predictor", fake_predictor)
    monkeypatch.setattr(_estimator, "EnsemblePredictor", fake_predictor)
    return path


@pytest.mark.parametrize("estimator", [EXAONETabularClassifier, EXAONETabularRegressor])
def test_pretrained_options(estimator, checkpoint, monkeypatch):
    params = signature(estimator.from_pretrained).parameters
    assert {key: param.default for key, param in params.items()} == estimator().get_params()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    default_model = estimator.from_pretrained(checkpoint)
    assert default_model._predictor.device == torch.device("cuda:1")
    assert default_model.preset == "base" and default_model._predictor.n_groups == 2
    indexed = estimator.from_pretrained(checkpoint, device="cuda:0")
    assert indexed._predictor.device == torch.device("cuda:0")
    defaults = default_model._predictor.config
    assert defaults.members == 32 and defaults.column_cap == 500
    assert defaults.keep_context is True
    assert defaults.adaptive_ensemble is False
    explicit = estimator.from_pretrained(checkpoint, ensemble_count=8)
    assert explicit.preset == "base" and explicit._predictor.n_groups == 2
    assert explicit._predictor.config.members == 8
    for enabled in (False, True):
        model = estimator.from_pretrained(
            checkpoint, keep_context=enabled, adaptive_ensemble=enabled
        )
        assert model._predictor.config.keep_context is enabled
        assert model._predictor.config.adaptive_ensemble is enabled
    with pytest.raises(ValueError, match="keep_context"):
        estimator.from_pretrained(checkpoint, keep_context="false")
    with pytest.raises(ValueError, match="adaptive_ensemble"):
        estimator.from_pretrained(checkpoint, adaptive_ensemble=1)


@pytest.mark.parametrize("estimator", [EXAONETabularClassifier, EXAONETabularRegressor])
@pytest.mark.parametrize(
    "params",
    [{}, {"preset": "fast"}, {"preset": "base", "ensemble_count": 24, "n_groups": 3, "seed": 7}],
)
def test_preset_initialization(estimator, params, predictor, features, monkeypatch, tmp_path):
    task = estimator._task
    reg = task == "regression"
    labels = features[:, 0] if reg else np.arange(len(features)) % 3
    weights = tmp_path / f"{task}.safetensors"
    weights.touch()
    name = "REGRESSOR" if reg else "CLASSIFIER"
    monkeypatch.setenv(f"EXAONETABULAR_{name}_WEIGHTS", str(weights))
    monkeypatch.setattr(_estimator, "resolve_device", lambda device: torch.device("cpu"))
    bundle = predictor(reg).bundle
    with patch.object(estimator, "_load_network", return_value=bundle) as load:
        model = estimator(**params)
        assert model.device == "cuda"
        assert model.preset == params.get("preset", "base")
        assert not model.is_fitted
        load.assert_not_called()
        assert model.fit(features, labels) is model
        load.assert_called_once()
        assert load.call_args.kwargs["path"] == str(weights)
        assert load.call_args.kwargs["warmup"] is True
        first = model.predict(features)
        model.fit(features, labels)
        np.testing.assert_array_equal(first, model.predict(features))
        load.assert_called_once()
        other = estimator.from_pretrained(**params)
        assert other.get_params() == model.get_params()
        assert load.call_count == 2
        assert not other.is_fitted
        other.fit(features, labels)
        assert load.call_count == 2
        np.testing.assert_array_equal(first, other.predict(features))
        if not reg:
            np.testing.assert_array_equal(
                model.predict_proba(features), other.predict_proba(features)
            )

    fitted = model._predictor
    assert fitted.config.cap == 500 and fitted.config.keep_context
    assert not fitted.config.adaptive_ensemble
    if model.preset == "fast":
        assert isinstance(fitted, _estimator.Predictor)
        assert fitted.config.members == 1
        assert fitted.config.options == (2,)
    else:
        assert isinstance(fitted, _estimator.EnsemblePredictor)
        assert fitted.config.members == params.get("ensemble_count", 32)
        seeds = [group.config.seed for group in fitted.groups]
        assert seeds == list(range(model.seed, model.seed + model.n_groups))


@pytest.mark.parametrize("estimator", [EXAONETabularClassifier, EXAONETabularRegressor])
@pytest.mark.parametrize("groups", [1, 2, 3, 4, 5, 8])
def test_fixed_ensemble_settings(estimator, groups, checkpoint):
    count = 4 * groups
    model = estimator.from_pretrained(
        checkpoint, ensemble_count=count, n_groups=groups, keep_context=False, seed=42
    )
    assert model._predictor.n_groups == groups
    config = model._predictor.config
    assert config.members == count and config.seed == 42
    assert not config.adaptive_ensemble and not config.keep_context
    fast = estimator.from_pretrained(checkpoint, preset="fast", n_groups=groups)
    assert fast._predictor.n_groups == fast._predictor.config.members == 1


@pytest.mark.parametrize("estimator", [EXAONETabularClassifier, EXAONETabularRegressor])
@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"preset": None}, "preset"),
        ({"preset": "unknown"}, "preset"),
        ({"preset": "fast", "ensemble_count": 8}, "Fast"),
        ({"preset": "fast", "adaptive_ensemble": True}, "Fast"),
        ({"preset": "fast", "n_groups": 0}, "n_groups"),
        ({"n_groups": False}, "n_groups"),
        ({"n_groups": 1.0}, "n_groups"),
        ({"n_groups": -1}, "n_groups"),
        ({"n_groups": None}, "n_groups"),
        ({"ensemble_count": True}, "members"),
        ({"ensemble_count": 8.0}, "members"),
        ({"ensemble_count": 0}, "members"),
        ({"ensemble_count": 1}, "ensemble_count"),
        ({"ensemble_count": 2}, "ensemble_count"),
        ({"ensemble_count": 24, "n_groups": 4}, "ensemble_count"),
        ({"device": "cpu"}, "CUDA"),
    ],
)
def test_reject_invalid_options_before_loading(estimator, kwargs, error, monkeypatch):
    def unexpected_load(*args, **kwargs):
        pytest.fail("unexpected checkpoint access")

    monkeypatch.setattr(_estimator.loading, "prepare_checkpoint", unexpected_load)
    with pytest.raises(ValueError, match=error):
        estimator(**kwargs).fit([[1], [2]], [0, 1])
    with pytest.raises(ValueError, match=error):
        estimator.from_pretrained(**kwargs)
