"""Public classifier and regressor initialization, validation, and prediction."""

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

    def fake_predictor(weights, device, config):
        return SimpleNamespace(config=config, device=device, paired=False)

    def fake_pair(weights, device, config):
        return SimpleNamespace(config=config, device=device, paired=True)

    monkeypatch.setattr(_estimator, "Predictor", fake_predictor)
    monkeypatch.setattr(_estimator, "PairPredictor", fake_pair)
    return path


@pytest.mark.parametrize("estimator", [EXAONETabularClassifier, EXAONETabularRegressor])
def test_pretrained_options(estimator, checkpoint, monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    default_model = estimator.from_pretrained(checkpoint)
    assert default_model._predictor.device == torch.device("cuda:1")
    assert default_model._predictor.paired
    indexed = estimator.from_pretrained(checkpoint, device="cuda:0")
    assert indexed._predictor.device == torch.device("cuda:0")
    defaults = default_model._predictor.config
    assert defaults.members == 32
    assert defaults.keep_context is True
    assert defaults.adaptive_ensemble is True
    assert estimator.from_pretrained(checkpoint, ensemble_count=8)._predictor.config.members == 8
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


@pytest.mark.parametrize(
    "estimator, option, other",
    [
        (EXAONETabularClassifier, "classification_pair", "regression_pair"),
        (EXAONETabularRegressor, "regression_pair", "classification_pair"),
    ],
)
def test_pair_options(estimator, option, other, checkpoint):
    pair = estimator.from_pretrained(checkpoint, ensemble_count=32, **{option: True})._predictor
    assert pair.paired and pair.config.members == 32
    assert pair.config.cap == 500
    with pytest.raises(ValueError, match=other):
        estimator.from_pretrained(checkpoint, **{other: True})
    with pytest.raises(ValueError, match=option):
        estimator.from_pretrained(checkpoint, **{option: 1})


@pytest.mark.parametrize("estimator", [EXAONETabularClassifier, EXAONETabularRegressor])
@pytest.mark.parametrize("preset", [None, "base", "fast"])
def test_preset_initialization(estimator, preset, predictor, features, monkeypatch, tmp_path):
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
        model = estimator() if preset is None else estimator(preset=preset)
        assert model.device == "cuda"
        assert model.preset == (preset or "base")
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
        other = estimator.from_pretrained(device="cuda:0", preset=preset)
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
    if preset == "fast":
        assert isinstance(fitted, _estimator.Predictor)
        assert fitted.config.members == 1 and not fitted.config.adaptive_ensemble
        assert fitted.config.options == (2,)
    else:
        assert isinstance(fitted, _estimator.PairPredictor)
        assert fitted.config.members == 32 and fitted.config.adaptive_ensemble
        assert [group.config.seed for group in fitted.groups] == [0, 1]


@pytest.mark.parametrize("estimator", [EXAONETabularClassifier, EXAONETabularRegressor])
def test_legacy_and_fold_settings(estimator, checkpoint):
    for count in (1, 2, 8):
        single = estimator.from_pretrained(checkpoint, ensemble_count=count)._predictor
        assert not single.paired
        assert single.config.options is None and single.config.members == count
    for preset, count in (("base", 8), ("fast", 1)):
        model = estimator.from_pretrained(
            checkpoint,
            preset=preset,
            ensemble_count=count,
            adaptive_ensemble=False,
            keep_context=False,
            seed=42,
        )
        config = model._predictor.config
        assert config.members == count and config.seed == 42
        assert not config.adaptive_ensemble and not config.keep_context


@pytest.mark.parametrize("estimator", [EXAONETabularClassifier, EXAONETabularRegressor])
def test_reject_invalid_preset_before_loading(estimator, tmp_path, monkeypatch):
    def unexpected_load(*args, **kwargs):
        pytest.fail("unexpected checkpoint access")

    monkeypatch.setattr(_estimator.loading, "prepare_checkpoint", unexpected_load)
    with pytest.raises(ValueError, match="preset"):
        estimator(preset="large").fit([[1], [2]], [0, 1])
    with pytest.raises(ValueError, match="preset"):
        estimator.from_pretrained(tmp_path, preset="unknown")
    pair = f"{estimator._task}_pair"
    for kwargs in ({"ensemble_count": 8}, {"adaptive_ensemble": True}, {pair: True}):
        with pytest.raises(ValueError, match="Fast"):
            estimator.from_pretrained(tmp_path, preset="fast", **kwargs)
    for kwargs in ({"preset": "base", "ensemble_count": 1}, {pair: True, "ensemble_count": 1}):
        with pytest.raises(ValueError, match="ensemble_count"):
            estimator.from_pretrained(tmp_path, **kwargs)
    with pytest.raises(ValueError, match="CUDA"):
        estimator(device="cpu").fit([[1], [2]], [0, 1])
