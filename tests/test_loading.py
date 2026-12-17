from functools import partial
from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock, call

import huggingface_hub
import pytest
import torch

from exaonetabular import EXAONETabularClassifier, EXAONETabularRegressor, _estimator
from exaonetabular._inference import loading, warmup


@pytest.fixture
def load(monkeypatch, tmp_path):
    """Mock GPU allocation and Hub transport while exercising the actual loader."""
    path = tmp_path / "classification.safetensors"
    path.touch()
    calls = Mock()
    calls.host.return_value = SimpleNamespace(weights=object())
    calls.download.return_value = str(path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", calls.download)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(warmup, "warmup_kernels", calls.warm)
    monkeypatch.setattr(loading, "load_host_weights", calls.host)
    monkeypatch.setattr(loading, "device_budget", calls.budget)
    monkeypatch.setattr(loading, "guarded_bundle", calls.build)
    monkeypatch.setattr(_estimator, "Predictor", calls.predictor)
    monkeypatch.setattr(_estimator, "EnsemblePredictor", calls.predictor)
    monkeypatch.delenv("EXAONETABULAR_CLASSIFIER_WEIGHTS", raising=False)
    monkeypatch.delenv("EXAONETABULAR_REGRESSOR_WEIGHTS", raising=False)
    return path, calls


def test_local_weights_and_cap_order(load):
    path, calls = load
    EXAONETabularClassifier.from_pretrained(path.parent, max_vram_bytes=1024, expected_digest="digest")
    assert [name for name, *_ in calls.mock_calls] == ["host", "budget", "warm", "build", "predictor"]
    calls.host.assert_called_once_with(str(path.resolve()), task="classification", expected_digest="digest")
    calls.budget.assert_called_once_with(torch.device("cuda:1"), cap_override=1024, release=True)
    calls.warm.assert_called_once_with(regression=False, device=torch.device("cuda:1"))
    calls.reset_mock()
    EXAONETabularClassifier.from_pretrained(path, warmup=False)
    calls.warm.assert_not_called()
    with pytest.raises(ValueError, match="warmup"):
        EXAONETabularClassifier.from_pretrained(path, warmup=1)


def test_download_and_warmup_overlap(load):
    path, calls = load
    caller = get_ident()
    started, ready = Event(), Event()

    def download(*args, **kwargs):
        assert get_ident() != caller
        started.set()
        assert ready.wait(5)
        return str(path)

    def prepare(*, regression, device):
        assert get_ident() == caller
        assert regression and torch.device(device) == torch.device("cuda:2")
        assert started.wait(5)
        ready.set()

    calls.download.side_effect = download
    calls.warm.side_effect = prepare
    repo = "example/model-v1.5"
    EXAONETabularRegressor.from_pretrained(repo, device="cuda:2", revision="main", cache_dir=path.parent)
    calls.download.assert_called_once_with(repo, "regression.safetensors", revision="main", cache_dir=path.parent)
    assert ready.is_set()
    calls.warm.assert_called_once()
    calls.host.assert_called_once_with(str(path.resolve()), task="regression", expected_digest=None)


def test_missing_path_stays_local(load, monkeypatch):
    path, calls = load
    monkeypatch.chdir(path.parent)
    for missing in (
        Path("org/model"), str(path.with_name("missing")), "./weights", "../weights", "~/weights",
        "weights/model.safetensors", "weights/model.pt", "weights/model.ckpt", "weights/model.bin",
        "weights/model.safetensor", "weights/model.json", "weights/model.safetensors.bak",
    ):
        with pytest.raises(FileNotFoundError):
            EXAONETabularClassifier.from_pretrained(missing, revision="main", filename="custom.safetensors")
    assert not calls.mock_calls


def test_existing_paths_take_precedence_over_hub(load, monkeypatch):
    path, calls = load
    monkeypatch.chdir(path.parent)
    folder = Path("org/model-v1.5")
    folder.mkdir(parents=True)
    local = folder / "custom.safetensors"
    local.touch()
    EXAONETabularClassifier.from_pretrained(str(folder), filename=local.name, revision="main")
    assert calls.host.call_args.args == (str(local.resolve()),)
    existing = Path("org/model")
    existing.touch()
    EXAONETabularClassifier.from_pretrained(str(existing), revision="main")
    assert calls.host.call_args.args == (str(existing.resolve()),)
    calls.download.assert_not_called()


def test_hub_defaults_and_overrides(load):
    path, calls = load
    repo = "organization/model-v1.5"
    EXAONETabularClassifier.from_pretrained(repo, warmup=False)
    calls.download.assert_called_once_with(repo, path.name, revision=None, cache_dir=None)
    calls.warm.assert_not_called()
    calls.reset_mock()
    EXAONETabularClassifier.from_pretrained("model", filename="custom.safetensors", revision="r1",
                                          max_vram_bytes=1024)
    calls.download.assert_called_once_with("model", "custom.safetensors", revision="r1", cache_dir=None)
    assert [name for name, *_ in calls.mock_calls] == ["download", "host", "budget", "warm", "build", "predictor"]


def test_strict_loader_defers_hub_warmup_until_weight_load(load):
    _, calls = load

    class StrictClassifier(EXAONETabularClassifier):
        _strict_warmup = True
        _load_network = staticmethod(calls.registry)

    StrictClassifier.from_pretrained("org/model")
    assert [name for name, *_ in calls.mock_calls] == ["download", "registry", "predictor"]
    assert calls.registry.call_args.kwargs["warmup"] is True
    assert calls.registry.call_args.kwargs["high_precision"] is False


def test_failed_download_or_verification_does_not_apply_cap(load):
    _, calls = load
    repo = "example/model-v1.5"
    calls.download.side_effect = OSError("offline")
    with pytest.raises(OSError, match="offline"):
        EXAONETabularClassifier.from_pretrained(repo, max_vram_bytes=1024)
    calls.host.assert_not_called()
    calls.download.side_effect = None
    calls.host.side_effect = ValueError("digest mismatch")
    with pytest.raises(ValueError, match="digest mismatch"):
        EXAONETabularClassifier.from_pretrained(repo, max_vram_bytes=1024)
    calls.budget.assert_not_called()
    calls.warm.assert_not_called()
    calls.build.assert_not_called()


def test_warmup_failure_policy(load):
    path, calls = load

    class StrictClassifier(EXAONETabularClassifier):
        _strict_warmup = True

    calls.warm.side_effect = RuntimeError("compile error")
    with pytest.raises(RuntimeError, match="compile error"):
        StrictClassifier.from_pretrained(path)
    calls.build.assert_not_called()
    with pytest.warns(RuntimeWarning, match="compile error"):
        EXAONETabularClassifier.from_pretrained(path)
    calls.build.assert_called_once()
    calls.warm.side_effect = None
    EXAONETabularClassifier.from_pretrained(path)
    assert calls.warm.call_count == 3


@pytest.mark.parametrize(
    ("estimator", "model"),
    [(EXAONETabularClassifier, "classifier"), (EXAONETabularRegressor, "regressor")],
)
@pytest.mark.parametrize(("preset", "suffix"), [("base", "default"), ("fast", "fast")])
def test_public_checkpoint_download(estimator, model, preset, suffix, load, monkeypatch):
    path, calls = load
    # A directory matching the release repo ID must not shadow the default on the Hub.
    monkeypatch.chdir(path.parent)
    repo = "LG-AI-Research/EXAONE-Tabular"
    Path(repo).mkdir(parents=True)
    estimator.from_pretrained(device="cuda:0", preset=preset, warmup=False, cache_dir=path.parent)
    expected = f"v1.5/exaone-tabular-{model}-v1.5_{suffix}.safetensors"
    assert calls.download.call_args_list == [
        call(repo, "config.json", revision="main", cache_dir=path.parent),
        call(repo, expected, revision="main", cache_dir=path.parent),
    ]
    calls.host.assert_called_once_with(str(path.resolve()), task=estimator._task, expected_digest=None)


@pytest.mark.parametrize(
    ("estimator", "key"),
    [
        (EXAONETabularClassifier, "EXAONETABULAR_CLASSIFIER_WEIGHTS"),
        (EXAONETabularRegressor, "EXAONETABULAR_REGRESSOR_WEIGHTS"),
    ],
)
def test_local_override_precedence(estimator, key, load, monkeypatch):
    path, calls = load
    local = path.with_name("override.safetensors")
    monkeypatch.setenv(key, str(local))
    with pytest.raises(FileNotFoundError):
        estimator.from_pretrained()
    local.touch()
    estimator.from_pretrained()
    assert calls.host.call_args.args == (str(local.resolve()),)
    estimator.from_pretrained(path, preset="fast")
    assert calls.host.call_args.args == (str(path.resolve()),)
    calls.download.assert_not_called()


def test_hub_environment_and_explicit_source(load, monkeypatch):
    path, calls = load
    monkeypatch.chdir(path.parent)
    Path("org/model").mkdir(parents=True)
    monkeypatch.setenv("EXAONETABULAR_CLASSIFIER_WEIGHTS", "hf://org/model")
    EXAONETabularClassifier.from_pretrained(revision="r1", warmup=False)
    calls.download.assert_called_once_with("org/model", path.name, revision="r1", cache_dir=None)
    calls.reset_mock()
    EXAONETabularClassifier.from_pretrained("hf://user/custom.model", filename="w.safetensors", warmup=False)
    calls.download.assert_called_once_with("user/custom.model", "w.safetensors", revision=None, cache_dir=None)


@pytest.mark.parametrize("weights", ["", "hf://", "hf://user/repo/file.safetensors"])
def test_invalid_source_fails_without_download(load, weights):
    _, calls = load
    with pytest.raises(ValueError):
        EXAONETabularClassifier.from_pretrained(weights)
    calls.download.assert_not_called()


@pytest.mark.parametrize(("preset", "suffix"), [("base", "default"), ("fast", "fast")])
def test_public_checkpoint_offline_cache(tmp_path, monkeypatch, preset, suffix):
    """Use the actual Hub client to read a cached release without any network requests."""
    monkeypatch.delenv("EXAONETABULAR_REGRESSOR_WEIGHTS", raising=False)
    repo = tmp_path / "models--LG-AI-Research--EXAONE-Tabular"
    commit = "a" * 40
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(commit)
    snapshot = repo / "snapshots" / commit
    (snapshot / "v1.5").mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    weights = snapshot / "v1.5" / f"exaone-tabular-regressor-v1.5_{suffix}.safetensors"
    weights.touch()
    offline = partial(huggingface_hub.hf_hub_download, local_files_only=True)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    path, needs_warmup = loading.prepare_checkpoint(
        None,
        task="regression",
        preset=preset,
        filename=None,
        revision=None,
        cache_dir=tmp_path,
        device="cuda",
        max_vram_bytes=None,
        warmup=False,
        strict=False,
    )
    assert Path(path) == weights.resolve()
    assert not needs_warmup
