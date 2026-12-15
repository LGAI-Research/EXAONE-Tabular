"""CPU predictor with real preprocessing and a stand-in for the CUDA network."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from exaonetabular._inference import checkpoint
from exaonetabular._inference.model import runner
from exaonetabular._inference.model.records import ContextRecord
from exaonetabular._inference.planning import budget, peak
from exaonetabular._inference.predictor import Predictor, PredictorConfig


@pytest.fixture
def predictor(monkeypatch):
    """Supply the checkpoint dimensions and resource readings without allocating CUDA weights."""
    free = 32 << 30
    memory = budget.MemoryBudget(free, lambda: budget.Reading(free, 0, 0))
    monkeypatch.setattr(budget, "device_budget", lambda *args, **kwargs: memory)
    monkeypatch.setattr(budget, "host_free_bytes", lambda: free)
    monkeypatch.setattr(peak, "_facts", lambda device: (80, 8 << 20))
    monkeypatch.setattr(checkpoint, "attach", lambda *args: None)

    def network(bundle):
        calls = []

        def scores(query):
            return query.mean(-1, keepdim=True) * torch.linspace(-1, 1, bundle.dims.class_capacity)

        def run_full(x, labels, flags, *, unit_keys, build, **kwargs):
            built = None
            if build:
                built = tuple(ContextRecord(labels.shape[1]) for _ in unit_keys)
                calls.append(("build", tuple(unit_keys), built))
            else:
                calls.append(("direct", tuple(unit_keys), None))
            return runner.PassResult(scores(x[:, labels.shape[1]:]), built)

        def run_replay(x, records, *, unit_keys, **kwargs):
            calls.append(("replay", tuple(unit_keys), tuple(records)))
            return scores(x)

        return SimpleNamespace(run_full=run_full, run_replay=run_replay, calls=calls)

    monkeypatch.setattr(runner, "PassRunner", network)

    def make(regression=False, keep_context=False, *, members=3, adaptive_ensemble=True):
        config = PredictorConfig(
            members=members, keep_context=keep_context, high_precision=True, adaptive_ensemble=adaptive_ensemble
        )
        settings = checkpoint.validate_settings(
            {"generation": "v2", "size": "large", "class_capacity": 0 if regression else 10}
        )
        dims = checkpoint._describe(settings).stage_dims(config.precision)
        return Predictor(SimpleNamespace(device="cpu", dims=dims), "cpu", config)

    return make


@pytest.fixture
def features():
    # A constant column drops out, so the input and member widths differ.
    x = np.arange(22, dtype=np.float64)
    return np.column_stack((x, x**2, np.ones_like(x)))
