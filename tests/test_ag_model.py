import pickle

import pytest

pytest.importorskip("autogluon.tabular")

from exaonetabular.ag_model import EXAONETabularModel


class LivePredictor:
    def export_state(self):
        return {"context_size": 12, "records": {}}


def test_autogluon_model_pickle_restores_only_fitted_state(tmp_path):
    model = EXAONETabularModel(path=str(tmp_path), name="EXAONE", problem_type="binary")
    live = LivePredictor()
    prepared = object()
    model.model = live
    model._prepared = prepared

    restored = pickle.loads(pickle.dumps(model))

    assert isinstance(restored, EXAONETabularModel)
    assert restored.name == model.name
    assert restored.model == {"context_size": 12, "records": {}}
    assert restored._prepared is None
    assert restored.loader_outcomes == []
    assert model.model is live
    assert model._prepared is prepared


@pytest.mark.parametrize("operation", ["fit", "predict", "prepare"])
@pytest.mark.parametrize("fail", [False, True])
def test_restore_worker_threads(tmp_path, monkeypatch, operation, fail):
    """A lazy load can change the thread count during any of these operations."""
    from contextlib import nullcontext
    import torch

    model = EXAONETabularModel(path=str(tmp_path), name="EXAONE", problem_type="binary")
    initial = torch.get_num_threads()
    different = 1 if initial != 1 else 2

    def load(*args, **kwargs):
        torch.set_num_threads(different)
        if fail:
            raise RuntimeError("checkpoint unavailable")
        return object(), None

    monkeypatch.setattr(model, "_fit_wrapped", load)
    monkeypatch.setattr(model, "_predict_wrapped", load)
    monkeypatch.setattr(model, "_construct", load)
    model.model = {"context_size": 3}
    try:
        with pytest.raises(RuntimeError, match="checkpoint unavailable") if fail else nullcontext():
            if operation == "fit":
                model._fit(None, None)
            elif operation == "predict":
                model._predict_proba(None)
            else:
                model.prepare_for_inference()
        assert torch.get_num_threads() == initial
    finally:
        torch.set_num_threads(initial)
