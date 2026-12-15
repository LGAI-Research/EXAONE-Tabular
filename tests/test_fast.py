"""Single Robust preprocessing, member draws and saved Fast predictors."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

from exaonetabular._inference.data import _pipeline_ops, pipeline, regression, table
from exaonetabular._inference.predictor import Predictor


@pytest.mark.parametrize("continuous", [False, True])
@pytest.mark.parametrize("columns", [None, 2])
def test_fast_matches_robust_plane(monkeypatch, continuous, columns):
    i = np.arange(271)
    frame = pd.DataFrame({
        0: i, 1: np.where(i % 13, np.sin(i), np.nan), 2: np.where(i % 7, i % 67, np.nan),
        3: 1, 4: np.where(i % 4, "red", "blue"), 5: i % 9, 6: np.nan, 7: i**2,
    })
    flags = np.array([0, 0, 1, 0, 1, 0, 0, 0], dtype=bool)
    device = torch.device("cpu")
    encoded = table.encode_fit(frame, flags, device)
    frame.iloc[3, 4] = "unknown"
    query = table.encode_query(frame.iloc[3:50].copy(), flags, encoded.categories, device)
    target = regression.standardize_pool(i**2, device)[1] if continuous else table.encode_labels(i % 13, device)
    rows = i[1::2] if columns else i

    def fit(option, batch):
        generator = torch.Generator().manual_seed(42)
        if continuous:
            regression.draw_signs(1, device, generator)
        pipe = pipeline.PreprocessingPipeline()
        view, = pipe.fit(
            encoded, target, members=1, generator=generator, options=(option,), cap=5,
            row_positions=[rows] if columns else None, columns_per_batch=batch,
        )
        return pipe, view, generator.get_state()

    # Draw exactly one member and gather plane 2 from the ordinary four-plane stack.
    full, before, rng = fit(3, None)
    reference = full.state_dict()
    reference["gather_index"] -= full.width
    full = pipeline.PreprocessingPipeline.from_state(reference, device)
    expected = full.transform(encoded)[0][rows]
    expected_query = full.transform(query)[0]

    for name in ("power_fit", "power_apply", "rank_fit", "rank_apply"):
        monkeypatch.setattr(_pipeline_ops, name, Mock(side_effect=AssertionError(name)))
    robust = Mock(wraps=_pipeline_ops.robust_apply)
    monkeypatch.setattr(_pipeline_ops, "robust_apply", robust)
    fast, view, after = fit(2, columns)
    assert [c.args[0].shape[0] for c in robust.call_args_list] == ([2, 2, 2, 1] if columns else [7])
    state = fast.state_dict()
    assert view.option == 2 and state["options"] == 1
    assert state["power"] is state["rank"] is None
    assert torch.equal(state["gather_index"], reference["gather_index"] - 2 * full.width)
    assert torch.equal(rng, after)
    for key, value in reference["decisions"].items():
        assert torch.equal(value, state["decisions"][key])
    assert torch.equal(before.labels, view.labels)
    assert torch.equal(before.categorical, view.categorical)
    assert before.origins == view.origins
    np.testing.assert_array_equal(before.classes, view.classes)
    torch.testing.assert_close(view.features, expected, atol=0, rtol=0, equal_nan=True)
    for pipe in (fast, pipeline.PreprocessingPipeline.from_state(state, device)):
        torch.testing.assert_close(pipe.transform(query)[0], expected_query, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("classes,words", [(0, 1), (2, 1), (11, 8)])
@pytest.mark.parametrize("keep", [False, True])
def test_fast_predict_and_restore(predictor, features, classes, words, keep):
    identity = predictor(not classes, keep, members=1, adaptive_ensemble=False)
    config = replace(identity.config, options=(2,))
    labels = np.arange(len(features)) % classes if classes else features[:, 0]
    fast = Predictor(identity.bundle, "cpu", config).fit(features, labels, [False] * 3)
    state = fast.export_state()
    assert state["format"] == 2 and fast.fit_summary["member_options"] == [2]
    restored = Predictor(identity.bundle, "cpu", config).import_state(state)
    assert restored.members == 1
    assert restored.record_count == fast.record_count == (words if keep else 0)
    np.testing.assert_array_equal(restored.predict(features), fast.predict(features))

    identity.fit(features, labels, [False] * 3)
    ordinary = identity.export_state()
    assert ordinary["views"][0]["option"] == 0 and ordinary["pipeline"]["robust"] is None
    previous = Predictor(identity.bundle, "cpu", identity.config).import_state(ordinary)
    np.testing.assert_array_equal(previous.predict(features), identity.predict(features))
    with pytest.raises(ValueError, match="Robust"):
        restored.import_state(ordinary)
    with pytest.raises(ValueError, match="Robust"):
        previous.import_state(state)


@pytest.mark.parametrize("damage", [
    "members", "view", "summary", "planes", "stats", "shape", "nan", "scale", "sigma", "index", "power", "rank",
])
def test_reject_corrupt_fast_state(predictor, features, damage):
    template = predictor(members=1, adaptive_ensemble=False)
    config = replace(template.config, options=(2,))
    fast = Predictor(template.bundle, "cpu", config).fit(features, np.arange(len(features)) % 2, [False] * 3)
    state = fast.export_state()
    pipe = state["pipeline"]
    if damage == "members":
        pipe["members"] = 2
    elif damage == "view":
        state["views"][0]["option"] = 0
    elif damage == "summary":
        state["fit_summary"]["member_options"] = [0]
    elif damage == "planes":
        pipe["options"] = 3
    elif damage == "stats":
        del pipe["robust"]
    elif damage == "shape":
        pipe["robust"][0] = pipe["robust"][0][:-1]
    elif damage == "nan":
        pipe["robust"][0][0] = float("nan")
    elif damage == "scale":
        pipe["robust"][1][0] = 0
    elif damage == "sigma":
        pipe["sigma"][0] = pipe["sigma"][0].expand(3, -1)
    elif damage == "index":
        pipe["gather_index"] += pipe["width"]
    else:
        pipe[damage] = pipe["std"]
    restored = Predictor(template.bundle, "cpu", config)
    with pytest.raises(ValueError, match="Robust"):
        restored.import_state(state)
    assert not restored.is_fitted


def test_one_row_missing_column_keeps_robust_nan_pair():
    data = table.encode_fit(pd.DataFrame([[np.nan, 7.0]]), [False, False], "cpu")
    pipe = pipeline.PreprocessingPipeline()
    pipe.fit(data, table.encode_labels(np.array([0]), "cpu"), members=1, generator=torch.Generator(), options=(2,))
    restored = pipeline.PreprocessingPipeline.from_state(pipe.state_dict(), "cpu")
    torch.testing.assert_close(restored.transform(data)[0], pipe.transform(data)[0], equal_nan=True)
