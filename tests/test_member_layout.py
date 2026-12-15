"""Fit, restore and predict with real preprocessing and a CPU stand-in for the network."""

import numpy as np
import pytest
import torch

from exaonetabular import EXAONETabularClassifier, EXAONETabularRegressor
from exaonetabular._inference import checkpoint
from exaonetabular._inference.common import ChunkAction
from exaonetabular._inference.data import codes, pipeline
from exaonetabular._inference.model import cells
from exaonetabular._inference.model.records import RecordReader, RecordWriter
from exaonetabular._inference.planning import budget, plan


@pytest.mark.parametrize("classes,words", [(0, 1), (10, 1), (11, 8)])
def test_round_trip_member_layout(predictor, features, classes, words):
    estimator = EXAONETabularClassifier if classes else EXAONETabularRegressor
    labels = np.arange(len(features)) % classes if classes else features[:, 0]
    original = predictor(regression=not classes)
    model = estimator._from_predictor(original).fit(features, labels)
    state = original.export_state()
    assert state["format"] == 2
    assert state["member_shapes"] == [(len(features), 2)] * original.members
    assert all((table is None) == (words == 1) for table in state["code_tables"])

    restored = predictor(regression=not classes).import_state(state)
    for fitted in (original._require_fitted(), restored._require_fitted()):
        assert fitted.width == fitted.pipeline.member_width == 2
        assert fitted.code_words == words
        assert not fitted.records
    other = estimator._from_predictor(restored)
    assert other.n_features_in_ == model.n_features_in_ == 3
    query = features[:5]
    if classes:
        np.testing.assert_array_equal(other.classes_, model.classes_)
        np.testing.assert_array_equal(other.predict_proba(query), model.predict_proba(query))
    np.testing.assert_array_equal(other.predict(query), model.predict(query))
    with pytest.raises(ValueError, match="fitted-state format"):
        predictor(regression=not classes).import_state(dict(state, format=1))


def test_fit_and_restore_share_pipeline_cap(monkeypatch, predictor, features):
    labels = np.arange(len(features)) % 2
    previous = predictor()
    EXAONETabularClassifier._from_predictor(previous).fit(features, labels)
    wider = previous.export_state()

    monkeypatch.setattr(pipeline, "COLUMN_CAP", 1)
    original = predictor()
    model = EXAONETabularClassifier._from_predictor(original).fit(features, labels)
    state = original.export_state()
    assert state["member_shapes"] == [(len(features), 1)] * original.members
    restored = EXAONETabularClassifier._from_predictor(predictor().import_state(state))
    np.testing.assert_array_equal(restored.predict_proba(features), model.predict_proba(features))
    with pytest.raises(ValueError, match="invalid pipeline layout"):
        predictor().import_state(wider)


@pytest.mark.parametrize("bad_table", [False, True])
def test_fit_rejects_inconsistent_generated_layout(monkeypatch, predictor, features, bad_table):
    if bad_table:
        draw = codes.draw_table
        monkeypatch.setattr(codes, "draw_table", lambda *args: draw(*args)[:-1])
        error = "code table shape"
    else:
        fit = pipeline.PreprocessingPipeline.fit

        def narrow_member(*args, **kwargs):
            views = fit(*args, **kwargs)
            views[1] = views[1]._replace(features=views[1].features[:, :-1])
            return views

        monkeypatch.setattr(pipeline.PreprocessingPipeline, "fit", narrow_member)
        error = "member view 1"
    original = predictor()
    with pytest.raises(ValueError, match=error):
        EXAONETabularClassifier._from_predictor(original).fit(features, np.arange(len(features)) % 11)
    assert not original.is_fitted


@pytest.mark.parametrize("damage", ["width", "pipeline", "flags", "words", "all_words", "missing", "classes"])
def test_import_checks_member_data_against_shared_layout(predictor, features, damage):
    original = predictor()
    EXAONETabularClassifier._from_predictor(original).fit(features, np.arange(len(features)) % 11)
    state = original.export_state()
    view = state["views"][1]
    tables = state["code_tables"]
    if damage == "width":
        view["features"] = view["features"][:, :-1]
    elif damage == "pipeline":
        state["pipeline"]["width_member"] += 1
    elif damage == "flags":
        view["categorical"] = view["categorical"][:-1]
    elif damage == "words":
        tables[1] = tables[1][:-1]
    elif damage == "all_words":
        state["code_tables"] = [table[:-1] for table in tables]
    elif damage == "missing":
        tables[1] = None
    else:
        tables[1] = tables[1][:, :-1]
    other = predictor()
    with pytest.raises(ValueError, match="member view|code table shape"):
        other.import_state(state)
    assert not other.is_fitted


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("categorical", [False, True])
def test_cell_value_projection_survives_replay(mixed, categorical):
    # These adjacent FP16 inputs and their mean (-100) must all receive Wx + b.
    params = checkpoint._cell_parameters(lambda role: torch.zeros(checkpoint._ROLES[role]))
    params.value_weight[:, 0] = 2
    params.value_bias.fill_(3)
    params.missing_weight[:, 0] = -5
    params.label_weight[:, 0] = 7
    # The zero-frequency cosine bank identifies the type of the cached column.
    frequencies = params.numeric_frequencies.shape[1]
    params.numeric_weight[:, frequencies] = 1
    params.categorical_weight[:, frequencies] = -1

    query = torch.tensor([-100.0625, -100.0, -99.9375, float("nan")]).view(1, -1, 1)
    x = torch.cat([query, query], dim=1)
    rows = query.shape[1]
    labels = torch.zeros(1, rows, dtype=torch.long)
    flags = torch.tensor([[categorical]])
    memory = budget.MemoryBudget(1 << 30, lambda: budget.Reading(1 << 30, 0, 0))
    options = dict(budget=memory, work_tile_bytes=memory.cap, mixed=mixed)
    inputs = (params, x, labels, flags, rows)
    direct = cells.embed(*inputs, action=ChunkAction.DIRECT, **options)
    expected = torch.tensor([-197.125, -197.0, -196.875, -202.0])[:, None]
    expected += params.value_weight.shape[1] * (-1 if categorical else 1)
    actual = direct.column_view[0, 0, -rows:]
    assert torch.equal(actual, expected.expand_as(actual))
    assert torch.equal(direct.column_view[0, 0, -2 * rows : -rows], actual + 7)

    writer = RecordWriter(1, x.device, rows)
    built = cells.embed(*inputs, action=ChunkAction.BUILD, sink=writer, **options)
    writer.finish()
    assert torch.equal(built.buffer, direct.buffer)
    reader = RecordReader(writer.records, x.device)
    (_, fields), = reader.replay()
    stored = cells.CellStatistics(*fields)
    assert torch.equal(stored.flags, flags)
    replay = cells.embed(params, query, None, None, rows, action=ChunkAction.REPLAY, stored=stored, **options)
    reader.finish()
    assert torch.equal(replay.column_view[0, 0, -rows:], actual)


def test_restore_replays_all_records_from_the_first_chunk(predictor, features):
    labels = np.arange(len(features)) % 11
    query = features[:5]
    units = tuple((i, k) for k in range(8) for i in range(3))
    direct = EXAONETabularClassifier._from_predictor(predictor()).fit(features, labels)
    expected = direct.predict_proba(query)
    original = predictor(keep_context=True)
    EXAONETabularClassifier._from_predictor(original).fit(features, labels)
    state = original.export_state()
    for record in state["records"].values():
        assert set(record) == {"context_size", "layers"}
    restored = predictor(keep_context=True).import_state(state)
    for saved in (original, restored):
        assert saved.record_count == len(units)
        fitted = saved._require_fitted()
        cached = tuple(fitted.records[unit] for unit in units)
        calls = saved._runner.calls
        calls.clear()
        model = EXAONETabularClassifier._from_predictor(saved)
        actual = model.predict_proba(query, batch_rows=2)
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-6)
        np.testing.assert_array_equal(model.predict_proba(query), expected)
        assert calls == [("replay", units, cached)] * 4


@pytest.mark.parametrize("keep_context", [False, True])
@pytest.mark.parametrize("batch_size,words", [(2, 8), (3, 4)])
def test_batches_replay_only_their_own_records(monkeypatch, predictor, features, keep_context, batch_size, words):
    labels = np.arange(len(features)) % 11
    query = features[:5]
    direct = EXAONETabularClassifier._from_predictor(predictor()).fit(features, labels)
    expected = direct.predict_proba(query)
    plan_request = plan.plan_request

    def split_units(**kwargs):
        return plan_request(**kwargs)._replace(members_per_batch=batch_size, code_words_per_batch=words)

    monkeypatch.setattr(plan, "plan_request", split_units)
    original = predictor(keep_context=keep_context)
    model = EXAONETabularClassifier._from_predictor(original).fit(features, labels)
    batches = [tuple(b) for b in plan.enumerate_unit_batches(batch_size, words, 3, 8)]
    calls = original._runner.calls
    assert [(action, keys) for action, keys, _ in calls] == ([("build", b) for b in batches] if keep_context else [])
    kept = [entry[2] for entry in calls]
    previous = set()
    for _ in range(2):
        calls.clear()
        actual = model.predict_proba(query, batch_rows=2)
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-6)
        assert len(calls) == 3 * len(batches)
        for i, batch in enumerate(batches):
            records = kept[i] if keep_context else calls[3 * i][2]
            assert len(records) == len(batch)
            if not keep_context:
                assert previous.isdisjoint(records)
                previous.update(records)
            first = "replay" if keep_context else "build"
            assert calls[3 * i : 3 * i + 3] == [
                (first, batch, records), ("replay", batch, records), ("replay", batch, records)
            ]
    if not keep_context:
        calls.clear()
        np.testing.assert_allclose(model.predict_proba(query), expected, atol=1e-7, rtol=1e-6)
        assert calls == [("direct", b, None) for b in batches]
        assert original.record_count == 0


@pytest.mark.parametrize("damage", ["extra_field", "missing_field", "missing", "member", "word", "negative"])
def test_reject_damaged_records_on_import(predictor, features, damage):
    original = predictor(keep_context=True)
    EXAONETabularClassifier._from_predictor(original).fit(features, np.arange(len(features)) % 11)
    state = original.export_state()
    cached = state["records"]
    if damage == "extra_field":
        cached[1, 2]["extra"] = True
    elif damage == "missing_field":
        del cached[1, 2]["layers"]
    elif damage == "missing":
        del cached[1, 2]
    else:
        key = {"member": (3, 0), "word": (0, 8), "negative": (-1, 0)}[damage]
        cached[key] = cached.pop((1, 2))
    other = predictor(keep_context=True)
    with pytest.raises(ValueError, match="invalid context record fields|exactly one context record"):
        other.import_state(state)
    assert not other.is_fitted
