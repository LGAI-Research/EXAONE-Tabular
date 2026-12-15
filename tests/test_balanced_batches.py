from dataclasses import replace
from unittest.mock import Mock, call

import pytest

from exaonetabular._inference import checkpoint
from exaonetabular._inference.common import ChunkAction, PrecisionConfig, ReuseMode
from exaonetabular._inference.planning import plan, request_req, stage_req
from exaonetabular._inference.planning.budget import MemoryBudget, Reading, Requirement


def _budget(cap):
    return MemoryBudget(cap, lambda: Reading(cap, 0, 0), margin=0)


def _providers():
    return plan.PlannerProviders(
        host_free=lambda: 1 << 30,
        empty_cache=lambda: None,
        query_requirement=lambda *_: Requirement(0),
        model_requirement=lambda s, q, f, b, build: Requirement(q * f * b),
        replay_requirement=lambda q, k, members, n: (0, Requirement(q * len(members))),
        layer_sizes=lambda *_: (),
        host_cache=lambda *_: (0, 0),
    )


def _probe(members, words, has_records, *, rows=1, fitting=False, providers=None):
    providers = providers or _providers()
    return plan._RequestProbe(
        rows=rows,
        size=1,
        columns=8,
        members=members,
        width=8,
        code_words=words,
        has_records=has_records,
        fitting=fitting,
        snapshot=plan.take_snapshot(_budget(1024), providers),
        host=providers.host_free(),
        providers=providers,
    )


@pytest.mark.parametrize("has_records", [False, True])
def test_all_member_counts_and_limits(has_records):
    for n in range(1, 65):
        probe = _probe(n, 1, has_records)
        for limit in range(1, 65):
            batches = plan.enumerate_unit_batches(limit, 1, n, 1)
            assert [u for batch in batches for u in batch] == [(i, 0) for i in range(n)]
            sizes = [len(batch) for batch in batches]
            assert len(sizes) == (n + limit - 1) // limit
            assert max(sizes) <= limit
            assert max(sizes) - min(sizes) <= 1
            assert sizes == sorted(sizes, reverse=True)
            items = [(len(b), 0, tuple(i for i, _ in b) if has_records else None) for b in batches]
            assert probe._items(limit, 1) == list(dict.fromkeys(items))


def test_balanced_windows_repeat_for_each_word_block():
    # 73 classes need nine words. The last block has a single word.
    assert plan.enumerate_unit_batches(11, 4, 16, 9) == [
        [(i, k) for k in words for i in range(start, start + 8)]
        for words in [range(4), range(4, 8), range(8, 9)]
        for start in (0, 8)
    ]


def test_regression_host_estimate_uses_balanced_batch(monkeypatch):
    split = Mock(wraps=plan.split_chunks)
    monkeypatch.setattr(plan, "split_chunks", split)
    host = Mock(return_value=0)
    providers = replace(_providers(), request_host_bytes=host)
    probe = _probe(16, 1, False, rows=2, providers=providers)
    assert probe(1, 15, 1)
    split.assert_called_once_with(16, 15)
    host.assert_called_once_with(2, 1, 8, 8)


@pytest.mark.parametrize("rows,fitting,build", [(1, True, True), (2, False, True), (1, False, False)])
def test_uncached_model_estimates_include_last_word_block(rows, fitting, build):
    providers = _providers()
    model = Mock(wraps=providers.model_requirement)
    replay = Mock(wraps=providers.replay_requirement)
    providers = replace(providers, model_requirement=model, replay_requirement=replay)
    probe = _probe(16, 9, False, rows=rows, fitting=fitting, providers=providers)
    assert probe(1, 11, 4)
    assert model.call_args_list == [call(1, 1, 8, 32, build), call(1, 1, 8, 8, build)]
    replay.assert_not_called()


def test_reuse_estimates_across_limits_with_the_same_batches():
    providers = _providers()
    model = Mock(wraps=providers.model_requirement)
    replay = Mock(wraps=providers.replay_requirement)
    query = Mock(wraps=providers.query_requirement)
    providers = replace(providers, model_requirement=model, replay_requirement=replay, query_requirement=query)
    probe = _probe(8, 9, True, providers=providers)
    assert probe(1, 5, 4)
    assert probe(1, 4, 4)
    query.assert_called_once_with(1, 8, 8)
    model.assert_called_once_with(1, 1, 8, 16, True)
    assert replay.call_args_list == [call(1, 8, (0, 1, 2, 3), 1), call(1, 8, (4, 5, 6, 7), 1)]


@pytest.mark.parametrize(
    "has_records,fitting,chunks,action",
    [
        (False, False, 1, ChunkAction.DIRECT),
        (False, False, 2, ChunkAction.BUILD),
        (False, True, 1, ChunkAction.BUILD),
        (True, False, 2, ChunkAction.REPLAY),
        (True, False, 1, ChunkAction.REPLAY),
    ],
)
def test_chunk_action_uses_available_records(has_records, fitting, chunks, action):
    assert plan.chunk_action(has_records, fitting=fitting, chunks=chunks) is action


@pytest.mark.parametrize(
    "rows,cap,has_records,chunk,sizes",
    [
        (1, 11, False, 1, [8, 8]),
        (1, 7, True, 1, [6, 5, 5]),
        (1, 5, False, 1, [4, 4, 4, 4]),
        (1, 5, True, 1, [4, 4, 4, 4]),
        (13, 11, False, 11, [1] * 16),
    ],
)
def test_request_preserves_query_priority_and_respects_memory(rows, cap, has_records, chunk, sizes):
    request = plan.plan_request(
        rows=rows, context_size=1, columns=1, members=16, width=1, code_words=1,
        has_records=has_records, budget=_budget(cap), providers=_providers(),
    )
    assert request.chunk_rows == chunk
    batches = plan.enumerate_unit_batches(request.members_per_batch, request.code_words_per_batch, 16, 1)
    assert [len(batch) for batch in batches] == sizes
    assert all(chunk * len(batch) <= cap for batch in batches)


@pytest.mark.parametrize("host,sizes", [(18799, [6, 5, 5]), (18800, [8, 8]), (19000, [8, 8])])
def test_partial_regression_accounts_for_actual_member_window(host, sizes):
    # A window of eight needs 10,800 bytes for results and 8,000 for the layer cache.
    providers = replace(
        _providers(),
        host_free=lambda: host,
        layer_sizes=lambda *_: (1000,),
        request_host_bytes=lambda n, q, members, w: 10000 + 100 * members,
    )
    request = plan.plan_request(
        rows=2,
        row_cap=1,
        context_size=1,
        columns=1,
        members=16,
        width=1,
        code_words=1,
        has_records=False,
        budget=_budget(256 << 20),
        providers=providers,
    )
    batches = plan.enumerate_unit_batches(request.members_per_batch, request.code_words_per_batch, 16, 1)
    assert request.chunk_rows == 1
    assert [len(batch) for batch in batches] == sizes


@pytest.mark.parametrize("high_precision", [False, True])
@pytest.mark.parametrize("rows,width,members,words", [(33, 17, 16, 1), (8200, 5, 32, 8)])
def test_host_cache_tracks_stored_layers_and_reuse_boundary(high_precision, rows, width, members, words):
    settings = checkpoint.validate_settings({"generation": "v2", "size": "large", "class_capacity": 10})
    dims = checkpoint._describe(settings).stage_dims(PrecisionConfig.for_option(high_precision))
    sizes = stage_req.record_layer_sizes(dims, rows, width)
    stored, required = request_req.host_cache_requirement(rows, members, width, words, dims, dims.context_element_size)
    assert stored == sum(sizes) * members * words
    threshold = (required * 5 + 3) // 4
    for free, expected in [(threshold - 1, ReuseMode.PER_REQUEST), (threshold, ReuseMode.KEPT)]:
        host_cache = Mock(return_value=(stored, required))
        providers = replace(_providers(), host_free=lambda: free, host_cache=host_cache)
        decision = plan.decide_reuse_mode(
            keep_context=True, context_size=rows, members=members, width=width, code_words=words, providers=providers
        )
        assert decision.mode is expected
        host_cache.assert_called_once_with(rows, members, width, words)
