from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from exaonetabular._inference.common import (
    ChunkAction, Counters, FailureKey, Guard, HardwareFacts, Stage, SummaryKey, TokenState, UnitBatchState,
)
from exaonetabular._inference.model import cells, context, tokens
from exaonetabular._inference.model.runner import PassRunner
from exaonetabular._inference.planning import peak, request_req, tile
from exaonetabular._inference.planning.budget import FallbackReason, MemoryBudget, Reading, Requirement, ResourceError


def test_kddcup09_appetency_row_projection(monkeypatch):
    """Repeat 2, fold 2. Reproduce the projection guard without allocating its workspace."""
    mib = 1 << 20
    free = round(16_258.1 * mib)
    budget = MemoryBudget(96 << 30, lambda: Reading(free, 0, 0))
    requirement = Requirement(round(15_755.5 * mib))
    assert budget.usable() == free - 512 * mib
    assert not budget.fits(requirement)
    with pytest.raises(ResourceError) as refused:
        budget.guard(requirement, Guard.ROW_PROJECTION)
    assert round(refused.value.physical_room / mib, 1) == 15_746.1

    buffer = torch.empty(()).expand(11, 33_334, 4, 256)
    state = TokenState(buffer, column_extra=0, row_tokens=4)
    params = SimpleNamespace(row_gain=torch.ones(256))
    monkeypatch.setattr(torch.nn.functional, "rms_norm", Mock(return_value=buffer))
    summary = {}
    tokens.row_projection(params, state, (0, state.rows), budget=budget, summary=summary)
    assert round(summary[SummaryKey.REQUIRED_BYTES] / mib, 1) == 15_755.5
    assert SummaryKey.ROW_PROJECTION_REFUSALS not in summary
    assert not budget.fits(requirement)


@pytest.mark.parametrize("free", [43, 44])
def test_row_projection_execution_boundary(free):
    budget = MemoryBudget(200, lambda: Reading(free, 0, 0))
    params = SimpleNamespace(row_gain=torch.ones(1))
    state = TokenState(torch.ones(1, 1, 1, 1), column_extra=0, row_tokens=1)
    summary = {}
    if free == 43:
        with pytest.raises(ResourceError, match=Guard.ROW_PROJECTION) as refused:
            tokens.row_projection(params, state, (0, 1), budget=budget, summary=summary)
        assert refused.value.physical_room == free
        assert summary[SummaryKey.ROW_PROJECTION_REFUSALS][0]["first_bytes"] == 44
    else:
        result = tokens.row_projection(params, state, (0, 1), budget=budget, summary=summary)
        assert result.shape == (1, 1, 1)
        assert SummaryKey.ROW_PROJECTION_REFUSALS not in summary
    assert summary[SummaryKey.REQUIRED_BYTES] == 44


@pytest.mark.parametrize(
    "cap, reading, floor, other",
    [
        pytest.param(200, Reading(100, 0, 0), 0, 0, id="physical"),
        pytest.param(200, Reading(200, 10, 10, limit=110), 0, 0, id="allocator"),
        pytest.param(110, Reading(200, 10, 10, limit=200), 0, 0, id="max_vram_bytes"),
        pytest.param(200, Reading(110, 0, 0), 10, 0, id="floor"),
        pytest.param(200, Reading(110, 0, 0), 0, 10, id="other"),
    ],
)
def test_execution_preserves_hard_limits(cap, reading, floor, other):
    budget = MemoryBudget(cap, lambda: reading, floor=floor).for_execution()
    budget.guard(Requirement(100, other), Guard.ROW_PROJECTION)
    with pytest.raises(ResourceError) as refused:
        budget.guard(Requirement(101, other), Guard.ROW_PROJECTION)
    assert refused.value.stage == Guard.ROW_PROJECTION
    assert refused.value.needed == 101


def test_fit_execution_rechecks_live_memory_after_context_planning():
    need = request_req.pipeline_fit_requirement(1, 1, 1)
    read = Mock(side_effect=[Reading(need.total, 0, 0), Reading(need.total - 1, 0, 0)])
    frozen = MemoryBudget(1 << 30, read).freeze(Reading(1 << 30, 0, 0))
    request_req.guard_pipeline_fit(frozen, 1, 1, 1)
    with pytest.raises(ResourceError, match="pipeline fit"):
        request_req.guard_pipeline_fit(frozen, 1, 1, 1)
    assert frozen.frozen_total == 1 << 30
    assert frozen.margin == 512 << 20


def test_model_load_still_reserves_margin():
    weights = SimpleNamespace(tensors={"w": torch.ones(1)})
    budget = MemoryBudget(1 << 30, lambda: Reading(128 << 20, 0, 0))
    with pytest.raises(ResourceError, match="model load"):
        request_req.guard_model_load(budget, weights)


def test_tile_selection_keeps_margin_even_for_one_item():
    budget = MemoryBudget(200, lambda: Reading(100, 0, 0), margin=20)
    cells._test(budget, {}, 100, Guard.CELL_ROWS)
    assert cells._fit(budget, {}, 10, 10, Guard.CELL_ROW_TILE) == 8
    with pytest.raises(ResourceError, match=Guard.CELL_ROW_TILE):
        cells._fit(budget, {}, 1, 81, Guard.CELL_ROW_TILE)


@pytest.mark.parametrize("after", [99, 100])
def test_execution_rechecks_after_releasing_cache(after):
    release = Mock()
    read = Mock(side_effect=[Reading(80, 40, 20), Reading(after, 20, 20)])
    budget = MemoryBudget(120, read, release=release).for_execution()
    if after < 100:
        with pytest.raises(ResourceError):
            budget.guard(Requirement(100), Guard.PASS_INPUTS)
    else:
        budget.guard(Requirement(100), Guard.PASS_INPUTS)
    release.assert_called_once_with()
    assert read.call_count == 2


@pytest.mark.parametrize("attention", [False, True])
def test_reused_tile_refusal_keeps_the_decision_budget(monkeypatch, attention):
    state = UnitBatchState(sub_batch=1, reference_total=110)
    read = Mock(side_effect=[Reading(100, 0, 0), Reading(150, 0, 0)])
    budget = MemoryBudget(200, read, margin=20)
    dims = SimpleNamespace(context_blocks=(SimpleNamespace(W=64),), context_element_size=2)
    head = peak.RemainingRecord(75 if attention else 85, peak.RemainingKind.HEAD, None, 1)
    estimates = [head]
    if attention:
        estimates.insert(0, peak.RemainingRecord(160, peak.RemainingKind.ATTENTION, 0, 1))
        block = peak.PeakRecord(160, 128, 128, 0, peak.LimitingPhase.PHASE_1)
        monkeypatch.setattr(peak, "block_peak_for", Mock(return_value=block))
    monkeypatch.setattr(peak, "largest_remaining_for", Mock(side_effect=estimates))
    summary = {}
    with pytest.raises(ResourceError) as refused:
        tile.decide_sub_batch(
            model=SimpleNamespace(device="cpu", dims=dims), budget=budget, state=state,
            chunk=tile.ChunkRecord(), summary=summary, holder=SimpleNamespace(buffers=[]),
            context_size=1, units=1, projected_rows=1, row_width=1, chunk_sizes=[1, 1],
            chunk_index=1, row_range=(1, 2), action=ChunkAction.REPLAY, hardware=HardwareFacts(80, 8 << 20),
        )
    assert refused.value.needed == (128 if attention else 85)
    available = 100 if attention else 80
    assert summary[SummaryKey.REFUSAL][SummaryKey.AVAILABLE_BYTES] == available
    runner = object.__new__(PassRunner)
    runner._note_failure(refused.value, None, summary, state, budget, True)
    failure = summary[SummaryKey.FAILURE]
    assert failure[FailureKey.AVAILABLE_BYTES] == summary[SummaryKey.AVAILABLE_BYTES] == available
    assert failure[FailureKey.FREE_BYTES] == 100
    read.assert_called_once_with()
    if attention:
        assert failure[FailureKey.MARGIN_DRIFT] == 10
        assert failure[SummaryKey.BASIS] == FallbackReason.LOWER_BOUND.value
        assert failure[SummaryKey.ATTENTION_UPPER_BYTES] == 160
        assert failure[SummaryKey.ATTENTION_MINIMUM_BYTES] == 128
    else:
        assert failure[FailureKey.STAGE] == Stage.HEAD
        assert failure[FailureKey.MARGIN_DRIFT] == 0
        assert SummaryKey.BASIS not in failure


def test_attention_still_applies_grant_and_fallback():
    budget = MemoryBudget(200, lambda: Reading(100, 0, 0), margin=20)
    state = UnitBatchState(sub_batch=1, reference_total=105)
    ctx = context.ContextPass(budget=budget, unit_batch=state, provider=Mock(), anchored=budget.grant(105))
    summary = {SummaryKey.STAGE: Stage.CONTEXT}
    context._ordinary_guard(ctx, summary, Guard.CONTEXT_LABEL, 100)
    assert ctx.anchored.usable() == 85
    minimum = Mock(return_value=60)
    context._attention_guard(ctx, summary, Guard.CONTEXT_DIRECT, 85, minimum)
    minimum.assert_not_called()
    context._attention_guard(ctx, summary, Guard.CONTEXT_DIRECT, 86, minimum)
    minimum.assert_called_once_with()
    assert summary[SummaryKey.BASIS] == FallbackReason.LOWER_BOUND.value
    assert summary[SummaryKey.COUNTERS][Counters.ANCHORED_RECHECKS] == 1
    with pytest.raises(ResourceError) as refused:
        context._attention_guard(ctx, summary, Guard.CONTEXT_DIRECT, 120, lambda: 101)
    runner = object.__new__(PassRunner)
    runner._note_failure(refused.value, ctx, summary, state, budget, True)
    failure = summary[SummaryKey.FAILURE]
    assert failure[FailureKey.AVAILABLE_BYTES] == 100
    assert failure[FailureKey.MARGIN_DRIFT] == 5
    assert failure[SummaryKey.ATTENTION_UPPER_BYTES] == 120
    assert failure[SummaryKey.ATTENTION_MINIMUM_BYTES] == 101
    assert failure[SummaryKey.BASIS] == FallbackReason.LOWER_BOUND.value
