from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from unittest.mock import Mock

import pytest
import torch

from exaonetabular._inference import checkpoint, warmup
from exaonetabular._inference.common import ChunkAction
from exaonetabular._inference.device import resolve_device
from exaonetabular._inference.model import attention, cells, tokens
from exaonetabular._inference.planning.budget import MemoryBudget, Reading


def test_only_implicit_cuda_uses_current_device(monkeypatch):
    current = Mock(return_value=3)
    monkeypatch.setattr(torch.cuda, "current_device", current)
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cuda:0")) == torch.device("cuda:0")
    current.assert_not_called()
    assert resolve_device("cuda") == torch.device("cuda:3")
    current.assert_called_once_with()


@pytest.fixture
def cuda_stream(monkeypatch):
    stream = Mock()
    monkeypatch.setattr(torch.cuda, "device", lambda index: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda index: stream)
    warmup._warmup_kernels.cache_clear()
    yield stream
    warmup._warmup_kernels.cache_clear()


@pytest.mark.parametrize("fail", [False, True])
def test_warmup_preserves_concurrent_cpu_rng_progress(monkeypatch, cuda_stream, fail):
    before = torch.random.get_rng_state()
    reference = torch.Generator().set_state(before)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            def probe(device, regression):
                draw = pool.submit(torch.rand, 8).result(timeout=5)
                assert torch.equal(draw, torch.rand(8, generator=reference))

            monkeypatch.setattr(warmup, "_probe", probe)
            if fail:
                cuda_stream.synchronize.side_effect = RuntimeError("synchronization failed")
            with pytest.raises(RuntimeError, match="synchronization failed") if fail else nullcontext():
                warmup.warmup_kernels(regression=False, device="cuda:0")
        assert torch.equal(torch.random.get_rng_state(), reference.get_state())
    finally:
        torch.random.set_rng_state(before)


def test_concurrent_warmup_compiles_once(monkeypatch, cuda_stream):
    compiling, second_caller = Event(), Event()

    def probe(device, regression):
        compiling.set()
        assert second_caller.wait(5)

    def current_device():
        assert compiling.wait(5)
        second_caller.set()
        return 2

    prepare = Mock(side_effect=probe)
    monkeypatch.setattr(warmup, "_probe", prepare)
    monkeypatch.setattr(torch.cuda, "current_device", current_device)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(warmup.warmup_kernels, device="cuda:2", regression=False)
        warmup.warmup_kernels(regression=False)
        first.result(timeout=5)
    prepare.assert_called_once_with(torch.device("cuda:2"), False)
    cuda_stream.synchronize.assert_called_once_with()


@pytest.fixture
def cpu_kernel(monkeypatch):
    """Run the cell and record paths on CPU without a CUDA allocator or GPU launch."""
    budget = MemoryBudget(1 << 30, lambda: Reading(1 << 30, 0, 0))
    monkeypatch.setattr(warmup, "device_budget", lambda device: budget)
    monkeypatch.setattr(cells, "work_tile_limit", lambda device: budget.cap)
    kernel = Mock()
    monkeypatch.setattr(cells, "_kernel_state", {"module": kernel, "usable": True})
    monkeypatch.setattr(
        cells, "_kernel_for", lambda X, d, **kwargs: kernel if cells._kernel_state["usable"] else None
    )
    return kernel


@pytest.mark.parametrize("regression", [False, True])
def test_probe_uses_checkpoint_roles_and_replays_without_labels(cpu_kernel, regression, monkeypatch):
    monkeypatch.setattr(warmup, "_probe_attention", Mock())
    roles = checkpoint._REGRESSION_ROLES if regression else checkpoint._ROLES
    before = torch.random.get_rng_state()
    warmup._probe(torch.device("cpu"), regression)
    assert torch.equal(before, torch.random.get_rng_state())

    params = cpu_kernel.prepare.call_args.args[0]
    assert params.value_weight.shape == roles["cell/value/weight"]
    assert params.label_weight.shape == roles["cell/label/weight"]
    assert params.row_tokens.shape == roles["row/tokens"]
    seen = set()
    tiles = cpu_kernel.tile_arguments.call_args_list
    for tile, launch in zip(tiles, cpu_kernel.launch.call_args_list, strict=True):
        y = tile.kwargs["y"]
        context = launch.kwargs["S"]
        X = launch.kwargs["X"]
        seen.add((context, X.shape[2], y is None))
        assert launch.kwargs["labelled"] == (0 if y is None else context)
        if y is not None:
            assert X.shape[1] > context
            assert y.shape == (X.shape[0], context)
            assert y.dtype == (torch.float32 if regression else torch.int64)
    assert seen == {(s, f, replay) for s in (32, 33) for f in (16, 17) for replay in (False, True)}


def test_probe_tracks_changed_embedding_and_row_tokens(monkeypatch, cpu_kernel):
    pytest.importorskip("triton")
    from exaonetabular._inference.model import _cells_triton

    monkeypatch.setattr(warmup, "_probe_attention", Mock())
    monkeypatch.setattr(checkpoint, "_E", checkpoint._E // 2)
    monkeypatch.setattr(checkpoint, "_T", checkpoint._T + 1)
    monkeypatch.setattr(checkpoint, "_C", checkpoint._E // checkpoint._HR)
    monkeypatch.setattr(checkpoint, "_D", checkpoint._E * checkpoint._T)
    monkeypatch.setattr(checkpoint, "_ROLES", checkpoint._role_table())
    cpu_kernel.prepare.side_effect = _cells_triton.prepare
    cpu_kernel.tile_arguments.side_effect = _cells_triton.tile_arguments
    warmup._probe(torch.device("cpu"), regression=False)

    rows, width = checkpoint._ROLES["row/tokens"]
    assert cpu_kernel.tile_arguments.called
    for call in cpu_kernel.launch.call_args_list:
        prepared, tile = call.args
        assert prepared.E == width
        assert tile.zone.stride(1) == (call.kwargs["X"].shape[2] + rows) * width


def test_failed_warmup_preserves_kernel_and_inference_can_fall_back(cpu_kernel):
    device = torch.device("cpu")
    cpu_kernel.launch.side_effect = RuntimeError("compile failed")
    with pytest.raises(RuntimeError, match="compile failed"):
        warmup._probe(device, regression=False)
    assert cells._kernel_state["usable"] is True

    params, _, _ = checkpoint.warmup_parameters(device, regression=False)
    state = cells.embed(
        params, torch.zeros(1, 3, 2), torch.zeros(1, 2, dtype=torch.int64),
        torch.zeros(1, 2, dtype=torch.bool), 2,
        action=ChunkAction.DIRECT, budget=warmup.device_budget(device),
    )
    assert cpu_kernel.launch.call_count == 2
    assert cells._kernel_state["usable"] is False
    assert torch.isfinite(state.buffer).all()


def test_one_attention_layer_follows_checkpoint_dimensions(cpu_kernel, monkeypatch):
    # Change the architecture coherently, including the input width of the context block.
    monkeypatch.setattr(checkpoint, "_E", checkpoint._E // 2)
    monkeypatch.setattr(checkpoint, "_C", checkpoint._E // checkpoint._HR)
    monkeypatch.setattr(checkpoint, "_D", checkpoint._E * checkpoint._T)
    monkeypatch.setattr(checkpoint, "_ROLES", checkpoint._role_table())
    monkeypatch.setattr(warmup._attention_kernels, "HAVE_TRITON", True)
    monkeypatch.setattr(tokens, "_tile_bytes", lambda limit, device: 1 << 30)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())

    seen = []
    entry = object()

    def evaluate(block, query, context, **kwargs):
        assert query.shape[-1] == block.width
        seen.append((block.width, block.scaling))
        if context is entry:
            assert query.shape[1] == 1
        return query

    project = Mock(return_value=entry)
    monkeypatch.setattr(attention.Block, "evaluate", evaluate)
    monkeypatch.setattr(attention.Block, "project_context", project)
    warmup._probe(torch.device("cpu"), regression=False)
    project.assert_called_once()
    assert project.call_args.args[0].shape[-1] == checkpoint._D
    assert seen == [
        (checkpoint._E, attention.Scaling.LOG),
        (checkpoint._E, attention.Scaling.NONE),
        (checkpoint._E, attention.Scaling.GATED_LOG),
        (checkpoint._D, attention.Scaling.LOG),
    ]


def test_missing_attention_kernels_fail_warmup_without_disabling_cells(cpu_kernel, monkeypatch):
    monkeypatch.setattr(warmup._attention_kernels, "HAVE_TRITON", False)
    with pytest.raises(RuntimeError, match="Triton attention"):
        warmup._probe(torch.device("cpu"), regression=False)
    assert cells._kernel_state["usable"] is True
