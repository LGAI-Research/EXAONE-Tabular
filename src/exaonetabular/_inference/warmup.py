"""Compile inference kernels on synthetic inputs without loading a checkpoint."""

from __future__ import annotations

import os
import threading
from functools import cache

import torch

from exaonetabular._inference.checkpoint import warmup_parameters
from exaonetabular._inference.common import BudgetLike, ChunkAction, TokenState
from exaonetabular._inference.device import resolve_device
from exaonetabular._inference.model import _attention_kernels, attention, cells, tokens
from exaonetabular._inference.model.params import CellParameters, TokenParameters
from exaonetabular._inference.model.records import RecordReader, RecordWriter
from exaonetabular._inference.planning.budget import device_budget

__all__ = ["warmup_kernels"]

_LOCK = threading.Lock()


def warmup_kernels(*, regression: bool, device: torch.device | str = "cuda") -> None:
    """Warm one CUDA device once per process and model type."""
    target = resolve_device(device)
    if target.type != "cuda" or target.index is None:
        raise ValueError("Kernel warm-up requires a CUDA device")
    # A cache alone permits concurrent misses to compile the same kernels twice.
    with _LOCK:
        _warmup_kernels(os.getpid(), target.index, regression)


@cache
def _warmup_kernels(pid: int, device_index: int, regression: bool) -> None:
    # Restoring global RNG state would rewind draws made by other threads.
    with torch.cuda.device(device_index), torch.no_grad():
        _probe(torch.device("cuda", device_index), regression)
        torch.cuda.current_stream(device_index).synchronize()


def _probe(device: torch.device, regression: bool) -> None:
    budget = device_budget(device)
    cell, token, context = warmup_parameters(device, regression=regression)
    state, rows = _probe_cells(cell, device, regression, budget)
    _probe_attention(token, context, state, rows, budget)


def _probe_cells(
    params: CellParameters,
    device: torch.device,
    regression: bool,
    budget: BudgetLike,
) -> tuple[TokenState, int]:
    label_dtype = torch.float32 if regression else torch.int64

    # Cross aligned and unaligned context lengths and feature counts.
    for rows in (32, 33):
        labels = torch.zeros((1, rows), dtype=label_dtype, device=device)
        for width in (16, 17):
            X = torch.zeros((1, rows + 1, width), dtype=torch.float32, device=device)
            flags = torch.zeros((1, width), dtype=torch.bool, device=device)
            writer = RecordWriter(1, device, rows)
            try:
                state = cells.embed(
                    params, X, labels, flags, rows, action=ChunkAction.BUILD,
                    budget=budget, sink=writer, require_kernel=True,
                )
            finally:
                writer.finish()

            query = torch.zeros((1, 1, width), dtype=torch.float32, device=device)
            reader = RecordReader(writer.records, device)
            try:
                for _, fields in reader.replay():
                    cells.embed(
                        params, query, None, None, rows, action=ChunkAction.REPLAY,
                        budget=budget, stored=cells.CellStatistics(*fields), require_kernel=True,
                    )
            finally:
                reader.finish()
    return state, rows


def _probe_attention(
    params: TokenParameters,
    block: attention.Block,
    state: TokenState,
    rows: int,
    budget: BudgetLike,
) -> None:
    """Run a single layer of each kind on the last synthetic BUILD buffer."""
    if not _attention_kernels.HAVE_TRITON:
        raise RuntimeError("Triton attention kernels are unavailable")
    tokens.column_step(params, state, rows, 0, mode=ChunkAction.DIRECT, budget=budget)
    tokens.row_step(params, state, 0, budget=budget)
    projected = tokens.row_projection(params, state, (0, state.rows), budget=budget)
    query = projected[:, rows:]
    with attention.strict_kernel(), torch.autocast("cuda", dtype=torch.float16):
        entry = block.project_context(projected[:, :rows])
        block.evaluate(query, entry, out=query)
