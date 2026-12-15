"""Bind model dimensions and measured resource limits to the planner."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from exaonetabular._inference.assemble import regression_assembly_workspace
from exaonetabular._inference.common import BoundModel, HardwareFacts
from exaonetabular._inference.planning import budget as _budget
from exaonetabular._inference.planning import peak as _peak
from exaonetabular._inference.planning import request_req as _request_req
from exaonetabular._inference.planning import stage_req as _stage_req
from exaonetabular._inference.planning.budget import Requirement
from exaonetabular._inference.planning.plan import PlannerProviders
from exaonetabular._inference.planning.request_req import PeakProvider, StageProvider

__all__ = ["standard_dependencies", "standard_providers"]


def standard_dependencies(
    model: BoundModel,
    *,
    hardware: HardwareFacts | None = None,
) -> tuple[StageProvider, PeakProvider]:
    stage_requirement = _stage_req.stage_requirement
    block_peak_for = _peak.block_peak_for

    def stage(s: int, q: int, f: int, b: int, capture: bool) -> Requirement:
        return stage_requirement(model, s, q, f, b, capture=capture, hardware=hardware)

    def peak(j: int, b: int, t: int, s: int) -> int:
        return block_peak_for(model, j, b, t, s, False, hardware=hardware).peak_bytes

    return stage, peak


def _release_device_cache() -> None:
    """The tensor library's cache release; nothing to do without an accelerator."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def standard_providers(
    model: BoundModel,
    *,
    columns: int,
    members: int,
    classes: int,
    regression: bool = False,
    host_free: Callable[[], int] | None = None,
    hardware: HardwareFacts | None = None,
    context_size: int | None = None,
    width: int | None = None,
    code_words: int | None = None,
    buffer_bytes: Callable[[int, Sequence[int]], int] | None = None,
) -> PlannerProviders:
    stage, peak = standard_dependencies(model, hardware=hardware)
    dims = model.dims
    element_size = dims.context_element_size
    table_columns = columns
    ensemble_size = members
    class_count = dims.class_capacity if regression else classes

    model_requirement_of = _request_req.model_requirement
    record_layer_sizes = _stage_req.record_layer_sizes
    host_cache_requirement = _request_req.host_cache_requirement
    replay_requirement_of = _request_req.replay_requirement

    def model_requirement(s: int, q: int, f: int, b: int, build: bool) -> Requirement:
        return model_requirement_of(s, q, f, b, build, stage=stage)

    def layer_sizes(s: int, f: int) -> Sequence[int]:
        return record_layer_sizes(dims, s, f)

    def host_cache(s: int, members: int, width: int, code_words: int) -> tuple[int, int]:
        return host_cache_requirement(s, members, width, code_words, dims, element_size)

    fitted = (context_size, width, code_words, buffer_bytes)
    if any(fact is None for fact in fitted):

        def replay_requirement(
            q: int,
            k: int,
            batch: Sequence[int],
            n: int,
        ) -> tuple[int, Requirement]:
            raise RuntimeError("the replay requirement was requested before the fitted facts were supplied")

    else:
        assert context_size is not None and width is not None and code_words is not None
        assert buffer_bytes is not None
        fitted_size = context_size
        fitted_width = width
        fitted_words = code_words
        buffer_bytes_of = buffer_bytes

        def replay_requirement(
            q: int,
            k: int,
            batch: Sequence[int],
            n: int,
        ) -> tuple[int, Requirement]:
            return replay_requirement_of(
                q=q,
                e=len(batch),
                t=1,
                n_total=n,
                s=fitted_size,
                f=fitted_width,
                w=table_columns,
                members=ensemble_size,
                classes=class_count,
                code_words=fitted_words,
                dims=dims,
                peak=peak,
                buffer_bytes=buffer_bytes_of(k, batch),
                regression=regression,
            )

    def request_host_bytes(rows: int, q: int, batch_members: int, width: int) -> int:
        # Results of earlier member batches can be pending for all chunks.
        retained = 4 * rows * members * (width + class_count)
        copy = 4 * q * batch_members * class_count
        return retained + copy + regression_assembly_workspace(q, members) + 8 * rows

    return PlannerProviders(
        host_free=_budget.host_free_bytes if host_free is None else host_free,
        empty_cache=_release_device_cache,
        query_requirement=_request_req.query_transform_requirement,
        model_requirement=model_requirement,
        replay_requirement=replay_requirement,
        layer_sizes=layer_sizes,
        host_cache=host_cache,
        request_host_bytes=request_host_bytes if regression else None,
    )
