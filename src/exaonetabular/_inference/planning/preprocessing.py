"""Bound fit-time workspaces without changing the shared context pool."""

from __future__ import annotations

from typing import NamedTuple

from exaonetabular._inference.planning.budget import MemoryBudget, Requirement
from exaonetabular._inference.planning.request_req import (
    STAGE_PIPELINE_FIT,
    pipeline_fit_requirement,
)


class PreprocessingPlan(NamedTuple):
    columns_per_batch: int
    members_per_batch: int


def plan_preprocessing(
    budget: MemoryBudget,
    pool_size: int,
    columns: int,
    categorical: int,
    members: int,
) -> PreprocessingPlan:
    """Batch member copies first. Split transforms by column only if one member is too large."""
    width = columns + categorical  # at most one additional count column per category

    def by_member(count: int) -> Requirement:
        return pipeline_fit_requirement(pool_size, columns, count)

    if budget.fits(by_member(1)):
        count = budget.count(members, by_member, STAGE_PIPELINE_FIT)
        budget.for_execution().guard(by_member(count), STAGE_PIPELINE_FIT)
        return PreprocessingPlan(width, count)

    # Encoded input, category lookup/count tables, and at most two float64 rank
    # arrays. The rank arrays are filled in place, after the power search.
    resident = pool_size * (4 * columns + 16 * categorical)
    cells = pool_size * width
    knots = 16 * min(pool_size, 8192) * width

    # Full-width reduction peaks do not overlap. Power retains x, two masks,
    # fin_f, logm and slog plus two float64 maps for the search points. The
    # golden search uses two points, the grid up to 31 within 2**20 elements.
    search = max(2 * cells, min(31 * cells, 1 << 20))
    power = 34 * cells + 16 * search
    # Four float64 options, finite mask, four keep masks and centered options.
    sigma = 69 * cells + knots
    full = resident + max(power, sigma) + 64 * pool_size
    full += (full + 7) // 8

    # Column workspaces coexist with the options (including x) and finite mask.
    shared = resident + 33 * cells + knots
    shared += (shared + 7) // 8

    def by_column(count: int) -> Requirement:
        work = pipeline_fit_requirement(pool_size, count, 1)
        return Requirement(max(full, shared + work.allocator), work.other)

    count = budget.count(width, by_column, STAGE_PIPELINE_FIT)
    budget.for_execution().guard(by_column(count), STAGE_PIPELINE_FIT)
    return PreprocessingPlan(count, 1)
