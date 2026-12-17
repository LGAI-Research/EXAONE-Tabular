"""Independent groups sharing one weight bundle and one host-cache budget."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from exaonetabular._inference import timing
from exaonetabular._inference.checkpoint import HostWeights, WeightBundle
from exaonetabular._inference.common import ReuseMode
from exaonetabular._inference.data.pipeline import IDENTITY, POWER, ROBUST, validate_gather_index
from exaonetabular._inference.planning import plan
from exaonetabular._inference.predictor import FitSummaryKey as Key
from exaonetabular._inference.predictor import Predictor, PredictorConfig, WidthForSeed, _check_integer

__all__ = ["EnsemblePredictor", "validate_groups"]

_CACHE_SIZES = (Key.PAYLOAD_UPPER_BOUND, Key.HOST_CACHE_REQUIREMENT)


def validate_groups(members: int, n_groups: int, *, fast: bool = False) -> None:
    """Check the group count and the 1:1:2 layout before opening the checkpoint."""
    count = _check_integer("n_groups", n_groups)
    if count < 1:
        raise ValueError("n_groups must be a positive integer")
    if not fast and members % (4 * count):
        raise ValueError("ensemble_count must be divisible by 4 * n_groups")


def _options(members: int) -> tuple[int, ...]:
    quarter = members // 4
    return (POWER,) * quarter + (IDENTITY,) * quarter + (ROBUST,) * (2 * quarter)


def _joint_decision(
    config: PredictorConfig,
    providers: plan.PlannerProviders,
    size: int,
    widths: tuple[int, ...],
    code_words: int,
) -> tuple[plan.ReuseDecision, ...]:
    """Fit every group under the same host budget, including groups of different widths."""
    n_groups = len(widths)

    def combined(s: int, count: int, _width: int, words: int) -> tuple[int, int]:
        payload = required = 0
        for group_width in widths:
            stored, needed = providers.host_cache(s, count // n_groups, group_width, words)
            payload += stored
            required += needed
        return payload, required

    result = plan.decide_reuse_mode(
        keep_context=config.keep_context,
        adaptive_ensemble=config.adaptive_ensemble,
        context_size=size,
        members=config.members,
        n_groups=n_groups,
        width=widths[0],
        code_words=code_words,
        providers=replace(providers, host_cache=combined),
    )
    members = result.members // n_groups

    def group(width: int) -> plan.ReuseDecision:
        if not config.keep_context:
            return plan.ReuseDecision(members, result.mode)
        payload, required = providers.host_cache(size, members, width, code_words)
        return plan.ReuseDecision(members, result.mode, payload, required, result.host_free)

    return tuple(group(width) for width in widths)


class EnsemblePredictor:
    """Average probabilities or regression estimates from equally sized groups."""

    __slots__ = ("_config", "groups")

    def __init__(
        self,
        weights: HostWeights | WeightBundle,
        device: torch.device | str,
        config: PredictorConfig,
        *,
        n_groups: int,
    ) -> None:
        validate_groups(config.members, n_groups)
        self._config = config
        members = int(config.members) // int(n_groups)
        base = replace(config, members=members, options=_options(members))
        groups = []
        for index in range(n_groups):
            seed = (int(config.seed) + index) % (1 << 63)
            group = Predictor(weights, device, replace(base, seed=seed))
            weights = group.bundle
            groups.append(group)
        self.groups = tuple(groups)

    def fit(self, features: Any, labels: Any, categorical: Any) -> EnsemblePredictor:
        """Apply a shared cache decision before the first group draws its members."""
        with timing.region("predictor.fit"), torch.no_grad():
            self._fit(features, labels, categorical)
        return self

    def _fit(self, features: Any, labels: Any, categorical: Any) -> None:
        if self.is_fitted:
            self.reset()
        decisions = None
        widths: tuple[int, ...] = ()

        def group_plan(
            size: int,
            width: int,
            code_words: int,
            providers: plan.PlannerProviders,
            width_for_seed: WidthForSeed,
        ) -> tuple[plan.ReuseDecision, tuple[int, ...]]:
            nonlocal decisions, widths
            if decisions is None:
                # Subsampling can leave different constant columns in different pools.
                widths = (width,) + tuple(
                    width_for_seed(g.config.seed) if self.config.keep_context else width
                    for g in self.groups[1:]
                )
                decisions = _joint_decision(self.config, providers, size, widths, code_words)
            if self.config.keep_context and width != widths[index]:
                raise RuntimeError("the prepared width changed after cache planning")
            decision = decisions[index]
            return decision, _options(decision.members)

        try:
            for index, group in enumerate(self.groups):
                group._fit(features, labels, categorical, group_plan=group_plan)
        except BaseException:
            self.reset()
            raise

    def predict(self, features: Any, row_cap: int = 0) -> np.ndarray:
        # Keep only the running sum and the current group's predictions in memory.
        result = self.groups[0].predict(features, row_cap=row_cap)
        if len(self.groups) > 1:
            for group in self.groups[1:]:
                result += group.predict(features, row_cap=row_cap)
            result /= len(self.groups)
        return result

    def reset(self) -> None:
        for group in self.groups:
            group.reset()

    @property
    def _state_format(self) -> str:
        task = "regression" if self.is_regression else "classification"
        return f"exaonetabular-{task}-ensemble-1"

    def export_state(self) -> dict[str, Any]:
        """Keep records together so the AutoGluon loader can pin their storage."""
        groups = [g.export_state() for g in self.groups]
        records = [state.pop("records") for state in groups]
        return {
            "format": self._state_format,
            "groups": groups,
            "records": records,
            "members": self.members,
            "context_size": self.context_size,
        }

    def import_state(self, state: Mapping[str, Any]) -> EnsemblePredictor:
        """Restore the fitted groups without consulting the current host memory."""
        if not isinstance(state, Mapping) or state.get("format") != self._state_format:
            raise ValueError("unsupported ensemble predictor state")
        count = len(self.groups)
        if len(state["groups"]) != count or len(state["records"]) != count:
            raise ValueError("inconsistent ensemble group count")
        members = _check_integer("members", state["members"])
        adaptive = self.config.adaptive_ensemble and self.config.keep_context
        if members not in plan.member_counts(int(self.config.members), count, adaptive):
            raise ValueError("inconsistent ensemble member count")
        options = _options(members // count)
        self.reset()
        try:
            parts = zip(self.groups, state["groups"], state["records"], strict=True)
            for group, sub, records in parts:
                validate_gather_index(sub["pipeline"], options, name="ensemble")
                group.import_state(dict(sub, records=records))
                fitted = group._require_fitted()
                if tuple(view.option for view in fitted.views) != options:
                    raise ValueError("invalid ensemble member options")
                if group.context_size != state["context_size"]:
                    raise ValueError("inconsistent ensemble context size")
                if not np.array_equal(group.classes, self.classes):
                    raise ValueError("inconsistent ensemble classes")
                mode = ReuseMode.KEPT if records else ReuseMode.PER_REQUEST
                if (
                    group.fit_summary[Key.REUSE_MODE] != mode.value
                    or group.record_count != self.groups[0].record_count
                    or (records and not self.config.keep_context)
                    or any((key in group.fit_summary) != self.config.keep_context for key in _CACHE_SIZES)
                ):
                    raise ValueError("inconsistent ensemble cache")
        except BaseException:
            self.reset()
            raise
        return self

    @property
    def fit_summary(self) -> Mapping[str, Any]:
        if not self.is_fitted:
            return {}
        groups = [g.fit_summary for g in self.groups]
        summary = dict(groups[0], groups=groups)
        summary[Key.MEMBERS] = self.members
        summary[Key.WIDTH] = max(g[Key.WIDTH] for g in groups)
        if self.config.keep_context:
            for key in _CACHE_SIZES:
                summary[key] = sum(g[key] for g in groups)
        return summary

    @property
    def request_summary(self) -> Mapping[str, Any]:
        return {"groups": [g.request_summary for g in self.groups]}

    def _require_fitted(self) -> Any:
        return self.groups[0]._require_fitted()

    @property
    def is_fitted(self) -> bool:
        return all(g.is_fitted for g in self.groups)

    @property
    def classes(self) -> np.ndarray:
        return self.groups[0].classes

    @property
    def is_regression(self) -> bool:
        return self.groups[0].is_regression

    @property
    def device(self) -> torch.device:
        return self.groups[0].device

    @property
    def members(self) -> int:
        return sum(group.members for group in self.groups)

    @property
    def config(self) -> PredictorConfig:
        return self._config

    @property
    def bundle(self) -> WeightBundle:
        return self.groups[0].bundle

    @property
    def context_size(self) -> int:
        return self.groups[0].context_size

    @property
    def record_count(self) -> int:
        return sum(group.record_count for group in self.groups)
