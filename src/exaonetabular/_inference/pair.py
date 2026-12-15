"""Two ensembles sharing one weight bundle and one host-cache budget."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from exaonetabular._inference import timing
from exaonetabular._inference.checkpoint import HostWeights, WeightBundle
from exaonetabular._inference.common import ReuseMode
from exaonetabular._inference.data.pipeline import IDENTITY, POWER, ROBUST
from exaonetabular._inference.planning import plan
from exaonetabular._inference.predictor import FitSummaryKey as Key
from exaonetabular._inference.predictor import Predictor, PredictorConfig, WidthForSeed

__all__ = ["PairPredictor"]

_REGRESSION_FORMAT = "exaonetabular-regression-pair-2"
_CLASSIFICATION_FORMAT = "exaonetabular-classification-pair-2"


def _options(group: int, members: int) -> tuple[int, ...]:
    """Power or identity followed by robust, in that order."""
    first = POWER if group == 0 else IDENTITY
    robust_count = members // 2
    return (first,) * (members - robust_count) + (ROBUST,) * robust_count


def _joint_decision(
    config: PredictorConfig,
    providers: plan.PlannerProviders,
    size: int,
    widths: tuple[int, int],
    code_words: int,
) -> tuple[plan.ReuseDecision, plan.ReuseDecision]:
    """Choose the total count once, using the actual storage cost of both groups."""

    def combined(s: int, count: int, width: int, words: int) -> tuple[int, int]:
        left = providers.host_cache(s, count // 2, width, words)
        right = left if widths[1] == width else providers.host_cache(s, count // 2, widths[1], words)
        return left[0] + right[0], left[1] + right[1]

    result = plan.decide_reuse_mode(
        keep_context=config.keep_context,
        adaptive_ensemble=config.adaptive_ensemble,
        context_size=size,
        members=config.members,
        width=widths[0],
        code_words=code_words,
        providers=replace(providers, host_cache=combined),
    )
    half = result.members // 2

    def group(width: int) -> plan.ReuseDecision:
        if not config.keep_context:
            return plan.ReuseDecision(half, result.mode)
        payload, required = providers.host_cache(size, half, width, code_words)
        return plan.ReuseDecision(half, result.mode, payload, required, result.host_free)

    return group(widths[0]), group(widths[1])


class PairPredictor:
    """Average two independent ensembles' class probabilities or regression point estimates."""

    __slots__ = ("_config", "groups")

    def __init__(
        self,
        weights: HostWeights | WeightBundle,
        device: torch.device | str,
        config: PredictorConfig,
    ) -> None:
        count = int(config.members)
        if count < 2 or count % 2:
            raise ValueError("paired prediction needs an even number of members")
        self._config = config
        first = replace(config, members=count // 2, options=_options(0, count // 2))
        second = replace(
            first,
            seed=(int(config.seed) + 1) % (1 << 63),
            options=_options(1, count // 2),
        )
        power = Predictor(weights, device, first)
        if not power.is_regression and count % 4:
            raise ValueError("paired classification needs a multiple of four members")
        self.groups = (power, Predictor(power.bundle, device, second))

    def fit(self, features: Any, labels: Any, categorical: Any) -> PairPredictor:
        """Apply one cache decision to both groups before either draws its members."""
        with timing.region("predictor.fit"), torch.no_grad():
            self._fit(features, labels, categorical)
        return self

    def _fit(self, features: Any, labels: Any, categorical: Any) -> None:
        if self.is_fitted:
            self.reset()
        decisions = None
        widths = None

        def group_plan(
            size: int,
            width: int,
            code_words: int,
            providers: plan.PlannerProviders,
            width_for_seed: WidthForSeed,
        ) -> tuple[plan.ReuseDecision, tuple[int, ...]]:
            nonlocal decisions, widths
            if decisions is None:
                other = width_for_seed(self.groups[1].config.seed) if self.config.keep_context else width
                widths = width, other
                decisions = _joint_decision(self.config, providers, size, widths, code_words)
            if self.config.keep_context and width != widths[index]:
                raise RuntimeError("the prepared width changed after cache planning")
            decision = decisions[index]
            return decision, _options(index, decision.members)

        try:
            for index, group in enumerate(self.groups):
                group._fit(features, labels, categorical, group_plan=group_plan)
        except BaseException:
            self.reset()
            raise

    def predict(self, features: Any, row_cap: int = 0) -> np.ndarray:
        first, second = (group.predict(features, row_cap=row_cap) for group in self.groups)
        return 0.5 * first + 0.5 * second

    def reset(self) -> None:
        for group in self.groups:
            group.reset()

    @property
    def _state_format(self) -> str:
        return _REGRESSION_FORMAT if self.is_regression else _CLASSIFICATION_FORMAT

    def export_state(self) -> dict[str, Any]:
        """Keep the records together so the AutoGluon loader can pin their shared storage."""
        groups = [g.export_state() for g in self.groups]
        records = [state.pop("records") for state in groups]
        return {
            "format": self._state_format,
            "groups": groups,
            "records": records,
            "context_size": self.context_size,
        }

    def import_state(self, state: Mapping[str, Any]) -> PairPredictor:
        if not isinstance(state, Mapping) or state.get("format") != self._state_format:
            raise ValueError("unsupported paired predictor state")
        if self.is_fitted:
            self.reset()
        try:
            parts = zip(self.groups, state["groups"], state["records"], strict=True)
            for index, (group, sub, records) in enumerate(parts):
                group.import_state(dict(sub, records=records))
                fitted = group._require_fitted()
                if tuple(view.option for view in fitted.views) != _options(index, group.members):
                    raise ValueError("invalid paired member options")
                if (
                    group.context_size != state["context_size"]
                    or group.members != self.groups[0].members
                ):
                    raise ValueError("inconsistent paired layout")
                if not self.is_regression and not np.array_equal(group.classes, self.classes):
                    raise ValueError("inconsistent paired classes")
                mode = ReuseMode.KEPT if records else ReuseMode.PER_REQUEST
                if (
                    group.fit_summary[Key.REUSE_MODE] != mode.value
                    or group.record_count != self.groups[0].record_count
                ):
                    raise ValueError("inconsistent paired cache")
        except BaseException:
            self.reset()
            raise
        return self

    @property
    def fit_summary(self) -> Mapping[str, Any]:
        if not self.is_fitted:
            return {}
        first, second = (g.fit_summary for g in self.groups)
        summary = dict(first, power=first, identity=second)
        summary[Key.MEMBERS] = self.members
        summary[Key.WIDTH] = max(first[Key.WIDTH], second[Key.WIDTH])
        if self.config.keep_context:
            for key in (Key.PAYLOAD_UPPER_BOUND, Key.HOST_CACHE_REQUIREMENT):
                summary[key] = first[key] + second[key]
        return summary

    @property
    def request_summary(self) -> Mapping[str, Any]:
        return {"power": self.groups[0].request_summary, "identity": self.groups[1].request_summary}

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
