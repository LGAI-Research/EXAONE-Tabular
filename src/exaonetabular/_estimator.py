"""Shared scikit-learn interface and checkpoint loading for tabular estimators."""

from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import pandas as pd
import torch
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.utils import Tags

from ._inference import loading
from ._inference.data.pipeline import COLUMN_CAP, ROBUST
from ._inference.data.table import infer_categorical
from ._inference.device import resolve_device
from ._inference.ensemble import EnsemblePredictor, validate_groups
from ._inference.predictor import DEFAULT_GROUPS, DEFAULT_MEMBERS, Predictor, PredictorConfig

_Preset = Literal["base", "fast"]
_Features = pd.DataFrame | dict[Any, Any] | ArrayLike


def _feature_frame(features: _Features) -> pd.DataFrame:
    if not isinstance(features, dict) and np.ndim(features) != 2:
        raise ValueError("features must be a two-dimensional table")
    return pd.DataFrame(features)


def _categorical_columns(frame: pd.DataFrame, mask: np.ndarray | None) -> np.ndarray:
    """Check a user mask against the original columns before any filtering."""
    if mask is None:
        return infer_categorical(frame)
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
        raise TypeError("categorical_mask must be a boolean NumPy array")
    if mask.shape != (frame.shape[1],):
        raise ValueError("categorical_mask must have one entry per feature")
    return mask.copy()


class _Estimator(BaseEstimator):
    """Share checkpoint loading and input validation across both tasks."""

    _task: str
    _strict_warmup = False
    _load_network = staticmethod(loading.load_network)
    _predictor: Predictor | EnsemblePredictor | None = None

    def __init__(
        self,
        *,
        preset: _Preset = "base",
        device: torch.device | str = "cuda",
        weights: str | Path | None = None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        filename: str | None = None,
        ensemble_count: int | None = None,
        n_groups: int = DEFAULT_GROUPS,
        seed: int | None = 0,
        max_vram_bytes: int | None = None,
        expected_digest: str | None = None,
        keep_context: bool = True,
        adaptive_ensemble: bool = False,
        warmup: bool = True,
        column_cap: int | None = COLUMN_CAP,
    ) -> None:
        """Store parameters for cloning. The first fit loads the weights on the chosen GPU."""
        self.preset = preset
        self.device = device
        self.weights = weights
        self.revision = revision
        self.cache_dir = cache_dir
        self.filename = filename
        self.ensemble_count = ensemble_count
        self.n_groups = n_groups
        self.seed = seed
        self.max_vram_bytes = max_vram_bytes
        self.expected_digest = expected_digest
        self.keep_context = keep_context
        self.adaptive_ensemble = adaptive_ensemble
        self.warmup = warmup
        self.column_cap = column_cap

    @classmethod
    def from_pretrained(
        cls,
        weights: str | Path | None = None,
        *,
        preset: _Preset = "base",
        device: torch.device | str = "cuda",
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        filename: str | None = None,
        ensemble_count: int | None = None,
        n_groups: int = DEFAULT_GROUPS,
        seed: int | None = 0,
        max_vram_bytes: int | None = None,
        expected_digest: str | None = None,
        keep_context: bool = True,
        adaptive_ensemble: bool = False,
        warmup: bool = True,
        column_cap: int | None = COLUMN_CAP,
    ) -> Self:
        """Load weights immediately on a CUDA device, ready for a subsequent fit.

        Omit weights to use the task's environment override or the released Hub
        checkpoint. A custom source may be a file, directory or Hub repository ID.
        Set ``warmup=False`` to skip Triton warm-up during loading.
        A seed of ``None`` selects the default seed of zero.

        Base defaults to 32 members in two equal groups. Each group uses
        Power, Identity and Robust transforms in a 1:1:2 ratio, so
        ``ensemble_count`` must be a multiple of ``4 * n_groups``.
        Fast always uses one Robust member in a single group.

        With ``adaptive_ensemble`` and ``keep_context`` enabled, the count is
        an upper bound. Otherwise it is exact. The column cap applies after
        preprocessing.
        """
        model = cls(
            preset=preset,
            device=device,
            weights=weights,
            revision=revision,
            cache_dir=cache_dir,
            filename=filename,
            ensemble_count=ensemble_count,
            n_groups=n_groups,
            seed=seed,
            max_vram_bytes=max_vram_bytes,
            expected_digest=expected_digest,
            keep_context=keep_context,
            adaptive_ensemble=adaptive_ensemble,
            warmup=warmup,
            column_cap=column_cap,
        )
        model._predictor = model._load_predictor()
        return model

    @classmethod
    def _from_predictor(cls, predictor: Predictor | EnsemblePredictor) -> Self:
        """Wrap an existing predictor without making its state a parameter of a clone."""
        model = cls()
        model._predictor = predictor
        return model

    def _configuration(self) -> PredictorConfig:
        """Resolve the ensemble layout and validate parameters before accessing weights."""
        if self.preset not in ("base", "fast"):
            raise ValueError("preset must be 'base' or 'fast'")
        if type(self.warmup) is not bool:
            raise ValueError("warmup must be a bool")
        if torch.device(self.device).type != "cuda":
            raise ValueError("EXAONETabular 1.5 requires a CUDA device")
        if self.max_vram_bytes is not None and (
            type(self.max_vram_bytes) is not int or self.max_vram_bytes <= 0
        ):
            raise ValueError("max_vram_bytes must be a positive integer")

        fast = self.preset == "fast"
        count = self.ensemble_count
        if count is None:
            count = 1 if fast else DEFAULT_MEMBERS
        config = PredictorConfig(
            seed=0 if self.seed is None else self.seed,
            members=count,
            max_vram_bytes=self.max_vram_bytes,
            keep_context=self.keep_context,
            adaptive_ensemble=self.adaptive_ensemble,
            column_cap=self.column_cap,
            options=(ROBUST,) if fast else None,
        )
        validate_groups(config.members, self.n_groups, fast=fast)
        if fast and (config.members != 1 or config.adaptive_ensemble):
            raise ValueError("The Fast preset requires one fixed member")
        return config

    def _load_predictor(self) -> Predictor | EnsemblePredictor:
        """Load one weight bundle shared by all members of this estimator."""
        config = self._configuration()
        path, warmup_on_load = loading.prepare_checkpoint(
            self.weights,
            task=self._task,
            preset=self.preset,
            filename=self.filename,
            revision=self.revision,
            cache_dir=self.cache_dir,
            device=self.device,
            max_vram_bytes=self.max_vram_bytes,
            warmup=self.warmup,
            strict=self._strict_warmup,
        )
        target = resolve_device(self.device)
        bundle = type(self)._load_network(
            path=path,
            task=self._task,
            device=str(target),
            high_precision=config.high_precision,
            expected_digest=self.expected_digest,
            max_vram_bytes=self.max_vram_bytes,
            warmup=warmup_on_load,
            strict=self._strict_warmup,
        )
        if self.preset == "fast":
            return Predictor(bundle, target, config)
        return EnsemblePredictor(bundle, target, config, n_groups=self.n_groups)

    def set_params(self, **params: Any) -> Self:
        """Discard loaded weights and the fitted context when parameters change."""
        if not params:
            return self
        # Validate the full update before changing a fitted model. All options are flat.
        current = self.get_params(deep=False)
        unknown = params.keys() - current.keys()
        if unknown:
            raise ValueError(f"Invalid parameter(s) for {type(self).__name__}: {sorted(unknown)}")
        super().set_params(**params)
        self._predictor = None
        return self

    def __sklearn_tags__(self) -> Tags:
        """Advertise support for missing and categorical inputs alongside the task mixin."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.categorical = True
        return tags

    @property
    def is_fitted(self) -> bool:
        """Whether a fitted context is available for prediction."""
        return self._predictor is not None and self._predictor.is_fitted

    def __sklearn_is_fitted__(self) -> bool:
        """Expose private predictor state to scikit-learn's fitted checks."""
        return self.is_fitted

    def fit(
        self,
        features: _Features,
        targets: ArrayLike,
        *,
        categorical_mask: np.ndarray | None = None,
    ) -> Self:
        """Fit a context from a feature table and one nonmissing target per row.

        Pass a DataFrame, a dictionary of columns, or a two-dimensional array.
        To override automatic category detection, pass a one-dimensional boolean
        NumPy array with True for each categorical column in the original table.
        Repeated fits reuse the loaded weights and replace the context.
        """
        frame = _feature_frame(features)
        labels = np.asarray(targets)
        if labels.shape != (len(frame),) or len(labels) == 0 or pd.isna(labels).any():
            raise ValueError("provide one nonmissing target per training row")
        if not frame.shape[1]:
            raise ValueError("fit needs at least one feature column")
        flags = _categorical_columns(frame, categorical_mask)
        if self._predictor is None:
            self._predictor = self._load_predictor()
        self._predictor.fit(frame, labels, flags)
        return self

    def _fitted_predictor(self) -> Predictor | EnsemblePredictor:
        if self._predictor is None or not self._predictor.is_fitted:
            raise NotFittedError(f"Call fit on {type(self).__name__} before prediction.")
        return self._predictor

    @property
    def n_features_in_(self) -> int:
        """Number of input columns supplied to fit before preprocessing."""
        return self._fitted_predictor()._require_fitted().columns

    def _query(self, features: _Features) -> tuple[pd.DataFrame, Predictor | EnsemblePredictor]:
        predictor = self._fitted_predictor()
        frame = _feature_frame(features)
        if frame.shape[1] != predictor._require_fitted().columns:
            raise ValueError("query feature width differs from fitted width")
        return frame, predictor
