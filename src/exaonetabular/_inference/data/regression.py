"""Regression target scaling and member augmentation."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch

QUANTILES = 999


class TargetTransform(NamedTuple):
    """Pool location and scale, and the sign of one member's normalized target."""

    center: float
    scale: float
    sign: int

    def state_dict(self) -> dict[str, float | int]:
        return {"center": self.center, "scale": self.scale, "sign": self.sign}

    @classmethod
    def from_state(cls, state) -> TargetTransform:
        center, scale, sign = float(state["center"]), float(state["scale"]), state["sign"]
        if not math.isfinite(center) or not math.isfinite(scale) or scale <= 0 or sign not in (-1, 1):
            raise ValueError("invalid regression target transform in fitted state")
        return cls(center, scale, int(sign))

    def invert(self, scores: np.ndarray) -> None:
        """Inverse-transform a float64 working array in place."""
        scores *= self.sign * self.scale
        scores += self.center


def real_targets(values: np.ndarray) -> np.ndarray:
    """Normalize a numeric target array to finite, native float64 values."""
    if np.iscomplexobj(values):
        raise ValueError("regression targets must be real numbers")
    try:
        targets = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("regression targets must be real numbers") from exc
    if not np.isfinite(targets).all():
        raise ValueError("regression targets must be finite")
    return targets


def standardize_pool(
    values: np.ndarray,
    device: torch.device,
) -> tuple[tuple[float, float], torch.Tensor]:
    """Fit the location and scale once on the pool and return normalized values."""
    # Normalize the magnitude before the reductions to avoid squaring large values.
    magnitude = float(np.max(np.abs(values)))
    if magnitude == 0:
        return (0.0, 1.0), torch.zeros(len(values), dtype=torch.float32, device=device)
    scaled = values / magnitude
    center = float(scaled.mean())
    centered = scaled - center
    variance = float(np.mean(np.square(centered)))
    location = center * magnitude
    spread = math.sqrt(variance) * magnitude
    # Compare the variance to the numerical error bound of a two-pass variance.
    n_eps = len(values) * np.finfo(np.float64).eps
    if spread == 0 or variance <= n_eps * variance + (n_eps * center) ** 2:
        spread = 1.0
        normalized = values - location
    else:
        normalized = centered / math.sqrt(variance)
    target = torch.from_numpy(normalized.astype(np.float32)).to(device)
    return (location, spread), target


def draw_signs(members: int, device: torch.device, generator: torch.Generator) -> list[int]:
    """Draw one independent target sign per ensemble member."""
    draws = torch.cat([
        torch.empty((1, 1), dtype=torch.float32, device=device).bernoulli_(0.5, generator=generator)
        for _ in range(members)
    ])
    return (1 - 2 * draws.reshape(-1).to(torch.int32)).tolist()
