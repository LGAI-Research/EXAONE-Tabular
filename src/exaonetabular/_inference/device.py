"""Resolve device names consistently across model loading and inference."""

from __future__ import annotations

import torch

__all__ = ["resolve_device"]


def resolve_device(device: torch.device | str) -> torch.device:
    """Fill in an omitted accelerator index using the caller's current device."""
    target = torch.device(device)
    if target.type == "cpu" or target.index is not None:
        return target
    backend = getattr(torch, target.type, None)
    current = getattr(backend, "current_device", None)
    return torch.device(target.type, current()) if current is not None else target
