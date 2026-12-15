"""Resolve checkpoint sources and build the device weights used by a predictor."""

from __future__ import annotations

import os
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

from exaonetabular._inference.checkpoint import WeightBundle, load_host_weights
from exaonetabular._inference.common import PrecisionConfig
from exaonetabular._inference.planning.budget import device_budget
from exaonetabular._inference.predictor import guarded_bundle

__all__ = ["load_network", "prepare_checkpoint"]

_RELEASE_REPO = "LG-AI-Research/EXAONE-Tabular"
_RELEASE_NAMES = {"classification": "classifier", "regression": "regressor"}


@dataclass(frozen=True)
class _HubFile:
    """A single Hub checkpoint, with the same revision used for all related files."""

    repo_id: str
    filename: str
    revision: str | None

    def download(self, cache_dir: str | Path | None) -> Path:
        from huggingface_hub import hf_hub_download

        if self.repo_id == _RELEASE_REPO:
            # The Hub counts downloads of the repository's config.json.
            hf_hub_download(self.repo_id, "config.json", revision=self.revision, cache_dir=cache_dir)
        path = hf_hub_download(self.repo_id, self.filename, revision=self.revision, cache_dir=cache_dir)
        return Path(path)


def _warmup(task: str, device: torch.device | str, *, strict: bool) -> None:
    try:
        from exaonetabular._inference.warmup import warmup_kernels

        warmup_kernels(regression=task == "regression", device=device)
    except Exception as exc:
        if strict:
            raise
        warnings.warn(
            f"Triton warm-up failed, continuing model load: {exc}",
            RuntimeWarning,
            stacklevel=3,
        )


def _hub_source(weights: str, revision: str | None, filename: str | None) -> bool:
    """Recognize Hub model IDs, including names with numeric version suffixes."""
    if weights.startswith(("/", "./", "../", "~")):
        return False
    owner, _, name = weights.rpartition("/")
    if not owner and not (revision or filename):
        return False
    if owner and not re.fullmatch(r"[\w.-]+", owner):
        return False
    return re.fullmatch(r"[\w-]+(?:\.\d+)*", name) is not None


def _resolve_source(
    weights: str | Path | None,
    task: str,
    filename: str | None,
    revision: str | None,
    preset: str,
) -> Path | _HubFile:
    """Prefer explicit weights, then the task-specific override, then the release."""
    model = _RELEASE_NAMES[task]
    if weights is None:
        weights = os.environ.get(f"EXAONETABULAR_{model.upper()}_WEIGHTS") or None

    local_name = filename or f"{task}.safetensors"
    if weights is None:
        repo_id = _RELEASE_REPO
    elif isinstance(weights, str) and weights.startswith("hf://"):
        repo_id = weights.removeprefix("hf://")
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id):
            raise ValueError("expected a Hub repository ID in the form hf://owner/name")
    else:
        if weights == "":
            raise ValueError("weights must be a non-empty path or a Hub repository ID")
        path = Path(weights).expanduser()
        if path.is_dir():
            return path / local_name
        if not isinstance(weights, str) or path.exists() or not _hub_source(weights, revision, filename):
            return path
        repo_id = weights

    if repo_id == _RELEASE_REPO:
        suffix = "fast" if preset == "fast" else "default"
        name = filename or f"v1.5/exaone-tabular-{model}-v1.5_{suffix}.safetensors"
        return _HubFile(repo_id, name, revision or "main")
    return _HubFile(repo_id, local_name, revision)


def prepare_checkpoint(
    weights: str | Path | None,
    *,
    task: str,
    preset: str = "base",
    filename: str | None,
    revision: str | None,
    cache_dir: str | Path | None,
    device: torch.device | str,
    max_vram_bytes: int | None,
    warmup: bool,
    strict: bool,
) -> tuple[str, bool]:
    """Return a local path and whether warm-up is still due when loading the weights."""
    source = _resolve_source(weights, task, filename, revision, preset)
    warmup_on_load = warmup
    if isinstance(source, Path):
        path = source
    elif warmup and max_vram_bytes is None and not strict:
        # Capped loads verify the file first. Strict loaders warm only on a registry miss.
        with ThreadPoolExecutor(max_workers=1) as pool:
            download = pool.submit(source.download, cache_dir)
            if not download.done():
                _warmup(task, device, strict=False)
                warmup_on_load = False
            path = download.result()
    else:
        path = source.download(cache_dir)
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path.resolve()), warmup_on_load


def load_network(
    *,
    path: str,
    task: str,
    device: str,
    high_precision: bool,
    expected_digest: str | None,
    max_vram_bytes: int | None,
    warmup: bool,
    strict: bool,
) -> WeightBundle:
    """Verify the checkpoint before applying any process-wide allocator limit."""
    host = load_host_weights(path, task=task, expected_digest=expected_digest)
    target = torch.device(device)
    budget = device_budget(target, cap_override=max_vram_bytes, release=True)
    if warmup:
        _warmup(task, target, strict=strict)
    return guarded_bundle(host.weights, target, PrecisionConfig.for_option(high_precision), budget)
