import hashlib
import json
import math

import pytest
import torch
from safetensors.torch import save_file

from exaonetabular._inference import checkpoint


def write_checkpoint(path, settings=None, tensor_name="cell/value/weight"):
    metadata = None if settings is None else {"settings": json.dumps(settings), "step": "0"}
    save_file({tensor_name: torch.zeros(1)}, str(path), metadata=metadata)


@pytest.mark.parametrize(
    ("capacity", "task"), [(0, "classification"), (10, "regression")]
)
def test_checkpoint_rejects_wrong_task(tmp_path, capacity, task):
    path = tmp_path / "weights.safetensors"
    write_checkpoint(path, {"generation": "v2", "size": "large", "class_capacity": capacity})

    with pytest.raises(ValueError, match=rf"class capacity {capacity} does not fit the task '{task}'"):
        checkpoint.load_host_weights(path, task=task, size="large")


@pytest.mark.parametrize("generation", ["v3", 2, None])
def test_checkpoint_rejects_wrong_generation(tmp_path, generation):
    path = tmp_path / "weights.safetensors"
    write_checkpoint(path, {"generation": generation, "size": "large", "class_capacity": 0})

    with pytest.raises(ValueError, match="unsupported generation"):
        checkpoint.load_host_weights(path, task="regression", size="large")


def test_checkpoint_rejects_pytorch_archive(tmp_path):
    path = tmp_path / "weights.pt"
    torch.save({"model": torch.zeros(1)}, path)

    with pytest.raises(RuntimeError, match="header length exceeds the file size"):
        checkpoint.load_host_weights(path)


@pytest.mark.parametrize("tensor_name", ["model.weight", "cell/value/weight"])
def test_checkpoint_rejects_incomplete_weights_without_settings(tmp_path, tensor_name):
    path = tmp_path / "weights.safetensors"
    write_checkpoint(path, tensor_name=tensor_name)

    with pytest.raises(RuntimeError, match="stored weight set does not match"):
        checkpoint.load_host_weights(path)


def test_checkpoint_rejects_truncated_container(tmp_path):
    path = tmp_path / "weights.safetensors"
    path.write_bytes(b"short")

    with pytest.raises(RuntimeError, match="too short to be a safetensors file"):
        checkpoint.load_host_weights(path)


def test_damaged_header_reports_container_error(tmp_path):
    path = tmp_path / "weights.safetensors"
    path.write_bytes((1024).to_bytes(8, "little") + b"{}")

    with pytest.raises(RuntimeError, match="header length exceeds the file size"):
        checkpoint.load_host_weights(path)


@pytest.mark.parametrize(
    ("task", "capacity", "label_inputs", "output_width", "parameter_count"),
    [
        ("classification", 10, 10, 10, 216_263_930),
        ("regression", 0, 1, 999, 217_266_135),
    ],
)
def test_large_checkpoint_geometry(task, capacity, label_inputs, output_width, parameter_count):
    canonical = checkpoint.validate_settings(
        {"generation": "v2", "size": "large", "class_capacity": capacity}, task, "large"
    )
    description = checkpoint._describe(canonical)
    assert description.class_capacity == capacity
    assert description.head_outputs == output_width
    assert description.stage_dims().class_capacity == output_width

    roles = checkpoint._ROLES if capacity else checkpoint._REGRESSION_ROLES
    assert roles["cell/label/weight"] == (256, label_inputs)
    assert roles["context/label/weight"] == (1024, label_inputs)
    assert roles["head/output/weight"] == (output_width, 1024)
    assert roles["head/output/bias"] == (output_width,)

    entries = {}
    start = 0
    for role, shape in roles.items():
        end = start + 4 * math.prod(shape)
        entries[role] = {"shape": list(shape), "dtype": "F32", "data_offsets": [start, end]}
        start = end

    assert start == 4 * parameter_count
    assert len(checkpoint._match_roles(entries, start, roles)) == len(roles)
    entries["head/output/weight"]["shape"] = [1024, output_width]
    with pytest.raises(RuntimeError, match="head/output/weight.*expected"):
        checkpoint._match_roles(entries, start, roles)


@pytest.mark.parametrize(("task", "capacity"), [("classification", 10), ("regression", 0)])
@pytest.mark.parametrize("legacy", [False, True])
def test_minimal_and_full_checkpoint_metadata(tmp_path, monkeypatch, task, capacity, legacy):
    """Exercise verification and deserialization with a single small test tensor."""
    table = "_ROLES" if capacity else "_REGRESSION_ROLES"
    monkeypatch.setattr(checkpoint, table, {"cell/value/weight": (1,)})
    settings = {"generation": "v2", "size": "large", "class_capacity": capacity}
    if legacy:
        settings = checkpoint.validate_settings(settings)
    metadata = {"settings": json.dumps(settings)}
    if legacy:
        metadata["step"] = "42"
    path = tmp_path / "model.safetensors"
    save_file({"cell/value/weight": torch.ones(1)}, str(path), metadata=metadata)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    result = checkpoint.load_host_weights(path, task=task, expected_digest=digest)
    assert result.info.digest == digest
    assert result.info.settings == settings
    assert result.info.step == (42 if legacy else None)
    assert result.description.class_capacity == capacity
    assert result.info.parameter_count == 1

    with pytest.raises(ValueError, match="digest mismatch"):
        checkpoint.load_host_weights(path, task=task, expected_digest="0" * 64)


@pytest.mark.parametrize(("task", "capacity"), [("classification", 10), ("regression", 0)])
def test_weights_without_metadata(tmp_path, monkeypatch, task, capacity):
    monkeypatch.setattr(checkpoint, "_ROLES", {"head/output/bias": (10,)})
    monkeypatch.setattr(checkpoint, "_REGRESSION_ROLES", {"head/output/bias": (999,)})
    path = tmp_path / "model.safetensors"
    save_file({"head/output/bias": torch.ones(capacity or 999)}, str(path))
    result = checkpoint.load_host_weights(path, task=task)
    assert result.info.settings == {}
    assert result.description.class_capacity == capacity
    other = "regression" if capacity else "classification"
    with pytest.raises(RuntimeError, match="has shape"):
        checkpoint.load_host_weights(path, task=other)


@pytest.mark.parametrize("value", [None, False, 42, "1.0", "", "1e5"])
def test_checkpoint_rejects_invalid_step(value):
    with pytest.raises(RuntimeError, match="step counter"):
        checkpoint._stored_step({"step": value})


@pytest.mark.parametrize("size", [None, "unknown"])
def test_checkpoint_rejects_unsupported_size(size):
    with pytest.raises(ValueError, match="unsupported checkpoint size"):
        checkpoint.validate_settings({"generation": "v2", "size": size, "class_capacity": 10})
