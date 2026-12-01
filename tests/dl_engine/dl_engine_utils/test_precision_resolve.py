from __future__ import annotations

import itertools

import pytest
import torch
from pydantic import ValidationError

from dl_toolbox.dl_engine.dl_engine_utils.precision.resolve import (
    PrecisionConfig,
    PrecisionResolutionError,
    PrecisionTarget,
    ResolvedPrecision,
    apply_fp32_matmul_precision,
    resolve_precision,
)

MATMULS = ("highest", "high", "medium")
MODES = ("fp32", "bf16_mixed", "fp16_mixed", "bf16_true")

# name -> target
TARGETS = {
    "cpu": PrecisionTarget(kind="cpu", capability=None),
    "v100": PrecisionTarget(kind="cuda", capability=(7, 0)),
    "a100": PrecisionTarget(kind="cuda", capability=(8, 0)),
    "rtx3070": PrecisionTarget(kind="cuda", capability=(8, 6)),
    "h100": PrecisionTarget(kind="cuda", capability=(9, 0)),
}

# (mode, target) -> flag, or None for PrecisionResolutionError
EXPECTED = {
    ("fp32", "cpu"): "32-true",
    ("fp32", "v100"): "32-true",
    ("fp32", "a100"): "32-true",
    ("fp32", "rtx3070"): "32-true",
    ("fp32", "h100"): "32-true",
    ("bf16_mixed", "cpu"): "bf16-mixed",
    ("bf16_mixed", "v100"): None,
    ("bf16_mixed", "a100"): "bf16-mixed",
    ("bf16_mixed", "rtx3070"): "bf16-mixed",
    ("bf16_mixed", "h100"): "bf16-mixed",
    ("bf16_true", "cpu"): "bf16-true",
    ("bf16_true", "v100"): None,
    ("bf16_true", "a100"): "bf16-true",
    ("bf16_true", "rtx3070"): "bf16-true",
    ("bf16_true", "h100"): "bf16-true",
    ("fp16_mixed", "cpu"): None,
    ("fp16_mixed", "v100"): "16-mixed",
    ("fp16_mixed", "a100"): "16-mixed",
    ("fp16_mixed", "rtx3070"): "16-mixed",
    ("fp16_mixed", "h100"): "16-mixed",
}


def _config(mode: str, matmul: str) -> PrecisionConfig:
    return PrecisionConfig.model_validate({"mode": mode, "fp32_matmul_precision": matmul})


def test_every_mode_on_every_target_matches_table() -> None:
    for mode, matmul, name in itertools.product(MODES, MATMULS, TARGETS):
        target = TARGETS[name]
        expected = EXPECTED[(mode, name)]
        config = _config(mode, matmul)
        label = f"{mode}/{matmul} on {name}"
        if expected is None:
            with pytest.raises(PrecisionResolutionError):
                resolve_precision(config, target=target)
            continue
        resolved = resolve_precision(config, target=target)
        assert resolved.lightning_flag == expected, label
        assert resolved.fp32_matmul_precision == matmul, label


def test_16_true_is_never_produced() -> None:
    for mode, matmul, name in itertools.product(MODES, MATMULS, TARGETS):
        try:
            resolved = resolve_precision(_config(mode, matmul), target=TARGETS[name])
        except PrecisionResolutionError:
            continue
        assert resolved.lightning_flag != "16-true"


def test_bf16_on_v100_names_the_fix() -> None:
    with pytest.raises(PrecisionResolutionError, match="fp16_mixed"):
        resolve_precision(_config("bf16_mixed", "high"), target=TARGETS["v100"])


@pytest.mark.parametrize(
    "payload",
    [
        {"mode": "fp8", "fp32_matmul_precision": "high"},
        {"mode": "16-true", "fp32_matmul_precision": "high"},
        {"mode": "bf16_mixed", "fp32_matmul_precision": "low"},
        {"mode": "bf16_mixed"},
        {"mode": "bf16_mixed", "fp32_matmul_precision": "high", "storage_family": 16},
    ],
)
def test_malformed_config_is_rejected(payload: dict) -> None:
    with pytest.raises(ValidationError):
        PrecisionConfig.model_validate(payload)


def test_config_is_frozen() -> None:
    config = _config("bf16_mixed", "high")
    with pytest.raises(ValidationError):
        config.mode = "fp32"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kind", "capability", "error"),
    [
        ("tpu", None, ValueError),
        ("cpu", (8, 0), ValueError),
        ("cuda", None, TypeError),
        ("cuda", (8,), TypeError),
        ("cuda", (8, -1), ValueError),
        ("cuda", (True, 0), ValueError),
    ],
)
def test_malformed_target_is_rejected(kind, capability, error) -> None:
    with pytest.raises(error):
        PrecisionTarget(kind=kind, capability=capability)


def test_cpu_target_from_device_needs_no_cuda() -> None:
    target = PrecisionTarget.from_device(torch.device("cpu"))
    assert target.kind == "cpu"
    assert target.has_native_bf16() is True
    assert target.has_fp16_tensor_cores() is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_gpu_target_from_device_reads_capability() -> None:
    target = PrecisionTarget.from_device(torch.device("cuda", 0))
    assert target.capability == torch.cuda.get_device_capability(0)


def test_apply_sets_the_torch_global() -> None:
    before = torch.get_float32_matmul_precision()
    try:
        for matmul in MATMULS:
            apply_fp32_matmul_precision(
                ResolvedPrecision(lightning_flag="32-true", fp32_matmul_precision=matmul)
            )
            assert torch.get_float32_matmul_precision() == matmul
    finally:
        torch.set_float32_matmul_precision(before)


def test_resolve_rejects_raw_values() -> None:
    with pytest.raises(TypeError):
        resolve_precision("bf16-mixed", target=TARGETS["a100"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_precision(_config("bf16_mixed", "high"), target="a100")  # type: ignore[arg-type]
