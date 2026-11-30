from __future__ import annotations

import itertools
import warnings

import pytest
import torch
from pydantic import ValidationError

from dl_toolbox.dl_engine.dl_engine_utils.precision.resolve import (
    PrecisionConfig,
    PrecisionFallbackWarning,
    PrecisionResolutionError,
    PrecisionTarget,
    ResolvedPrecision,
    apply_fp32_matmul_precision,
    resolve_precision,
)

MATMULS = ("highest", "high", "medium")
LEGAL_FAMILIES = ((32, 32), (16, 16), (16, 32))

# name -> (target, has native bf16 on every device)
TARGETS = {
    "cpu": (PrecisionTarget(accelerator="cpu", device_capabilities=()), True),
    "v100": (PrecisionTarget(accelerator="gpu", device_capabilities=((7, 0),)), False),
    "a100": (PrecisionTarget(accelerator="gpu", device_capabilities=((8, 0),)), True),
    "h100": (PrecisionTarget(accelerator="gpu", device_capabilities=((9, 0),)), True),
    "rtx3070": (PrecisionTarget(accelerator="gpu", device_capabilities=((8, 6),)), True),
    "8x_v100": (
        PrecisionTarget(accelerator="gpu", device_capabilities=((7, 0),) * 8),
        False,
    ),
    "a100_plus_v100": (
        PrecisionTarget(accelerator="gpu", device_capabilities=((8, 0), (7, 0))),
        False,
    ),
}

# The contract table: (compute, storage, native bf16) -> flag, fallback_from;
# None means PrecisionResolutionError.
EXPECTED = {
    (32, 32, True): ("32-true", None),
    (32, 32, False): ("32-true", None),
    (16, 16, True): ("bf16-true", None),
    (16, 16, False): None,
    (16, 32, True): ("bf16-mixed", None),
    (16, 32, False): ("16-mixed", "bf16-mixed"),
}


def _config(compute: int, storage: int, matmul: str) -> PrecisionConfig:
    return PrecisionConfig.model_validate(
        {
            "compute_family": compute,
            "storage_family": storage,
            "fp32_matmul_precision": matmul,
        }
    )


def test_every_legal_config_on_every_target_matches_contract_table() -> None:
    for (compute, storage), matmul, name in itertools.product(
        LEGAL_FAMILIES, MATMULS, TARGETS
    ):
        target, native = TARGETS[name]
        expected = EXPECTED[(compute, storage, native)]
        config = _config(compute, storage, matmul)
        label = f"{compute}/{storage}/{matmul} on {name}"
        if expected is None:
            with pytest.raises(PrecisionResolutionError, match="storage_family to 32"):
                resolve_precision(config, target=target)
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolved = resolve_precision(config, target=target)
        flag, fallback_from = expected
        assert resolved.lightning_flag == flag, label
        assert resolved.fallback_from == fallback_from, label
        assert resolved.fp32_matmul_precision == matmul, label
        fallback_warnings = [
            w for w in caught if issubclass(w.category, PrecisionFallbackWarning)
        ]
        assert len(fallback_warnings) == (1 if fallback_from else 0), label


def test_16_true_is_never_produced() -> None:
    for (compute, storage), matmul, name in itertools.product(
        LEGAL_FAMILIES, MATMULS, TARGETS
    ):
        target, _ = TARGETS[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PrecisionFallbackWarning)
            try:
                resolved = resolve_precision(_config(compute, storage, matmul), target=target)
            except PrecisionResolutionError:
                continue
        assert resolved.lightning_flag != "16-true"


def test_fallback_warning_names_the_scaler_consequences() -> None:
    target, _ = TARGETS["v100"]
    with pytest.warns(PrecisionFallbackWarning, match="GradScaler"):
        resolve_precision(_config(16, 32, "high"), target=target)


def test_fp32_compute_with_16_bit_storage_is_rejected() -> None:
    for matmul in MATMULS:
        with pytest.raises(ValidationError, match="requires storage_family 32"):
            _config(32, 16, matmul)


@pytest.mark.parametrize(
    "payload",
    [
        {"compute_family": 8, "storage_family": 32, "fp32_matmul_precision": "high"},
        {"compute_family": 16, "storage_family": 64, "fp32_matmul_precision": "high"},
        {"compute_family": "16", "storage_family": 32, "fp32_matmul_precision": "high"},
        {"compute_family": True, "storage_family": 32, "fp32_matmul_precision": "high"},
        {"compute_family": 16, "storage_family": 32, "fp32_matmul_precision": "low"},
        {"compute_family": 16, "storage_family": 32},
        {
            "compute_family": 16,
            "storage_family": 32,
            "fp32_matmul_precision": "high",
            "precision": "16-mixed",
        },
    ],
)
def test_malformed_config_is_rejected(payload: dict) -> None:
    with pytest.raises(ValidationError):
        PrecisionConfig.model_validate(payload)


def test_config_is_frozen() -> None:
    config = _config(16, 32, "high")
    with pytest.raises(ValidationError):
        config.storage_family = 16  # type: ignore[misc]


@pytest.mark.parametrize(
    ("accelerator", "capabilities", "error"),
    [
        ("tpu", (), ValueError),
        ("cpu", ((8, 0),), ValueError),
        ("gpu", (), ValueError),
        ("gpu", [(8, 0)], TypeError),
        ("gpu", ((8,),), TypeError),
        ("gpu", ((8, -1),), ValueError),
        ("gpu", ((True, 0),), ValueError),
    ],
)
def test_malformed_target_is_rejected(accelerator, capabilities, error) -> None:
    with pytest.raises(error):
        PrecisionTarget(accelerator=accelerator, device_capabilities=capabilities)


def test_cpu_target_from_devices_reads_nothing() -> None:
    target = PrecisionTarget.from_devices(accelerator="cpu", devices=())
    assert target.device_capabilities == ()
    assert target.has_native_bf16() is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_gpu_target_from_devices_reads_capability() -> None:
    target = PrecisionTarget.from_devices(accelerator="gpu", devices=(0,))
    assert target.device_capabilities == (torch.cuda.get_device_capability(0),)


def test_apply_sets_the_torch_global() -> None:
    before = torch.get_float32_matmul_precision()
    try:
        for matmul in MATMULS:
            apply_fp32_matmul_precision(
                ResolvedPrecision(
                    lightning_flag="32-true",
                    fp32_matmul_precision=matmul,
                    fallback_from=None,
                )
            )
            assert torch.get_float32_matmul_precision() == matmul
    finally:
        torch.set_float32_matmul_precision(before)


def test_resolve_rejects_raw_values() -> None:
    target, _ = TARGETS["a100"]
    with pytest.raises(TypeError):
        resolve_precision("bf16-mixed", target=target)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_precision(_config(16, 32, "high"), target="a100")  # type: ignore[arg-type]
