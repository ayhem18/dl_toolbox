"""Precision intent -> Lightning flag for this machine.

Contract: standards/contract/proposals/precision.md. 16 and 32 bits only.
"""

from __future__ import annotations

import warnings
from typing import Literal, Self

import torch
from pydantic import BaseModel, ConfigDict, model_validator

from dl_toolbox.base.parsing.parse_utils import one_of_message, parse_one_of

_STRICT = ConfigDict(extra="forbid", frozen=True, strict=True)

# Native bf16 tensor-core math starts at Ampere (sm80).
NATIVE_BF16_MIN_MAJOR = 8


class LightningPrecisionFlag:
    FP32_TRUE = "32-true"
    BF16_TRUE = "bf16-true"
    BF16_MIXED = "bf16-mixed"
    FP16_MIXED = "16-mixed"


class PrecisionAccelerator:
    GPU = "gpu"
    CPU = "cpu"


class PrecisionResolutionError(ValueError):
    """The intent has no legal realization on this machine."""


class PrecisionFallbackWarning(UserWarning):
    """The intent was realized by a substitute with different behavior."""


class PrecisionConfig(BaseModel):
    """Intent: hashed with the recipe."""

    model_config = _STRICT

    compute_family: Literal[16, 32]
    storage_family: Literal[16, 32]
    fp32_matmul_precision: Literal["highest", "high", "medium"]

    @model_validator(mode="after")
    def _legal_families(self) -> Self:
        if self.compute_family == 32 and self.storage_family != 32:
            raise ValueError(
                "compute_family 32 requires storage_family 32, "
                f"got storage_family {self.storage_family}"
            )
        return self


class PrecisionTarget:
    """The machine a run resolves against: accelerator + each GPU's capability."""

    def __init__(
        self,
        *,
        accelerator: str,
        device_capabilities: tuple[tuple[int, int], ...],
    ) -> None:
        self.accelerator = parse_one_of(
            accelerator,
            allowed=(PrecisionAccelerator.GPU, PrecisionAccelerator.CPU),
            label="accelerator",
            error_type=ValueError,
            error_message=one_of_message,
        )
        if not isinstance(device_capabilities, tuple):
            raise TypeError(
                "device_capabilities must be a tuple, "
                f"got {type(device_capabilities)!r}"
            )
        n_devices = len(device_capabilities)
        if self.accelerator == PrecisionAccelerator.CPU and n_devices != 0:
            raise ValueError(
                f"cpu target takes no device capabilities, got {device_capabilities!r}"
            )
        if self.accelerator == PrecisionAccelerator.GPU and n_devices == 0:
            raise ValueError("gpu target needs at least one device capability")
        for i in range(n_devices):
            _check_capability(device_capabilities[i], index=i)
        self.device_capabilities = device_capabilities

    @classmethod
    def from_devices(
        cls, *, accelerator: str, devices: tuple[int, ...]
    ) -> PrecisionTarget:
        """Read capabilities from torch for the given (visible) GPU indices."""
        if not isinstance(devices, tuple):
            raise TypeError(f"devices must be a tuple, got {type(devices)!r}")
        if accelerator != PrecisionAccelerator.GPU:
            return cls(accelerator=accelerator, device_capabilities=())
        if not torch.cuda.is_available():
            raise PrecisionResolutionError("accelerator 'gpu' but CUDA is not available")
        n_devices = len(devices)
        capabilities: list[tuple[int, int]] = [(0, 0)] * n_devices
        for i in range(n_devices):
            major, minor = torch.cuda.get_device_capability(devices[i])
            capabilities[i] = (int(major), int(minor))
        return cls(accelerator=accelerator, device_capabilities=tuple(capabilities))

    def has_native_bf16(self) -> bool:
        """CPU always; GPU only if every device is sm80+."""
        if self.accelerator == PrecisionAccelerator.CPU:
            return True
        n_devices = len(self.device_capabilities)
        for i in range(n_devices):
            if self.device_capabilities[i][0] < NATIVE_BF16_MIN_MAJOR:
                return False
        return True


class ResolvedPrecision:
    """Realization: recorded next to the run, never hashed."""

    def __init__(
        self,
        *,
        lightning_flag: str,
        fp32_matmul_precision: str,
        fallback_from: str | None,
    ) -> None:
        self.lightning_flag = lightning_flag
        self.fp32_matmul_precision = fp32_matmul_precision
        self.fallback_from = fallback_from

    def to_dict(self) -> dict[str, str | None]:
        return {
            "lightning_flag": self.lightning_flag,
            "fp32_matmul_precision": self.fp32_matmul_precision,
            "fallback_from": self.fallback_from,
        }


def resolve_precision(
    config: PrecisionConfig, *, target: PrecisionTarget
) -> ResolvedPrecision:
    if not isinstance(config, PrecisionConfig):
        raise TypeError(f"config must be PrecisionConfig, got {type(config)!r}")
    if not isinstance(target, PrecisionTarget):
        raise TypeError(f"target must be PrecisionTarget, got {type(target)!r}")
    matmul = config.fp32_matmul_precision
    if config.compute_family == 32:
        return _resolved(LightningPrecisionFlag.FP32_TRUE, matmul)
    native_bf16 = target.has_native_bf16()
    if config.storage_family == 16:
        if not native_bf16:
            raise PrecisionResolutionError(
                "storage_family 16 needs native bf16 (compute capability >= "
                f"{NATIVE_BF16_MIN_MAJOR}.0), got {_describe(target)}; "
                "set storage_family to 32"
            )
        return _resolved(LightningPrecisionFlag.BF16_TRUE, matmul)
    if native_bf16:
        return _resolved(LightningPrecisionFlag.BF16_MIXED, matmul)
    warnings.warn(
        f"no native bf16 on {_describe(target)}: using '16-mixed' instead of "
        "'bf16-mixed'. fp16 brings GradScaler: steps with inf/nan gradients are "
        "skipped (the LR scheduler still steps), one host sync per step, and no "
        "gradient clipping with fused optimizers.",
        PrecisionFallbackWarning,
        stacklevel=2,
    )
    return ResolvedPrecision(
        lightning_flag=LightningPrecisionFlag.FP16_MIXED,
        fp32_matmul_precision=matmul,
        fallback_from=LightningPrecisionFlag.BF16_MIXED,
    )


def apply_fp32_matmul_precision(resolved: ResolvedPrecision) -> None:
    """Set the process-global matmul precision. Call in every training process."""
    if not isinstance(resolved, ResolvedPrecision):
        raise TypeError(f"resolved must be ResolvedPrecision, got {type(resolved)!r}")
    torch.set_float32_matmul_precision(resolved.fp32_matmul_precision)


def _resolved(flag: str, matmul: str) -> ResolvedPrecision:
    return ResolvedPrecision(
        lightning_flag=flag, fp32_matmul_precision=matmul, fallback_from=None
    )


def _describe(target: PrecisionTarget) -> str:
    n_devices = len(target.device_capabilities)
    parts: list[str] = [""] * n_devices
    for i in range(n_devices):
        major, minor = target.device_capabilities[i]
        parts[i] = f"{major}.{minor}"
    return f"compute capabilities ({', '.join(parts)})"


def _check_capability(capability: object, *, index: int) -> None:
    if not isinstance(capability, tuple) or len(capability) != 2:
        raise TypeError(
            f"device_capabilities[{index}] must be a (major, minor) tuple, "
            f"got {capability!r}"
        )
    for part in capability:
        if isinstance(part, bool) or not isinstance(part, int) or part < 0:
            raise ValueError(
                f"device_capabilities[{index}] must hold ints >= 0, got {capability!r}"
            )
