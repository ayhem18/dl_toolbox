"""Precision intent -> Lightning flag, by validation (no fallback).

The config names the behavior exactly (section 1a of
standards/contract/proposals/batch_size_single_device.md). The device only gates
legality: an unsupported pair is an error, and the user writes a config for that
machine. 16 and 32 bits only; ``16-true`` is never produced.

Single representative device: homogeneous GPUs are assumed (the user's servers),
so one device's capability decides legality for the run.
"""

from __future__ import annotations

from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict

_STRICT = ConfigDict(extra="forbid", frozen=True, strict=True)

# Native bf16 tensor-core math starts at Ampere (sm80); fp16 tensor cores at Volta (sm70).
NATIVE_BF16_MIN_MAJOR = 8
FP16_TENSOR_CORE_MIN_MAJOR = 7


class PrecisionMode:
    FP32 = "fp32"
    BF16_MIXED = "bf16_mixed"
    FP16_MIXED = "fp16_mixed"
    BF16_TRUE = "bf16_true"


_MODE_TO_FLAG = {
    PrecisionMode.FP32: "32-true",
    PrecisionMode.BF16_MIXED: "bf16-mixed",
    PrecisionMode.FP16_MIXED: "16-mixed",
    PrecisionMode.BF16_TRUE: "bf16-true",
}


class PrecisionResolutionError(ValueError):
    """The precision mode is illegal on this device."""


class PrecisionConfig(BaseModel):
    """Intent, hashed with the recipe. Maps 1:1 to a Lightning flag."""

    model_config = _STRICT

    mode: Literal["fp32", "bf16_mixed", "fp16_mixed", "bf16_true"]
    fp32_matmul_precision: Literal["highest", "high", "medium"]


class PrecisionTarget:
    """The single device a run resolves against (CPU, or one CUDA capability)."""

    def __init__(self, *, kind: str, capability: tuple[int, int] | None) -> None:
        if kind not in ("cpu", "cuda"):
            raise ValueError(f"kind must be 'cpu' or 'cuda', got {kind!r}")
        if kind == "cpu" and capability is not None:
            raise ValueError(f"cpu target takes no capability, got {capability!r}")
        if kind == "cuda":
            if not isinstance(capability, tuple) or len(capability) != 2:
                raise TypeError(f"cuda capability must be a (major, minor) tuple, got {capability!r}")
            for part in capability:
                if isinstance(part, bool) or not isinstance(part, int) or part < 0:
                    raise ValueError(f"capability must hold ints >= 0, got {capability!r}")
        self.kind = kind
        self.capability = capability

    @classmethod
    def from_device(cls, device: torch.device) -> PrecisionTarget:
        if not isinstance(device, torch.device):
            raise TypeError(f"device must be torch.device, got {type(device)!r}")
        if device.type != "cuda":
            return cls(kind="cpu", capability=None)
        if not torch.cuda.is_available():
            raise PrecisionResolutionError("device is cuda but CUDA is not available")
        major, minor = torch.cuda.get_device_capability(device)
        return cls(kind="cuda", capability=(int(major), int(minor)))

    def has_native_bf16(self) -> bool:
        if self.kind == "cpu":
            return True
        return self.capability[0] >= NATIVE_BF16_MIN_MAJOR

    def has_fp16_tensor_cores(self) -> bool:
        if self.kind == "cpu":
            return False
        return self.capability[0] >= FP16_TENSOR_CORE_MIN_MAJOR

    def describe(self) -> str:
        if self.kind == "cpu":
            return "cpu"
        return f"cuda compute capability {self.capability[0]}.{self.capability[1]}"


class ResolvedPrecision:
    """Deterministic from the config; not recorded as realization."""

    def __init__(self, *, lightning_flag: str, fp32_matmul_precision: str) -> None:
        self.lightning_flag = lightning_flag
        self.fp32_matmul_precision = fp32_matmul_precision

    def to_dict(self) -> dict[str, str]:
        return {
            "lightning_flag": self.lightning_flag,
            "fp32_matmul_precision": self.fp32_matmul_precision,
        }


def resolve_precision(
    config: PrecisionConfig, *, target: PrecisionTarget
) -> ResolvedPrecision:
    if not isinstance(config, PrecisionConfig):
        raise TypeError(f"config must be PrecisionConfig, got {type(config)!r}")
    if not isinstance(target, PrecisionTarget):
        raise TypeError(f"target must be PrecisionTarget, got {type(target)!r}")
    mode = config.mode
    if mode in (PrecisionMode.BF16_MIXED, PrecisionMode.BF16_TRUE) and not target.has_native_bf16():
        raise PrecisionResolutionError(
            f"{mode!r} needs native bf16 (compute capability >= {NATIVE_BF16_MIN_MAJOR}.0), "
            f"got {target.describe()}; write an fp16_mixed config for this machine"
        )
    if mode == PrecisionMode.FP16_MIXED and not target.has_fp16_tensor_cores():
        raise PrecisionResolutionError(
            f"'fp16_mixed' needs CUDA fp16 tensor cores (compute capability >= "
            f"{FP16_TENSOR_CORE_MIN_MAJOR}.0), got {target.describe()}"
        )
    return ResolvedPrecision(
        lightning_flag=_MODE_TO_FLAG[mode],
        fp32_matmul_precision=config.fp32_matmul_precision,
    )


def apply_fp32_matmul_precision(resolved: ResolvedPrecision) -> None:
    """Set the process-global matmul precision. Call in every training process."""
    if not isinstance(resolved, ResolvedPrecision):
        raise TypeError(f"resolved must be ResolvedPrecision, got {type(resolved)!r}")
    torch.set_float32_matmul_precision(resolved.fp32_matmul_precision)
