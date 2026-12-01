"""The batch-size cache key: a hash of what sets single-device peak memory.

Fingerprint the *built* objects, not recipe fields: a forgotten recipe field
then cannot silently reuse a wrong batch size.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.optim import Optimizer

from dl_toolbox.base.hashing.identity import hash_payload


def device_signature(device: torch.device) -> dict:
    """Memory-relevant hardware + library identity. CPU and CUDA both covered."""
    if not isinstance(device, torch.device):
        raise TypeError(f"device must be torch.device, got {type(device)!r}")
    libraries = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    if device.type != "cuda":
        return {"kind": device.type, "libraries": libraries}
    major, minor = torch.cuda.get_device_capability(device)
    return {
        "kind": "cuda",
        "name": torch.cuda.get_device_name(device),
        "capability": [int(major), int(minor)],
        "libraries": libraries,
    }


def _tensor_shapes(named: object) -> list[list]:
    rows: list[list] = []
    for name, tensor in named:
        rows.append([name, list(tensor.shape), str(tensor.dtype)])
    rows.sort(key=lambda row: row[0])
    return rows


def model_signature(model: nn.Module) -> dict:
    """Module structure + parameter/buffer shapes and dtypes. No values."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be nn.Module, got {type(model)!r}")
    modules = sorted(
        f"{name}:{type(module).__qualname__}" for name, module in model.named_modules()
    )
    return {
        "modules": modules,
        "parameters": _tensor_shapes(model.named_parameters()),
        "buffers": _tensor_shapes(model.named_buffers()),
    }


def optimizer_signature(optimizer: Optimizer) -> dict:
    """Optimizer class and param-group count. State size follows from the class."""
    if not isinstance(optimizer, Optimizer):
        raise TypeError(f"optimizer must be Optimizer, got {type(optimizer)!r}")
    return {
        "class": type(optimizer).__qualname__,
        "param_groups": len(optimizer.param_groups),
    }


def batch_size_fingerprint(
    *,
    model: nn.Module,
    optimizer: Optimizer,
    precision_flag: str,
    largest_input_shape: Sequence[int],
    budget_gb: float,
    device: torch.device,
) -> str:
    """Full SHA-256 over the memory-determining inputs. Match this on both sides."""
    if not isinstance(precision_flag, str) or not precision_flag:
        raise ValueError(f"precision_flag must be a non-empty str, got {precision_flag!r}")
    shape = [int(dim) for dim in largest_input_shape]
    if any(dim < 1 for dim in shape):
        raise ValueError(f"largest_input_shape dims must be >= 1, got {list(largest_input_shape)!r}")
    if isinstance(budget_gb, bool) or not isinstance(budget_gb, (int, float)) or budget_gb <= 0:
        raise ValueError(f"budget_gb must be a number > 0, got {budget_gb!r}")
    payload = {
        "model": model_signature(model),
        "optimizer": optimizer_signature(optimizer),
        "precision_flag": precision_flag,
        "largest_input_shape": shape,
        "budget_gb": float(budget_gb),
        "device": device_signature(device),
    }
    return hash_payload(payload)
