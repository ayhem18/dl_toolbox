"""Where a timed run ran: hardware, library versions, numeric settings, loader settings.

Not identity: the same recipe on two servers must hash the same.
Contract: dl_toolbox/standards/contract/step_timing.md, Part C.5.
"""

from __future__ import annotations

import os
import platform
import sys
from typing import Any

import lightning as L
import torch
from torch.utils.data import DataLoader

UNKNOWN = "unknown"


def loader_fingerprint(loader: object) -> dict[str, Any]:
    if not isinstance(loader, DataLoader):
        return {"type": type(loader).__name__}
    try:
        n_items: int | str = len(loader.dataset)  # type: ignore[arg-type]
    except TypeError:
        n_items = UNKNOWN
    return {
        "type": "DataLoader",
        "batch_size": loader.batch_size,
        "num_workers": loader.num_workers,
        "pin_memory": loader.pin_memory,
        "persistent_workers": loader.persistent_workers,
        "prefetch_factor": loader.prefetch_factor,
        "drop_last": loader.drop_last,
        "dataset_items": n_items,
    }


def device_fingerprint(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"type": device.type}
    index = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    major, minor = torch.cuda.get_device_capability(index)
    return {
        "type": "cuda",
        "index": index,
        "name": props.name,
        "compute_capability": [major, minor],
        "total_memory_gib": round(props.total_memory / 2**30, 2),
        "multiprocessors": props.multi_processor_count,
    }


def run_fingerprint(*, trainer: L.Trainer, pl_module: L.LightningModule) -> dict[str, Any]:
    return {
        "host": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "python": sys.version.split()[0],
        },
        "libraries": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "lightning": L.__version__,
        },
        "numerics": {
            "trainer_precision": str(trainer.precision),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "trainer": {
            "world_size": int(trainer.world_size),
            "accumulate_grad_batches": int(trainer.accumulate_grad_batches),
            "max_epochs": trainer.max_epochs,
            "num_training_batches": _finite_or_unknown(trainer.num_training_batches),
        },
        "device": device_fingerprint(pl_module.device),
        "loaders": {"train": loader_fingerprint(trainer.train_dataloader)},
    }


def train_batch_size(fingerprint: dict[str, Any]) -> int | None:
    size = fingerprint.get("loaders", {}).get("train", {}).get("batch_size")
    return size if isinstance(size, int) else None


def _finite_or_unknown(value: object) -> int | str:
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return UNKNOWN
