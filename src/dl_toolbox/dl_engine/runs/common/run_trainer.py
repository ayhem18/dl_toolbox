"""Lightning Trainer mapping shared by train/val and train-only. Not GPU picking."""

from __future__ import annotations

from collections.abc import Sequence

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.callbacks.checkpoint import Checkpoint

from dl_toolbox.dl_engine.runs.common.run_config import Accelerator, Strategy, TrainerConfig


class FitError(ValueError):
    pass


def parse_extra_callbacks(extra_callbacks: object) -> list[L.Callback]:
    """Project callbacks that fit() places before its own.

    Checkpointing belongs to InspectableCheckpointer and early stopping to
    TrainerConfig. An extra Checkpoint or EarlyStopping would be a second
    owner of the same decision, so both are rejected.
    """
    if not isinstance(extra_callbacks, (list, tuple)):
        raise TypeError(
            "extra_callbacks must be a list or tuple of lightning Callbacks, "
            f"got {type(extra_callbacks)!r}"
        )
    items: Sequence[object] = extra_callbacks
    n_items = len(items)
    parsed: list[L.Callback] = [None] * n_items  # type: ignore[list-item]
    for i in range(n_items):
        item = items[i]
        if not isinstance(item, L.Callback):
            raise TypeError(
                f"extra_callbacks[{i}] must be a lightning Callback, got {type(item)!r}"
            )
        if isinstance(item, Checkpoint):
            raise FitError(
                f"extra_callbacks[{i}] is a Checkpoint ({type(item).__name__}); "
                "checkpointing is owned by the InspectableCheckpointer"
            )
        if isinstance(item, EarlyStopping):
            raise FitError(
                f"extra_callbacks[{i}] is EarlyStopping; early stopping is owned "
                "by TrainerConfig.early_stopping"
            )
        parsed[i] = item
    return parsed


def lightning_devices(
    *, accelerator: str, devices: tuple[int, ...]
) -> int | list[int]:
    if accelerator == Accelerator.CPU:
        return 1
    return list(devices)


def lightning_strategy(strategy: str) -> str:
    if strategy == Strategy.DDP:
        return "ddp"
    return "auto"


def require_single_machine(*, trainer: L.Trainer, config: TrainerConfig) -> None:
    if int(trainer.num_nodes) > 1:
        raise FitError(
            f"this run is single-machine; num_nodes={trainer.num_nodes} is illegal"
        )
    world_size = int(trainer.world_size)
    if config.strategy == Strategy.DDP:
        if world_size != len(config.devices):
            raise FitError(
                "ddp world_size must equal len(devices), "
                f"got world_size={world_size} devices={config.devices!r}"
            )
        return
    if world_size != 1:
        raise FitError(f"single_device world_size must be 1, got {world_size}")
