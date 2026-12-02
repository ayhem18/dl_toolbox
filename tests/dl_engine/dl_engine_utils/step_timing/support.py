from __future__ import annotations

import time
from pathlib import Path

import lightning as L
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from dl_toolbox.base.file_management.directory import Directory, DirectoryParsePolicy

from dl_toolbox.dl_engine.dl_engine_utils.step_timing.probe import StepTimingProbe


# ~1.5 GHz clock: 15M cycles is roughly 10 ms of GPU time.
GPU_BUSY_CYCLES = 15_000_000


class TinyModule(L.LightningModule):
    """Tiny linear stack. Optional simulated GPU work and an in-body host sync.

    `gpu_busy_cycles` runs torch.cuda._sleep in the forward: one spinning GPU thread that keeps a
    kernel running (busy for nvidia-smi and the device clock) with no memory or power load, so
    GPU-bound behaviour can be tested on a laptop without heavy matmuls.
    """

    def __init__(self, *, width: int, depth: int, sync_in_body: bool, gpu_busy_cycles: int = 0) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth)])
        self.sync_in_body = sync_in_body
        self.gpu_busy_cycles = gpu_busy_cycles

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return x

    def training_step(self, batch, batch_idx):
        del batch_idx
        x, y = batch
        x = x[:, : self.layers[0].in_features]  # wide copy tests ship extra columns
        if self.gpu_busy_cycles:
            torch.cuda._sleep(self.gpu_busy_cycles)
        loss = nn.functional.mse_loss(self._forward(x), y)
        if self.sync_in_body:
            loss.item()
        return loss

    def validation_step(self, batch, batch_idx):
        del batch_idx
        x, y = batch
        return nn.functional.mse_loss(self._forward(x), y)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=1e-3)


class SleepyDataset(Dataset):
    def __init__(self, *, n: int, width: int, sleep_s: float) -> None:
        self.x = torch.randn(n, width)
        self.sleep_s = sleep_s

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, index: int):
        time.sleep(self.sleep_s)
        return self.x[index], self.x[index]


def tensor_loader(*, n: int, width: int, batch_size: int, pin_memory: bool = False) -> DataLoader:
    x = torch.randn(n, width)
    return DataLoader(
        TensorDataset(x, x.clone()), batch_size=batch_size, shuffle=False, pin_memory=pin_memory
    )


def probe_in(tmp_path: Path) -> StepTimingProbe:
    out = Directory.from_absolute(path=tmp_path / "step_timing", policy=DirectoryParsePolicy.CREATE)
    return StepTimingProbe(output=out)


def quiet_trainer(*, accelerator: str, max_epochs: int, callbacks: list, accumulate: int = 1) -> L.Trainer:
    return L.Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=max_epochs,
        accumulate_grad_batches=accumulate,
        callbacks=callbacks,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
