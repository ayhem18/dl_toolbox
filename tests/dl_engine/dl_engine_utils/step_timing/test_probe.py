from __future__ import annotations

import json
from pathlib import Path

import lightning as L
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from dl_toolbox.dl_engine.dl_engine_utils.step_timing import (
    Clocks,
    StepKind,
    Verdict,
    load_epoch_timings,
)
from dl_toolbox.dl_engine.dl_engine_utils.step_timing.report import summarize
from tests.dl_engine.dl_engine_utils.step_timing.support import (
    GPU_BUSY_CYCLES,
    SleepyDataset,
    TinyModule,
    probe_in,
    quiet_trainer,
    tensor_loader,
)

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


class _HookOrder(L.Callback):
    def __init__(self) -> None:
        self.events: list[str] = []
        self.batch_devices: list[str] = []

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.events.append("train_batch_start")
        self.batch_devices.append(batch[0].device.type)

    def on_before_zero_grad(self, trainer, pl_module, optimizer):
        self.events.append("before_zero_grad")

    def on_before_backward(self, trainer, pl_module, loss):
        self.events.append("before_backward")

    def on_after_backward(self, trainer, pl_module):
        self.events.append("after_backward")

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        self.events.append("before_optimizer_step")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.events.append("train_batch_end")

    def on_validation_start(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self.events.append("validation_start")

    def on_train_epoch_end(self, trainer, pl_module):
        self.events.append("train_epoch_end")


def _assert_hook_order(accelerator: str) -> _HookOrder:
    order = _HookOrder()
    trainer = quiet_trainer(accelerator=accelerator, max_epochs=1, callbacks=[order])
    trainer.fit(
        TinyModule(width=4, depth=1, sync_in_body=False),
        train_dataloaders=tensor_loader(n=4, width=4, batch_size=2),
        val_dataloaders=tensor_loader(n=2, width=4, batch_size=2),
    )
    # Claim 3: zero_grad sits in body, the optimizer step before on_train_batch_end.
    assert order.events[:6] == [
        "train_batch_start",
        "before_zero_grad",
        "before_backward",
        "after_backward",
        "before_optimizer_step",
        "train_batch_end",
    ]
    # Claim 2: validation runs inside the epoch, before on_train_epoch_end.
    assert order.events.index("validation_start") < order.events.index("train_epoch_end")
    return order


def test_lightning_hook_order_cpu() -> None:
    _assert_hook_order("cpu")


@needs_cuda
def test_lightning_batch_is_on_device_at_train_batch_start() -> None:
    order = _assert_hook_order("gpu")
    assert set(order.batch_devices) == {"cuda"}  # Claim 1


def test_cpu_run_is_host_only_skips_sanity_val_and_writes_files(tmp_path: Path) -> None:
    probe = probe_in(tmp_path)
    trainer = quiet_trainer(accelerator="cpu", max_epochs=3, callbacks=[probe])
    trainer.fit(
        TinyModule(width=8, depth=2, sync_in_body=False),
        train_dataloaders=tensor_loader(n=10, width=8, batch_size=2),
        val_dataloaders=tensor_loader(n=6, width=8, batch_size=2),
    )
    out = probe.output
    for name in ("fingerprint.json", "summary.json", "report.txt"):
        assert (out / name).is_file(), name
    timings = load_epoch_timings(directory=out)
    assert [t.epoch for t in timings] == [0, 1, 2]
    for t in timings:
        assert t.clocks == Clocks.HOST_ONLY
        assert t.train.n_steps == 5
        assert t.val is not None and t.val.n_steps == 3  # sanity-check batches not recorded
        assert t.overhead_ns >= 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["diagnosis"]["verdict"] == Verdict.UNDETERMINED
    assert summary["steady_from_epoch"] == 1


def test_train_only_and_accumulation(tmp_path: Path) -> None:
    probe = probe_in(tmp_path)
    trainer = quiet_trainer(accelerator="cpu", max_epochs=1, callbacks=[probe], accumulate=4)
    trainer.fit(
        TinyModule(width=4, depth=1, sync_in_body=False),
        train_dataloaders=tensor_loader(n=20, width=4, batch_size=2),
    )
    (timing,) = probe.timings
    assert timing.val is None
    kinds = timing.train.step_kind.tolist()
    assert kinds == [StepKind.MICRO] * 3 + [StepKind.STEPPING] + [StepKind.MICRO] * 3 + [
        StepKind.STEPPING
    ] + [StepKind.MICRO, StepKind.STEPPING]  # 10 batches: last batch always steps


def _gpu_summary(tmp_path: Path, *, module: TinyModule, loader: DataLoader) -> dict:
    probe = probe_in(tmp_path)
    trainer = quiet_trainer(accelerator="gpu", max_epochs=3, callbacks=[probe])
    trainer.fit(module, train_dataloaders=loader)
    timings = probe.timings
    assert all(t.clocks == Clocks.HOST_AND_DEVICE for t in timings)
    assert all(int(t.train.device_ns[0, 0]) == 0 for t in timings)
    return summarize(
        timings,
        fingerprint=json.loads((probe.output / "fingerprint.json").read_text()),
        run_windows_s=json.loads((probe.output / "run_windows.json").read_text()),
    )


def _require_busy_samples(diag: dict) -> None:
    if not diag["gpu_busy_samples"]:
        pytest.skip("nvidia-smi gave no utilization samples on this machine")


@needs_cuda
def test_gpu_host_bound(tmp_path: Path) -> None:
    loader = DataLoader(SleepyDataset(n=1000, width=32, sleep_s=0.002), batch_size=2)  # ~2 s epochs: > 1 s settle
    summary = _gpu_summary(tmp_path, module=TinyModule(width=32, depth=1, sync_in_body=False), loader=loader)
    diag = summary["diagnosis"]
    _require_busy_samples(diag)
    assert diag["verdict"] == Verdict.HOST_BOUND, diag
    assert diag["between_steps_share"] > 0.5


@needs_cuda
def test_gpu_bound_with_pinned_batches(tmp_path: Path) -> None:
    # ~10 ms of simulated GPU work per step, 200 steps per epoch; batch 2 x 32 floats.
    loader = tensor_loader(n=400, width=32, batch_size=2, pin_memory=True)
    module = TinyModule(width=32, depth=1, sync_in_body=False, gpu_busy_cycles=GPU_BUSY_CYCLES)
    summary = _gpu_summary(tmp_path, module=module, loader=loader)
    diag = summary["diagnosis"]
    _require_busy_samples(diag)
    assert diag["verdict"] == Verdict.GPU_BOUND, diag
    assert diag["steps_ahead"]["start"] > 0.5, diag["steps_ahead"]  # the host queues work ahead
    assert not any(f["flag"].startswith("QUEUE_DRAINS") for f in diag["flags"]), diag["flags"]


@needs_cuda
def test_pageable_batches_drain_the_queue_every_step(tmp_path: Path) -> None:
    # 2 rows x 1M floats = 8 MB pageable batch (a plain memory copy; compute stays tiny).
    # Observed on torch 2.7: a 1 KB pageable batch is staged without draining the queue, an
    # 8 MB one drains it every step. The flag only fires when the drain is measured.
    wide = TensorDataset(torch.randn(20, 1_048_576), torch.randn(20, 32))
    loader = DataLoader(wide, batch_size=2, pin_memory=False)
    module = TinyModule(width=32, depth=1, sync_in_body=False, gpu_busy_cycles=GPU_BUSY_CYCLES)
    summary = _gpu_summary(tmp_path, module=module, loader=loader)
    flags = {f["flag"] for f in summary["diagnosis"]["flags"]}
    assert "PAGEABLE_BATCH_COPY" in flags, summary["diagnosis"]


@needs_cuda
def test_gpu_sync_in_body_is_flagged(tmp_path: Path) -> None:
    loader = tensor_loader(n=100, width=32, batch_size=2, pin_memory=True)
    module = TinyModule(width=32, depth=1, sync_in_body=True, gpu_busy_cycles=GPU_BUSY_CYCLES)
    summary = _gpu_summary(tmp_path, module=module, loader=loader)
    flags = {f["flag"] for f in summary["diagnosis"]["flags"]}
    # loss.item() at the end of training_step: the host waits for the forward, so the GPU has
    # nothing queued when on_before_backward fires.
    assert "QUEUE_DRAINS_AT_BEFORE_BACKWARD" in flags, summary["diagnosis"]
    assert np.isfinite(summary["diagnosis"]["steps_ahead"]["before_backward"])
