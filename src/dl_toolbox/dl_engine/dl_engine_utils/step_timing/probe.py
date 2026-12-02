"""StepTimingProbe: records hook-boundary timestamps on the host clock and, on CUDA, the device clock.

Invariant: no host<->device sync inside a step. One event.synchronize() per epoch close.
The probe never reads the batch, the outputs, or module state.
Contract: dl_toolbox/standards/contract/step_timing.md, Part C.2.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import torch

from dl_toolbox.base.file_management.directory import Directory, DirectorySpec

from dl_toolbox.dl_engine.dl_engine_utils.step_timing.entity import (
    PHASE_BOUNDARIES,
    Boundary,
    Clocks,
    EpochTiming,
    Phase,
    PhaseTimeline,
    StepKind,
    TimingError,
    UtilizationSamples,
)
from dl_toolbox.dl_engine.dl_engine_utils.step_timing.fingerprint import (
    loader_fingerprint,
    run_fingerprint,
)
from dl_toolbox.dl_engine.dl_engine_utils.step_timing.report import render_report, summarize
from dl_toolbox.dl_engine.dl_engine_utils.step_timing.utilization import GpuUtilizationSampler

FINGERPRINT_FILENAME = "fingerprint.json"
SUMMARY_FILENAME = "summary.json"
REPORT_FILENAME = "report.txt"
RUN_WINDOWS_FILENAME = "run_windows.json"


class _EventPool:
    """CUDA timing events reused across epochs. Grows, never shrinks."""

    def __init__(self) -> None:
        self._events: list[torch.cuda.Event] = []

    def reserve(self, n: int) -> None:
        missing = n - len(self._events)
        if missing <= 0:
            return
        fresh: list[torch.cuda.Event] = [None] * missing  # type: ignore[list-item]
        for i in range(missing):
            fresh[i] = torch.cuda.Event(enable_timing=True)
        self._events.extend(fresh)

    def __getitem__(self, index: int) -> torch.cuda.Event:
        return self._events[index]


class _PhaseRecorder:
    """Preallocated buffers for one phase of one epoch."""

    def __init__(self, *, phase: str, n_steps: int, pool: _EventPool | None) -> None:
        self.phase = phase
        self.boundaries = PHASE_BOUNDARIES[phase]
        self.n_cols = len(self.boundaries)
        self.capacity = n_steps
        self.host_ns = np.zeros((n_steps, self.n_cols), dtype=np.int64)
        self.step_kind = np.zeros(n_steps, dtype=np.uint8) if phase == Phase.TRAIN else None
        self.pool = pool
        if pool is not None:
            pool.reserve(n_steps * self.n_cols)
        self.row = 0
        self.next_col = 0

    def record(self, *, boundary: str, t0_ns: int) -> None:
        col = self.boundaries.index(boundary)
        if col != self.next_col:
            raise TimingError(
                f"{self.phase} step {self.row}: hook {boundary!r} fired but "
                f"{self.boundaries[self.next_col]!r} was expected (a skipped backward, "
                "manual optimization, or a Lightning hook-order change)"
            )
        if self.row >= self.capacity:
            raise TimingError(
                f"{self.phase}: more steps than the {self.capacity} Lightning announced"
            )
        self.host_ns[self.row, col] = time.perf_counter_ns() - t0_ns
        if self.pool is not None:
            self.pool[self.row * self.n_cols + col].record()
        if col == self.n_cols - 1:
            self.row += 1
            self.next_col = 0
        else:
            self.next_col = col + 1

    def n_recorded(self) -> int:
        if self.next_col != 0:
            raise TimingError(f"{self.phase} step {self.row} was left half-recorded")
        return self.row

    def device_ns(self, *, origin: torch.cuda.Event) -> np.ndarray:
        """Elapsed ns from origin to every recorded event. Caller has synchronized."""
        if self.pool is None:
            raise TimingError("device_ns requires a CUDA event pool")
        n = self.n_recorded()
        out = np.zeros((n, self.n_cols), dtype=np.int64)
        for row in range(n):
            base = row * self.n_cols
            for col in range(self.n_cols):
                out[row, col] = round(origin.elapsed_time(self.pool[base + col]) * 1e6)
        return out


class StepTimingProbe(L.Callback):
    def __init__(self, *, output: Directory) -> None:
        super().__init__()
        if not isinstance(output, Directory):
            raise TypeError(f"output must be Directory, got {type(output)!r}")
        if output.spec != DirectorySpec.EXISTS:
            raise TimingError(f"output directory must exist: {output.path}")
        self._output = output.path
        self._clocks: str | None = None
        self._fingerprint: dict[str, Any] = {}
        self._timings: list[EpochTiming] = []
        self._train_pool: _EventPool | None = None
        self._val_pool: _EventPool | None = None
        self._epoch: int | None = None
        self._epoch_t0_ns = 0
        self._train: _PhaseRecorder | None = None
        self._val: _PhaseRecorder | None = None
        self._val_window: list[int] | None = None
        self._accumulate = 1
        self._n_train_batches = 0
        self._fit_t0_ns = 0
        self._sampler: GpuUtilizationSampler | None = None
        self._run_windows_s: dict[str, Any] = {}

    @property
    def output(self) -> Path:
        return self._output

    @property
    def timings(self) -> list[EpochTiming]:
        return list(self._timings)

    # ------------------------------------------------------------------ fit
    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if int(trainer.world_size) != 1:
            raise TimingError(
                f"step timing supports one device; world_size={trainer.world_size}"
            )
        if not pl_module.automatic_optimization:
            raise TimingError("step timing requires automatic optimization")
        self._fit_t0_ns = time.perf_counter_ns()

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        on_cuda = pl_module.device.type == "cuda"
        self._clocks = Clocks.HOST_AND_DEVICE if on_cuda else Clocks.HOST_ONLY
        if on_cuda:
            self._train_pool = _EventPool()
            self._val_pool = _EventPool()
            props = torch.cuda.get_device_properties(pl_module.device)
            self._sampler = GpuUtilizationSampler(device_uuid=str(props.uuid))
            self._sampler.start()
        self._accumulate = int(trainer.accumulate_grad_batches)
        # Lightning 2.6: sanity-check validation and the epoch-0 train iterator (worker spawn)
        # both happen between on_fit_start and on_train_start.
        self._run_windows_s = {"pre_train": (time.perf_counter_ns() - self._fit_t0_ns) / 1e9}
        if self._sampler is not None and self._sampler.unavailable_reason is not None:
            self._run_windows_s["gpu_utilization_unavailable"] = self._sampler.unavailable_reason
        self._write_json(RUN_WINDOWS_FILENAME, self._run_windows_s)
        self._fingerprint = run_fingerprint(trainer=trainer, pl_module=pl_module)
        self._write_json(FINGERPRINT_FILENAME, self._fingerprint)

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        del trainer, pl_module
        self._close_epoch()
        self._finish(interrupted=False)

    def on_exception(
        self, trainer: L.Trainer, pl_module: L.LightningModule, exception: BaseException
    ) -> None:
        del trainer, pl_module, exception
        # The engine's failed-claim cleanup deletes the artifacts directory after this,
        # so the printed report is what survives an interrupted timed run.
        try:
            self._close_epoch(partial=True)
            self._finish(interrupted=True)
        except Exception as exc:  # noqa: BLE001 - never mask the run's own exception
            print(f"[step_timing] could not build the report after the failure: {exc!r}")

    # ---------------------------------------------------------------- train
    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        del pl_module
        self._close_epoch()
        n = trainer.num_training_batches
        if not isinstance(n, int) and not (isinstance(n, float) and math.isfinite(n)):
            raise TimingError(f"step timing needs a finite epoch; num_training_batches={n}")
        self._n_train_batches = int(n)
        self._epoch = int(trainer.current_epoch)
        self._train = _PhaseRecorder(
            phase=Phase.TRAIN, n_steps=self._n_train_batches, pool=self._train_pool
        )
        self._val = None
        self._val_window = None
        self._epoch_t0_ns = time.perf_counter_ns()

    def on_train_batch_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule, batch: Any, batch_idx: int
    ) -> None:
        del trainer, pl_module, batch, batch_idx
        self._require_train().record(boundary=Boundary.START, t0_ns=self._epoch_t0_ns)

    def on_before_backward(
        self, trainer: L.Trainer, pl_module: L.LightningModule, loss: torch.Tensor
    ) -> None:
        del trainer, pl_module, loss
        self._require_train().record(
            boundary=Boundary.BEFORE_BACKWARD, t0_ns=self._epoch_t0_ns
        )

    def on_after_backward(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        del trainer, pl_module
        self._require_train().record(
            boundary=Boundary.AFTER_BACKWARD, t0_ns=self._epoch_t0_ns
        )

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del trainer, pl_module, outputs, batch
        recorder = self._require_train()
        row = recorder.row
        recorder.record(boundary=Boundary.END, t0_ns=self._epoch_t0_ns)
        stepping = (batch_idx + 1) % self._accumulate == 0 or (
            batch_idx + 1 == self._n_train_batches
        )
        recorder.step_kind[row] = StepKind.STEPPING if stepping else StepKind.MICRO

    # ------------------------------------------------------------------ val
    def on_validation_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        del pl_module
        if trainer.sanity_checking or self._train is None:
            return
        counts = trainer.num_val_batches
        total = int(sum(counts)) if isinstance(counts, list) else int(counts)
        if "val" not in self._fingerprint.get("loaders", {}):
            self._fingerprint["loaders"]["val"] = loader_fingerprint(trainer.val_dataloaders)
        self._val = _PhaseRecorder(phase=Phase.VAL, n_steps=total, pool=self._val_pool)
        self._val_window = [time.perf_counter_ns() - self._epoch_t0_ns, -1]

    def on_validation_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        del pl_module, batch, batch_idx, dataloader_idx
        if trainer.sanity_checking or self._val is None:
            return
        self._val.record(boundary=Boundary.START, t0_ns=self._epoch_t0_ns)

    def on_validation_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        del pl_module, outputs, batch, batch_idx, dataloader_idx
        if trainer.sanity_checking or self._val is None:
            return
        self._val.record(boundary=Boundary.END, t0_ns=self._epoch_t0_ns)

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        del pl_module
        if trainer.sanity_checking or self._val is None or self._val_window is None:
            return
        self._val_window[1] = time.perf_counter_ns() - self._epoch_t0_ns

    # -------------------------------------------------------------- closing
    def _require_train(self) -> _PhaseRecorder:
        if self._train is None:
            raise TimingError("train hook fired outside an open epoch")
        return self._train

    def _close_epoch(self, *, partial: bool = False) -> None:
        if self._train is None or self._epoch is None:
            return
        now_ns = time.perf_counter_ns()
        period_ns = now_ns - self._epoch_t0_ns
        utilization = None
        if self._sampler is not None and self._sampler.unavailable_reason is None:
            stamps, percent = self._sampler.window(start_ns=self._epoch_t0_ns, end_ns=now_ns)
            utilization = UtilizationSamples(host_ns=stamps - self._epoch_t0_ns, percent=percent)
        train = self._train
        if partial:
            # Interrupted epoch: drop the half-recorded step of each phase.
            train.next_col = 0
            if self._val is not None:
                self._val.next_col = 0
        n_train = train.n_recorded()
        self._train = None
        if n_train == 0:
            return
        val = self._val
        val_window = self._val_window
        if val is not None and (val_window is None or val_window[1] < 0 or val.n_recorded() == 0):
            if not partial:
                raise TimingError("validation started but did not finish in this epoch")
            val, val_window = None, None
        device_train = device_val = None
        if self._clocks == Clocks.HOST_AND_DEVICE:
            last_pool, last_index = self._last_event(train=train, val=val)
            last_pool[last_index].synchronize()
            origin = train.pool[0]
            device_train = train.device_ns(origin=origin)
            if val is not None:
                device_val = val.device_ns(origin=origin)
        timing = EpochTiming(
            epoch=self._epoch,
            clocks=self._clocks,
            train=PhaseTimeline(
                phase=Phase.TRAIN,
                host_ns=train.host_ns[:n_train].copy(),
                device_ns=device_train,
                step_kind=train.step_kind[:n_train].copy(),
            ),
            val=(
                None
                if val is None
                else PhaseTimeline(
                    phase=Phase.VAL,
                    host_ns=val.host_ns[: val.n_recorded()].copy(),
                    device_ns=device_val,
                    step_kind=None,
                )
            ),
            epoch_period_ns=period_ns,
            val_window_ns=None if val_window is None else (val_window[0], val_window[1]),
            utilization=utilization,
        )
        timing.save(directory=self._output)
        self._timings.append(timing)

    @staticmethod
    def _last_event(
        *, train: _PhaseRecorder, val: _PhaseRecorder | None
    ) -> tuple[_EventPool, int]:
        if val is not None:
            return val.pool, val.n_recorded() * val.n_cols - 1
        return train.pool, train.n_recorded() * train.n_cols - 1

    def _finish(self, *, interrupted: bool) -> None:
        if self._sampler is not None:
            self._sampler.stop()
        self._write_json(FINGERPRINT_FILENAME, self._fingerprint)
        if not self._timings:
            print("[step_timing] no complete step was recorded; no report")
            return
        summary = summarize(
            self._timings, fingerprint=self._fingerprint, run_windows_s=self._run_windows_s
        )
        summary["interrupted"] = interrupted
        self._write_json(SUMMARY_FILENAME, summary)
        report = render_report(summary)
        (self._output / REPORT_FILENAME).write_text(report, encoding="utf-8")
        print(report)
        print(f"[step_timing] files: {self._output}")

    def _write_json(self, name: str, payload: dict[str, Any]) -> None:
        text = json.dumps(payload, indent=2, ensure_ascii=True, default=str)
        (self._output / name).write_text(text + "\n", encoding="utf-8")
