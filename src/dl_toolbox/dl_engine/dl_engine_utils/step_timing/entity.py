"""EpochTiming: one epoch's hook-boundary timestamps, host clock and (on CUDA) device clock.

Timestamps are the measurement. Segment durations are a conversion (report.py).

- host:   perf_counter_ns relative to this epoch's on_train_epoch_start.
- device: CUDA-event elapsed ns relative to this epoch's first train START event.

Contract: dl_toolbox/standards/contract/step_timing.md, Part C.1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class TimingError(ValueError):
    """A timing payload, or the loop it was recorded from, breaks the contract."""


class Clocks:
    HOST_ONLY = "host_only"
    HOST_AND_DEVICE = "host_and_device"
    ALL = (HOST_ONLY, HOST_AND_DEVICE)


class Phase:
    TRAIN = "train"
    VAL = "val"
    ALL = (TRAIN, VAL)


class Boundary:
    START = "start"
    BEFORE_BACKWARD = "before_backward"
    AFTER_BACKWARD = "after_backward"
    END = "end"


PHASE_BOUNDARIES: dict[str, tuple[str, ...]] = {
    Phase.TRAIN: (
        Boundary.START,
        Boundary.BEFORE_BACKWARD,
        Boundary.AFTER_BACKWARD,
        Boundary.END,
    ),
    Phase.VAL: (Boundary.START, Boundary.END),
}


class StepKind:
    MICRO = 0
    STEPPING = 1
    ALL = (MICRO, STEPPING)


def _require_timestamps(array: object, *, label: str, n_cols: int) -> np.ndarray:
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{label} must be numpy.ndarray, got {type(array)!r}")
    if array.dtype != np.int64:
        raise TimingError(f"{label} must be int64, got {array.dtype}")
    if array.ndim != 2 or array.shape[1] != n_cols or array.shape[0] < 1:
        raise TimingError(
            f"{label} must have shape (n_steps >= 1, {n_cols}), got {array.shape}"
        )
    flat = array.ravel()
    if int(flat[0]) < 0:
        raise TimingError(f"{label} starts before its origin: {int(flat[0])} ns")
    if flat.size > 1 and bool(np.any(np.diff(flat) < 0)):
        raise TimingError(
            f"{label} is not monotonic in hook order; device events on the wrong "
            "stream or hooks fired out of the assumed order"
        )
    return array


class PhaseTimeline:
    """Boundary timestamps of every step of one phase. Columns follow PHASE_BOUNDARIES."""

    def __init__(
        self,
        *,
        phase: str,
        host_ns: np.ndarray,
        device_ns: np.ndarray | None,
        step_kind: np.ndarray | None,
    ) -> None:
        if phase not in PHASE_BOUNDARIES:
            raise TimingError(f"phase must be one of {Phase.ALL}, got {phase!r}")
        n_cols = len(PHASE_BOUNDARIES[phase])
        host_ns = _require_timestamps(host_ns, label=f"{phase}.host_ns", n_cols=n_cols)
        if device_ns is not None:
            device_ns = _require_timestamps(
                device_ns, label=f"{phase}.device_ns", n_cols=n_cols
            )
            if device_ns.shape != host_ns.shape:
                raise TimingError(
                    f"{phase}: device_ns shape {device_ns.shape} != host_ns shape "
                    f"{host_ns.shape}"
                )
        if phase == Phase.TRAIN:
            if not isinstance(step_kind, np.ndarray):
                raise TimingError("train phase requires a step_kind array")
            if step_kind.dtype != np.uint8 or step_kind.shape != (host_ns.shape[0],):
                raise TimingError(
                    f"train.step_kind must be uint8 of shape ({host_ns.shape[0]},), "
                    f"got {step_kind.dtype} {step_kind.shape}"
                )
            if not bool(np.isin(step_kind, StepKind.ALL).all()):
                raise TimingError("train.step_kind holds values outside StepKind")
        elif step_kind is not None:
            raise TimingError(f"{phase} phase must not carry step_kind")
        self._phase = phase
        self._host_ns = host_ns
        self._device_ns = device_ns
        self._step_kind = step_kind

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def host_ns(self) -> np.ndarray:
        return self._host_ns

    @property
    def device_ns(self) -> np.ndarray | None:
        return self._device_ns

    @property
    def step_kind(self) -> np.ndarray | None:
        return self._step_kind

    @property
    def n_steps(self) -> int:
        return int(self._host_ns.shape[0])

    def column(self, boundary: str) -> int:
        return PHASE_BOUNDARIES[self._phase].index(boundary)


class UtilizationSamples:
    """nvidia-smi GPU busy percent, host-stamped relative to the epoch's on_train_epoch_start."""

    def __init__(self, *, host_ns: np.ndarray, percent: np.ndarray) -> None:
        if not isinstance(host_ns, np.ndarray) or host_ns.dtype != np.int64 or host_ns.ndim != 1:
            raise TimingError("utilization.host_ns must be a 1-D int64 array")
        if not isinstance(percent, np.ndarray) or percent.dtype != np.int16 or percent.shape != host_ns.shape:
            raise TimingError("utilization.percent must be int16 with the shape of host_ns")
        if host_ns.size and (int(host_ns[0]) < 0 or bool(np.any(np.diff(host_ns) < 0))):
            raise TimingError("utilization.host_ns must be non-negative and monotonic")
        if percent.size and (int(percent.min()) < 0 or int(percent.max()) > 100):
            raise TimingError("utilization.percent must lie in [0, 100]")
        self._host_ns = host_ns
        self._percent = percent

    @property
    def host_ns(self) -> np.ndarray:
        return self._host_ns

    @property
    def percent(self) -> np.ndarray:
        return self._percent

    def mean_between(self, *, start_ns: int, end_ns: int) -> tuple[float | None, int]:
        keep = (self._host_ns >= start_ns) & (self._host_ns <= end_ns)
        n = int(keep.sum())
        return (float(self._percent[keep].mean()) if n else None), n


class EpochTiming:
    """One epoch on one device. Built only by StepTimingProbe, or loaded back from its .npz."""

    FILE_PATTERN = "epoch_{epoch:03d}.npz"

    def __init__(
        self,
        *,
        epoch: int,
        clocks: str,
        train: PhaseTimeline,
        val: PhaseTimeline | None,
        epoch_period_ns: int,
        val_window_ns: tuple[int, int] | None,
        utilization: UtilizationSamples | None,
    ) -> None:
        if not isinstance(epoch, int) or epoch < 0:
            raise TimingError(f"epoch must be a non-negative int, got {epoch!r}")
        if clocks not in Clocks.ALL:
            raise TimingError(f"clocks must be one of {Clocks.ALL}, got {clocks!r}")
        if not isinstance(train, PhaseTimeline) or train.phase != Phase.TRAIN:
            raise TimingError("train must be a PhaseTimeline of phase 'train'")
        if val is not None and (not isinstance(val, PhaseTimeline) or val.phase != Phase.VAL):
            raise TimingError("val must be None or a PhaseTimeline of phase 'val'")
        if (val is None) != (val_window_ns is None):
            raise TimingError("val and val_window_ns are present together or not at all")
        timelines = [train] if val is None else [train, val]
        wants_device = clocks == Clocks.HOST_AND_DEVICE
        for timeline in timelines:
            if (timeline.device_ns is not None) != wants_device:
                raise TimingError(
                    f"{timeline.phase}: device timestamps must be present iff "
                    f"clocks == {Clocks.HOST_AND_DEVICE!r}"
                )
        if wants_device and int(train.device_ns[0, 0]) != 0:
            raise TimingError("device origin must be the first train START (0 ns)")
        epoch_period_ns = int(epoch_period_ns)
        train_end = int(train.host_ns[-1, -1])
        if train_end > epoch_period_ns:
            raise TimingError(
                f"train steps end at {train_end} ns, after epoch_period {epoch_period_ns} ns"
            )
        if val is not None:
            val_start, val_end = (int(val_window_ns[0]), int(val_window_ns[1]))
            if not (
                train_end <= val_start <= int(val.host_ns[0, 0])
                and int(val.host_ns[-1, -1]) <= val_end <= epoch_period_ns
            ):
                raise TimingError(
                    "val window must sit after the last train step and contain every "
                    "val step (validation mid-epoch is not supported)"
                )
            if wants_device and int(val.device_ns[0, 0]) < int(train.device_ns[-1, -1]):
                raise TimingError("device val steps start before the last train step ends")
            val_window_ns = (val_start, val_end)
        if utilization is not None:
            if not isinstance(utilization, UtilizationSamples):
                raise TimingError("utilization must be UtilizationSamples or None")
            if not wants_device:
                raise TimingError("utilization samples require the device clock")
            if utilization.host_ns.size and int(utilization.host_ns[-1]) > epoch_period_ns:
                raise TimingError("utilization samples extend past the epoch period")
        self._epoch = epoch
        self._clocks = clocks
        self._train = train
        self._val = val
        self._epoch_period_ns = epoch_period_ns
        self._val_window_ns = val_window_ns
        self._utilization = utilization

    @property
    def utilization(self) -> UtilizationSamples | None:
        return self._utilization

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def clocks(self) -> str:
        return self._clocks

    @property
    def train(self) -> PhaseTimeline:
        return self._train

    @property
    def val(self) -> PhaseTimeline | None:
        return self._val

    @property
    def epoch_period_ns(self) -> int:
        return self._epoch_period_ns

    @property
    def val_window_ns(self) -> tuple[int, int] | None:
        return self._val_window_ns

    # Derived windows: never stored, so they cannot disagree with the timestamps.
    @property
    def epoch_start_ns(self) -> int:
        return int(self._train.host_ns[0, 0])

    @property
    def train_loop_ns(self) -> int:
        return int(self._train.host_ns[-1, -1])

    @property
    def val_loop_ns(self) -> int:
        if self._val_window_ns is None:
            return 0
        return self._val_window_ns[1] - self._val_window_ns[0]

    @property
    def overhead_ns(self) -> int:
        return self._epoch_period_ns - self.train_loop_ns - self.val_loop_ns

    def save(self, *, directory: Path) -> Path:
        if not isinstance(directory, Path) or not directory.is_dir():
            raise TimingError(f"directory must be an existing Path, got {directory!r}")
        arrays: dict[str, np.ndarray] = {
            "epoch": np.array(self._epoch, dtype=np.int64),
            "clocks": np.array(self._clocks),
            "epoch_period_ns": np.array(self._epoch_period_ns, dtype=np.int64),
            "train_host_ns": self._train.host_ns,
            "train_step_kind": self._train.step_kind,
        }
        if self._train.device_ns is not None:
            arrays["train_device_ns"] = self._train.device_ns
        if self._val is not None:
            arrays["val_host_ns"] = self._val.host_ns
            arrays["val_window_ns"] = np.array(self._val_window_ns, dtype=np.int64)
            if self._val.device_ns is not None:
                arrays["val_device_ns"] = self._val.device_ns
        if self._utilization is not None:
            arrays["util_host_ns"] = self._utilization.host_ns
            arrays["util_percent"] = self._utilization.percent
        path = directory / self.FILE_PATTERN.format(epoch=self._epoch)
        np.savez(path, **arrays)
        return path

    @classmethod
    def load(cls, *, file: Path) -> EpochTiming:
        if not isinstance(file, Path) or not file.is_file():
            raise TimingError(f"file must be an existing Path, got {file!r}")
        with np.load(file, allow_pickle=False) as data:
            keys = set(data.files)
            train = PhaseTimeline(
                phase=Phase.TRAIN,
                host_ns=data["train_host_ns"],
                device_ns=data["train_device_ns"] if "train_device_ns" in keys else None,
                step_kind=data["train_step_kind"],
            )
            val = None
            val_window = None
            if "val_host_ns" in keys:
                val = PhaseTimeline(
                    phase=Phase.VAL,
                    host_ns=data["val_host_ns"],
                    device_ns=data["val_device_ns"] if "val_device_ns" in keys else None,
                    step_kind=None,
                )
                window = data["val_window_ns"]
                val_window = (int(window[0]), int(window[1]))
            utilization = None
            if "util_host_ns" in keys:
                utilization = UtilizationSamples(
                    host_ns=data["util_host_ns"], percent=data["util_percent"]
                )
            return cls(
                epoch=int(data["epoch"]),
                clocks=str(data["clocks"]),
                train=train,
                val=val,
                epoch_period_ns=int(data["epoch_period_ns"]),
                val_window_ns=val_window,
                utilization=utilization,
            )


def load_epoch_timings(*, directory: Path) -> list[EpochTiming]:
    files = sorted(directory.glob("epoch_*.npz"))
    if not files:
        raise TimingError(f"no epoch_*.npz files under {directory}")
    n_files = len(files)
    timings: list[EpochTiming] = [None] * n_files  # type: ignore[list-item]
    for i in range(n_files):
        timings[i] = EpochTiming.load(file=files[i])
    return timings
