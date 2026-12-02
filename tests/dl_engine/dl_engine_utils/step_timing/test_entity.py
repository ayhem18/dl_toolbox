from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dl_toolbox.dl_engine.dl_engine_utils.step_timing.entity import (
    Clocks,
    EpochTiming,
    Phase,
    PhaseTimeline,
    StepKind,
    TimingError,
)


def _train(n: int = 3, *, device: bool = True) -> PhaseTimeline:
    host = (np.arange(n * 4, dtype=np.int64) * 10 + 5).reshape(n, 4)
    dev = (np.arange(n * 4, dtype=np.int64) * 7).reshape(n, 4) if device else None
    return PhaseTimeline(
        phase=Phase.TRAIN,
        host_ns=host,
        device_ns=dev,
        step_kind=np.full(n, StepKind.STEPPING, dtype=np.uint8),
    )


def _val(offset: int, *, device: bool = True) -> PhaseTimeline:
    host = (np.arange(4, dtype=np.int64) * 10 + offset).reshape(2, 2)
    dev = (np.arange(4, dtype=np.int64) * 7 + offset).reshape(2, 2) if device else None
    return PhaseTimeline(phase=Phase.VAL, host_ns=host, device_ns=dev, step_kind=None)


def test_round_trip_and_derived_windows(tmp_path: Path) -> None:
    timing = EpochTiming(
        epoch=2,
        clocks=Clocks.HOST_AND_DEVICE,
        train=_train(),
        val=_val(200),
        epoch_period_ns=500,
        val_window_ns=(150, 300),
        utilization=None,
    )
    assert timing.epoch_start_ns == 5
    assert timing.train_loop_ns == 115
    assert timing.val_loop_ns == 150
    assert timing.overhead_ns == 500 - 115 - 150
    loaded = EpochTiming.load(file=timing.save(directory=tmp_path))
    assert loaded.epoch == 2
    assert loaded.clocks == Clocks.HOST_AND_DEVICE
    np.testing.assert_array_equal(loaded.train.device_ns, timing.train.device_ns)
    np.testing.assert_array_equal(loaded.val.host_ns, timing.val.host_ns)
    assert loaded.val_window_ns == (150, 300)


def test_rejects_non_monotonic_timestamps() -> None:
    host = np.array([[0, 5, 3, 9]], dtype=np.int64)
    with pytest.raises(TimingError, match="monotonic"):
        PhaseTimeline(phase=Phase.TRAIN, host_ns=host, device_ns=None,
                      step_kind=np.ones(1, dtype=np.uint8))


def test_rejects_wrong_shape_and_missing_step_kind() -> None:
    with pytest.raises(TimingError, match="shape"):
        PhaseTimeline(phase=Phase.VAL, host_ns=np.zeros((2, 4), dtype=np.int64),
                      device_ns=None, step_kind=None)
    with pytest.raises(TimingError, match="step_kind"):
        PhaseTimeline(phase=Phase.TRAIN, host_ns=np.zeros((2, 4), dtype=np.int64),
                      device_ns=None, step_kind=None)


def test_rejects_clock_mismatch_and_bad_windows() -> None:
    with pytest.raises(TimingError, match="device timestamps"):
        EpochTiming(epoch=0, clocks=Clocks.HOST_ONLY, train=_train(), val=None,
                    epoch_period_ns=500, val_window_ns=None, utilization=None)
    with pytest.raises(TimingError, match="epoch_period"):
        EpochTiming(epoch=0, clocks=Clocks.HOST_AND_DEVICE, train=_train(), val=None,
                    epoch_period_ns=10, val_window_ns=None, utilization=None)
    with pytest.raises(TimingError, match="val window"):
        EpochTiming(epoch=0, clocks=Clocks.HOST_AND_DEVICE, train=_train(), val=_val(200),
                    epoch_period_ns=500, val_window_ns=(250, 300), utilization=None)
    with pytest.raises(TimingError, match="together"):
        EpochTiming(epoch=0, clocks=Clocks.HOST_AND_DEVICE, train=_train(), val=_val(200),
                    epoch_period_ns=500, val_window_ns=None, utilization=None)
