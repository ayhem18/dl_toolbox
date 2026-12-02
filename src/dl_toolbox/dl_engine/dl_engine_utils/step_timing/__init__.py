"""Step timing: profile a short timed run (data/compute/overhead, host- vs GPU-bound).

A `StepTimingProbe` (a lightning Callback) records hook-boundary timestamps on the host
clock and, on CUDA, the device clock, writes per-epoch .npz plus a fingerprint, and renders
a provisional-threshold report. Engines attach it via `get_callbacks()`; see
`dl_toolbox.dl_engine.exp_engine.step_timing` for the timed engine variants.

Contract: dl_toolbox/standards/contract/step_timing.md.
"""

from dl_toolbox.dl_engine.dl_engine_utils.step_timing.entity import (
    Clocks,
    EpochTiming,
    Phase,
    PhaseTimeline,
    StepKind,
    TimingError,
    load_epoch_timings,
)
from dl_toolbox.dl_engine.dl_engine_utils.step_timing.probe import StepTimingProbe
from dl_toolbox.dl_engine.dl_engine_utils.step_timing.report import (
    Verdict,
    render_report,
    summarize,
)

__all__ = [
    "Clocks",
    "EpochTiming",
    "Phase",
    "PhaseTimeline",
    "StepKind",
    "StepTimingProbe",
    "TimingError",
    "Verdict",
    "load_epoch_timings",
    "render_report",
    "summarize",
]
