"""Conversions of EpochTiming: segment durations, summary, provisional diagnosis, text report.

Thresholds are PROVISIONAL named constants. There is no frame of reference yet; the report
prints the raw ratios next to every flag so the numbers can be calibrated run by run.
Contract: dl_toolbox/standards/contract/step_timing.md, Part C.3, C.4, C.6.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from dl_toolbox.dl_engine.dl_engine_utils.step_timing.entity import (
    PHASE_BOUNDARIES,
    Boundary,
    Clocks,
    EpochTiming,
    Phase,
    PhaseTimeline,
    StepKind,
)
from dl_toolbox.dl_engine.dl_engine_utils.step_timing.fingerprint import train_batch_size

# Provisional: calibrate after a few timed runs on each server.
# Host lead below this many device step periods = the GPU had (almost) nothing queued.
PROVISIONAL_MIN_STEPS_AHEAD = 0.10
# Share of device step time between steps (batch copy + waiting) worth a flag.
PROVISIONAL_BETWEEN_STEPS_SHARE = 0.10
# Mean nvidia-smi GPU busy percent during the train loop below which the GPU waits on the host.
PROVISIONAL_MIN_GPU_BUSY_PERCENT = 90.0
# Not a threshold: nvidia-smi readings this long after a window opens still average the gap before it.
UTIL_SETTLE_S = 1.0
PROVISIONAL_EPOCH_START_SHARE = 0.05
PROVISIONAL_VAL_SHARE = 0.25
PROVISIONAL_OVERHEAD_SHARE = 0.05
BF16_MIN_CAPABILITY = (8, 0)
N_SLOWEST_STEPS = 5

TRAIN_SEGMENTS = ("inter_step", "body", "backward", "optimizer")
VAL_SEGMENTS = ("inter_step", "body")
CLOCK_NAMES = ("host", "device")


class Verdict:
    HOST_BOUND = "HOST_BOUND"  # the GPU runs out of queued work: data, collate, or Python
    GPU_BOUND = "GPU_BOUND"  # the host stays ahead; the GPU is the limit
    UNDETERMINED = "UNDETERMINED"


def host_lead_ns(timeline: PhaseTimeline, *, train_origin_host_ns: int) -> np.ndarray:
    """How long after the host queued each boundary the GPU executed it (ns, same shape).

    The two clocks are aligned at the epoch's first train START, where the queue is empty
    (the previous epoch closed with a sync; the first batch copy blocked the host). Error is
    about one batch copy when copies are non-blocking; tiny negative values are clipped to 0.
    """
    if timeline.device_ns is None:
        raise ValueError("host lead needs the device clock")
    lead = timeline.device_ns + train_origin_host_ns - timeline.host_ns
    return np.clip(lead, 0, None)


# ------------------------------------------------------------------ segments
def segment_durations(timeline: PhaseTimeline, *, clock: str) -> dict[str, np.ndarray]:
    """Durations in ns. 'period' is START(N) -> START(N+1): the step cadence."""
    ts = timeline.host_ns if clock == "host" else timeline.device_ns
    if ts is None:
        raise ValueError(f"{timeline.phase} has no {clock} clock")
    start, end = ts[:, 0], ts[:, -1]
    out = {"inter_step": start[1:] - end[:-1], "period": start[1:] - start[:-1]}
    if timeline.phase == Phase.TRAIN:
        before_bwd, after_bwd = ts[:, 1], ts[:, 2]
        out["body"] = before_bwd - start
        out["backward"] = after_bwd - before_bwd
        optimizer = end - after_bwd
        kind = timeline.step_kind
        out["optimizer"] = optimizer[kind == StepKind.STEPPING]
        if bool(np.any(kind == StepKind.MICRO)):
            out["optimizer_micro"] = optimizer[kind == StepKind.MICRO]
    else:
        out["body"] = end - start
    return out


def _stats(values_ns: np.ndarray) -> dict[str, float | int | None]:
    if values_ns.size == 0:
        return {"count": 0, "total_ms": 0.0, "mean_ms": None, "p50_ms": None, "p90_ms": None, "max_ms": None}
    ms = values_ns.astype(np.float64) / 1e6
    return {
        "count": int(ms.size),
        "total_ms": float(ms.sum()),
        "mean_ms": float(ms.mean()),
        "p50_ms": float(np.percentile(ms, 50)),
        "p90_ms": float(np.percentile(ms, 90)),
        "max_ms": float(ms.max()),
    }


def _clocks_of(timing: EpochTiming) -> tuple[str, ...]:
    return CLOCK_NAMES if timing.clocks == Clocks.HOST_AND_DEVICE else ("host",)


def _phases_of(timing: EpochTiming) -> list[PhaseTimeline]:
    return [timing.train] if timing.val is None else [timing.train, timing.val]


def _concat(arrays: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate(list(arrays)) if arrays else np.zeros(0, dtype=np.int64)


# ------------------------------------------------------------------ summary
def _epoch_summary(timing: EpochTiming, *, batch_size: int | None) -> dict[str, Any]:
    train_start = timing.train.host_ns[:, 0]
    cadence_s = (int(train_start[-1]) - int(train_start[0])) / 1e9
    steps_per_s = (timing.train.n_steps - 1) / cadence_s if cadence_s > 0 else None
    phases: dict[str, Any] = {}
    for timeline in _phases_of(timing):
        per_clock: dict[str, Any] = {}
        for clock in _clocks_of(timing):
            segments = segment_durations(timeline, clock=clock)
            per_clock[clock] = {name: _stats(values) for name, values in segments.items()}
        phases[timeline.phase] = {"n_steps": timeline.n_steps, "clocks": per_clock}
    return {
        "epoch": timing.epoch,
        "clocks": timing.clocks,
        "windows_s": {
            "epoch_period": timing.epoch_period_ns / 1e9,
            "epoch_start": timing.epoch_start_ns / 1e9,
            "train_loop": timing.train_loop_ns / 1e9,
            "val_loop": timing.val_loop_ns / 1e9,
            "overhead": timing.overhead_ns / 1e9,
        },
        "throughput": {
            "train_steps_per_s": steps_per_s,
            "train_samples_per_s": (
                steps_per_s * batch_size if steps_per_s is not None and batch_size else None
            ),
        },
        "phases": phases,
    }


def _steady_block(timings: Sequence[EpochTiming]) -> tuple[list[EpochTiming], int]:
    if len(timings) == 1:
        return list(timings), timings[0].epoch
    return [t for t in timings if t.epoch >= 1], 1


def _slowest_steps(timings: Sequence[EpochTiming]) -> list[dict[str, Any]]:
    rows: list[tuple[float, int, int]] = []
    all_periods: list[np.ndarray] = []
    for timing in timings:
        clock = "device" if timing.clocks == Clocks.HOST_AND_DEVICE else "host"
        period = segment_durations(timing.train, clock=clock)["period"]
        all_periods.append(period)
        order = np.argsort(period)[::-1][:N_SLOWEST_STEPS]
        for idx in order:
            rows.append((float(period[idx]) / 1e6, timing.epoch, int(idx)))
    joined = _concat(all_periods)
    if joined.size == 0:
        return []
    p50 = float(np.percentile(joined, 50)) / 1e6
    rows.sort(reverse=True)
    top = rows[:N_SLOWEST_STEPS]
    return [
        {"epoch": e, "step": s, "period_ms": ms, "x_p50": (ms / p50 if p50 > 0 else None)}
        for ms, e, s in top
    ]


def _window_flags(steady: Sequence[EpochTiming], flags: list[dict[str, Any]]) -> dict[str, float]:
    shares = {
        "epoch_start": float(np.mean([t.epoch_start_ns / t.epoch_period_ns for t in steady])),
        "val_loop": float(np.mean([t.val_loop_ns / t.epoch_period_ns for t in steady])),
        "overhead": float(np.mean([t.overhead_ns / t.epoch_period_ns for t in steady])),
    }
    for key, threshold, flag, hint in (
        ("epoch_start", PROVISIONAL_EPOCH_START_SHARE, "EPOCH_START_HEAVY",
         "worker start-up / first fetch: try persistent_workers=True, lighter worker init"),
        ("val_loop", PROVISIONAL_VAL_SHARE, "VAL_HEAVY",
         "validation is a large share of the epoch: validate less often or on a cheaper subset"),
        ("overhead", PROVISIONAL_OVERHEAD_SHARE, "OVERHEAD_HEAVY",
         "time outside train/val steps: checkpoint writes, epoch-end metrics, logging"),
    ):
        if shares[key] >= threshold:
            flags.append({"flag": flag, "value": shares[key], "threshold": threshold, "hint": hint})
    return shares


def _precision_flag(fingerprint: dict[str, Any], flags: list[dict[str, Any]]) -> None:
    capability = fingerprint.get("device", {}).get("compute_capability")
    precision = str(fingerprint.get("numerics", {}).get("trainer_precision", ""))
    if capability and "bf16" in precision and tuple(capability) < BF16_MIN_CAPABILITY:
        flags.append({
            "flag": "PRECISION_MISMATCH",
            "value": f"{precision} on compute capability {capability[0]}.{capability[1]}",
            "threshold": f"bf16 needs >= {BF16_MIN_CAPABILITY[0]}.{BF16_MIN_CAPABILITY[1]}",
            "hint": "no native bf16 on this GPU: use precision '16-mixed' (fp16 + GradScaler)",
        })


def _share_between_steps(timings: Sequence[EpochTiming], *, phase: str) -> float | None:
    inter: list[np.ndarray] = []
    period: list[np.ndarray] = []
    for t in timings:
        timeline = t.train if phase == Phase.TRAIN else t.val
        if timeline is None or timeline.n_steps < 2:
            continue
        segments = segment_durations(timeline, clock="device")
        inter.append(segments["inter_step"])
        period.append(segments["period"])
    total = float(_concat(period).sum())
    return float(_concat(inter).sum()) / total if total > 0 else None


def _steps_ahead(steady: Sequence[EpochTiming]) -> dict[str, float | None]:
    """Median host lead at each train boundary, in device step periods."""
    leads: list[np.ndarray] = []
    periods: list[np.ndarray] = []
    for t in steady:
        leads.append(host_lead_ns(t.train, train_origin_host_ns=int(t.train.host_ns[0, 0])))
        periods.append(segment_durations(t.train, clock="device")["period"])
    period = _concat(periods)
    if period.size == 0:
        return {b: None for b in PHASE_BOUNDARIES[Phase.TRAIN]}
    p50_period = float(np.percentile(period, 50))
    lead = np.concatenate(leads, axis=0)
    out: dict[str, float | None] = {}
    for col, boundary in enumerate(PHASE_BOUNDARIES[Phase.TRAIN]):
        out[boundary] = float(np.percentile(lead[:, col], 50)) / p50_period if p50_period > 0 else None
    return out


def _gpu_busy(steady: Sequence[EpochTiming]) -> tuple[float | None, float | None, int]:
    """Mean GPU busy percent during train steps and during validation, steady epochs.

    Each nvidia-smi reading averages the driver's previous sample window (up to ~1 s), so the
    first readings of a window still see the idle gap before it. They are skipped.
    """
    settle_ns = int(UTIL_SETTLE_S * 1e9)
    train_vals: list[float] = []
    val_vals: list[float] = []
    n_samples = 0
    for t in steady:
        if t.utilization is None:
            continue
        mean, n = t.utilization.mean_between(
            start_ns=t.epoch_start_ns + settle_ns, end_ns=t.train_loop_ns
        )
        if mean is not None:
            train_vals.append(mean)
            n_samples += n
        if t.val_window_ns is not None:
            v_mean, _ = t.utilization.mean_between(
                start_ns=t.val_window_ns[0] + settle_ns, end_ns=t.val_window_ns[1]
            )
            if v_mean is not None:
                val_vals.append(v_mean)
    train = float(np.mean(train_vals)) if train_vals else None
    val = float(np.mean(val_vals)) if val_vals else None
    return train, val, n_samples


def _diagnose(steady: Sequence[EpochTiming], fingerprint: dict[str, Any]) -> dict[str, Any]:
    flags: list[dict[str, Any]] = []
    shares = _window_flags(steady, flags)
    _precision_flag(fingerprint, flags)
    base = {"verdict": Verdict.UNDETERMINED, "gpu_busy_percent": None, "val_gpu_busy_percent": None,
            "gpu_busy_samples": 0, "between_steps_share": None, "val_between_steps_share": None,
            "steps_ahead": {}, "window_shares": shares, "flags": flags}
    if not steady or steady[0].clocks != Clocks.HOST_AND_DEVICE:
        return base

    busy, val_busy, n_busy = _gpu_busy(steady)
    between = _share_between_steps(steady, phase=Phase.TRAIN)
    val_between = _share_between_steps(steady, phase=Phase.VAL)
    ahead = _steps_ahead(steady)
    verdict = Verdict.UNDETERMINED
    if busy is not None:
        verdict = Verdict.HOST_BOUND if busy < PROVISIONAL_MIN_GPU_BUSY_PERCENT else Verdict.GPU_BOUND

    pin_memory = fingerprint.get("loaders", {}).get("train", {}).get("pin_memory")
    at_start = ahead.get(Boundary.START)
    if at_start is not None and at_start < PROVISIONAL_MIN_STEPS_AHEAD:
        if pin_memory is False:
            flags.append({
                "flag": "PAGEABLE_BATCH_COPY",
                "value": at_start,
                "threshold": PROVISIONAL_MIN_STEPS_AHEAD,
                "hint": (
                    "the batch is copied from pageable (non-pinned) memory, which makes the stream "
                    "wait for all earlier GPU work every step: the host can never run ahead across a "
                    "step. Set pin_memory=True on the train DataLoader"
                ),
            })
        else:
            flags.append({
                "flag": "QUEUE_DRAINS_AT_START",
                "value": at_start,
                "threshold": PROVISIONAL_MIN_STEPS_AHEAD,
                "hint": (
                    "the GPU has nothing queued when each step starts: host work between steps "
                    "(fetch, collate, logging) or a sync at the end of the previous step"
                ),
            })
    for boundary in (Boundary.BEFORE_BACKWARD, Boundary.AFTER_BACKWARD, Boundary.END):
        value = ahead.get(boundary)
        if value is not None and value < PROVISIONAL_MIN_STEPS_AHEAD:
            flags.append({
                "flag": f"QUEUE_DRAINS_AT_{boundary.upper()}",
                "value": value,
                "threshold": PROVISIONAL_MIN_STEPS_AHEAD,
                "hint": (
                    f"the GPU had (almost) nothing queued at {boundary}: a sync just before it "
                    "(.item(), .cpu(), bool(tensor), printing a tensor) or the host cannot launch "
                    "kernels fast enough. Next: torch.profiler on a few steps"
                ),
            })
    if between is not None and between >= PROVISIONAL_BETWEEN_STEPS_SHARE:
        flags.append({
            "flag": "BETWEEN_STEPS_HEAVY",
            "value": between,
            "threshold": PROVISIONAL_BETWEEN_STEPS_SHARE,
            "hint": (
                "a large share of each GPU step passes between steps (batch copy + waiting): "
                "pin_memory=True, smaller dtypes (int16/uint8 tokens), more workers, or keep "
                "static data on the GPU"
            ),
        })
    base.update({"verdict": verdict, "gpu_busy_percent": busy, "val_gpu_busy_percent": val_busy,
                 "gpu_busy_samples": n_busy, "between_steps_share": between,
                 "val_between_steps_share": val_between, "steps_ahead": ahead})
    return base


def summarize(
    timings: Sequence[EpochTiming],
    *,
    fingerprint: dict[str, Any],
    run_windows_s: dict[str, Any],
) -> dict[str, Any]:
    if not timings:
        raise ValueError("summarize needs at least one EpochTiming")
    batch_size = train_batch_size(fingerprint)
    steady, steady_from = _steady_block(timings)
    steady_phases: dict[str, Any] = {}
    for phase in Phase.ALL:
        rows = [t for t in steady if (t.train if phase == Phase.TRAIN else t.val) is not None]
        if not rows:
            continue
        per_clock: dict[str, Any] = {}
        for clock in _clocks_of(rows[0]):
            merged: dict[str, list[np.ndarray]] = {}
            for t in rows:
                timeline = t.train if phase == Phase.TRAIN else t.val
                for name, values in segment_durations(timeline, clock=clock).items():
                    merged.setdefault(name, []).append(values)
            per_clock[clock] = {name: _stats(_concat(vals)) for name, vals in merged.items()}
        steady_phases[phase] = {"clocks": per_clock}
    epochs = [_epoch_summary(t, batch_size=batch_size) for t in timings]
    steady_rate = [e["throughput"]["train_steps_per_s"] for e in epochs if e["epoch"] >= steady_from]
    steady_rate = [r for r in steady_rate if r is not None]
    return {
        "fingerprint": fingerprint,
        "run_windows_s": dict(run_windows_s),
        "n_epochs": len(timings),
        "steady_from_epoch": steady_from,
        "epochs": epochs,
        "steady": {
            "phases": steady_phases,
            "train_steps_per_s": float(np.mean(steady_rate)) if steady_rate else None,
            "train_samples_per_s": (
                float(np.mean(steady_rate)) * batch_size if steady_rate and batch_size else None
            ),
        },
        "slowest_train_steps": _slowest_steps(timings),
        "diagnosis": _diagnose(steady, fingerprint),
        "thresholds_are_provisional": True,
    }


# ------------------------------------------------------------------ render
def _fmt(value: float | None, spec: str = ".2f") -> str:
    return "-" if value is None else format(value, spec)


def _segment_table(per_clock: dict[str, Any], segments: Sequence[str]) -> list[str]:
    clocks = [c for c in CLOCK_NAMES if c in per_clock]
    header = f"    {'segment':<16}" + "".join(f"{c + ' p50':>12}{c + ' p90':>12}{c + ' max':>12}" for c in clocks)
    lines = [header]
    names = list(segments) + [n for n in ("optimizer_micro", "period") if n in per_clock[clocks[0]]]
    for name in names:
        row = f"    {name:<16}"
        for clock in clocks:
            stats = per_clock[clock].get(name, {})
            row += f"{_fmt(stats.get('p50_ms')):>12}{_fmt(stats.get('p90_ms')):>12}{_fmt(stats.get('max_ms')):>12}"
        lines.append(row)
    return lines


def render_report(summary: dict[str, Any]) -> str:
    fp = summary["fingerprint"]
    device = fp.get("device", {})
    loader = fp.get("loaders", {}).get("train", {})
    diag = summary["diagnosis"]
    lines: list[str] = []
    add = lines.append
    add("=" * 78)
    add("STEP TIMING REPORT" + ("  (INTERRUPTED RUN)" if summary.get("interrupted") else ""))
    add("=" * 78)
    cap = device.get("compute_capability")
    add(f"device     : {device.get('name', device.get('type'))}"
        + (f"  (compute capability {cap[0]}.{cap[1]})" if cap else ""))
    add(f"host       : {fp.get('host', {}).get('hostname')}  cpus={fp.get('host', {}).get('cpu_count')}")
    add(f"precision  : {fp.get('numerics', {}).get('trainer_precision')}   "
        f"tf32 matmul={fp.get('numerics', {}).get('matmul_allow_tf32')}   "
        f"cudnn.benchmark={fp.get('numerics', {}).get('cudnn_benchmark')}")
    add(f"train data : batch_size={loader.get('batch_size')} num_workers={loader.get('num_workers')} "
        f"pin_memory={loader.get('pin_memory')} persistent_workers={loader.get('persistent_workers')}")
    add("")
    add("All times in ms. Device = GPU timeline (busy + any wait for the host). "
        "Host = Python loop (issuing work, or blocked at a sync).")
    add("")
    add("EPOCHS")
    add(f"  {'epoch':>5} {'period s':>10} {'start s':>9} {'train s':>9} {'val s':>8} {'other s':>8} {'steps/s':>9} {'samples/s':>11}")
    for e in summary["epochs"]:
        w, t = e["windows_s"], e["throughput"]
        add(f"  {e['epoch']:>5} {w['epoch_period']:>10.2f} {w['epoch_start']:>9.2f} {w['train_loop']:>9.2f} "
            f"{w['val_loop']:>8.2f} {w['overhead']:>8.2f} {_fmt(t['train_steps_per_s'], '.1f'):>9} "
            f"{_fmt(t['train_samples_per_s'], '.0f'):>11}")
    add("  start = epoch start to first step (worker spin-up + first fetch); other = checkpoint, "
        "epoch-end metrics, logging.")
    add("")
    first = summary["epochs"][0]
    add("EPOCH 0, TRAIN STEPS (warm-up: cuDNN autotune, allocator, first workers)")
    lines.extend(_segment_table(first["phases"]["train"]["clocks"], ("inter_step", "body", "backward", "optimizer")))
    add("")
    steady = summary["steady"]["phases"]
    add(f"STEADY STATE (epochs >= {summary['steady_from_epoch']})"
        + ("  [only one epoch: warm-up is included]" if summary["n_epochs"] == 1 else ""))
    add("  train")
    lines.extend(_segment_table(steady["train"]["clocks"], TRAIN_SEGMENTS))
    if "val" in steady:
        add("  val")
        lines.extend(_segment_table(steady["val"]["clocks"], VAL_SEGMENTS))
    add(f"  steady train throughput: {_fmt(summary['steady']['train_steps_per_s'], '.1f')} steps/s"
        f", {_fmt(summary['steady']['train_samples_per_s'], '.0f')} samples/s")
    add("")
    add("HOW TO READ")
    add("  inter_step (device) : GPU time between two steps = the batch copy, plus any time the GPU")
    add("                        waited for the host (fetch, collate, Python, logging).")
    add("  steps ahead         : how far the host is ahead of the GPU at each boundary, in device")
    add("                        step periods (median). >= 1 = work is queued, healthy. Near 0 = the")
    add("                        GPU had nothing queued at that point (it waited, or was about to).")
    add("  period              : START to next START. Host and device p50 should match in steady state.")
    add("")
    add("DIAGNOSIS  (thresholds are PROVISIONAL; read the numbers, not just the verdict)")
    unavailable = summary.get("run_windows_s", {}).get("gpu_utilization_unavailable")
    add(f"  GPU busy (nvidia-smi): train={_fmt(diag.get('gpu_busy_percent'), '.1f')}%  "
        f"val={_fmt(diag.get('val_gpu_busy_percent'), '.1f')}%  ({diag.get('gpu_busy_samples', 0)} samples"
        + (f"; unavailable: {unavailable}" if unavailable else "")
        + f")   [provisional host-bound < {PROVISIONAL_MIN_GPU_BUSY_PERCENT:.0f}%]")
    add(f"  steps ahead (train) : " + "   ".join(
        f"{k}={_fmt(v, '.2f')}" for k, v in diag.get("steps_ahead", {}).items()))
    add(f"  between-steps share : train={_fmt(diag['between_steps_share'], '.3f')}  "
        f"val={_fmt(diag['val_between_steps_share'], '.3f')}   [device time between steps / step period]")
    shares = diag["window_shares"]
    add(f"  epoch shares        : start={shares['epoch_start']:.3f}  val={shares['val_loop']:.3f}  "
        f"other={shares['overhead']:.3f}")
    pre_train = summary.get("run_windows_s", {}).get("pre_train")
    if pre_train is not None:
        add(f"  before epoch 0      : {pre_train:.2f} s  (sanity-check val + epoch-0 loader/worker start-up)")
    add(f"  verdict             : {diag['verdict']}")
    for flag in diag["flags"]:
        value = flag["value"]
        shown = _fmt(value, ".3f") if isinstance(value, float) else value
        add(f"  flag {flag['flag']}: {shown} (threshold {flag['threshold']})")
        add(f"       -> {flag['hint']}")
    precision = str(fp.get("numerics", {}).get("trainer_precision", ""))
    if precision.startswith("16") and any(f["flag"] == "QUEUE_DRAINS_AT_END" for f in diag["flags"]):
        add("       note: with 16-mixed, GradScaler checks for inf/nan on the host every step; that sync")
        add("       sits in the optimizer segment and explains QUEUE_DRAINS_AT_END by itself.")
    if diag["verdict"] == Verdict.GPU_BOUND:
        add("  -> the host keeps the GPU fed; speed-ups come from the GPU side: precision, torch.compile,")
        add("     batch size, and torch.profiler on the largest device segment.")
    elif diag["verdict"] == Verdict.HOST_BOUND:
        add("  -> the GPU runs out of work: look at inter_step host time (fetch/collate), num_workers,")
        add("     pin_memory, precomputed tokens, and any sync flagged above.")
    else:
        add("  -> no GPU busy samples: read steps ahead and the segment tables; the verdict needs nvidia-smi.")
    add("")
    add("SLOWEST TRAIN STEPS (step period)")
    for row in summary["slowest_train_steps"]:
        add(f"  epoch {row['epoch']} step {row['step']:>6}: {row['period_ms']:.2f} ms  (x{_fmt(row['x_p50'], '.1f')} p50)")
    add("=" * 78)
    return "\n".join(lines)
