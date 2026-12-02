# Step timing (promoted)

Promoted from `ccf_tabformer` into dl_toolbox. Profiles a short timed run (3–5 epochs):
per-segment durations (data / body / backward / optimizer), host- vs GPU-bound verdict,
and provisional diagnostic flags.

## Where it lives

- `dl_toolbox/dl_engine/dl_engine_utils/step_timing/` — the reusable core:
  `entity` (timing model + npz I/O), `probe` (`StepTimingProbe`, a `lightning.Callback`),
  `fingerprint`, `utilization` (nvidia-smi sampler), `report` (summary + provisional
  diagnosis + text report). Needs the `[dl]` extra; nvidia-smi is runtime-optional.
- `dl_toolbox/dl_engine/exp_engine/step_timing.py` — the engine integration:
  `StepTimingMixin.get_callbacks()` attaches one probe under `<run artifacts>/step_timing/`,
  the ready-made `TimedTrainValEngine` / `TimedTrainOnlyEngine`, and the
  `train_val_engine_class(is_timed)` / `train_only_engine_class(is_timed)` selectors.
  A timed engine is its own type, not an `if` in the default engine; the mixin keeps that
  from meaning a copy per engine kind. `find_lr` can gain a timed variant the same way.

Seam (already in the toolbox): `RunOccupancy.get_callbacks()` (default `()`, inherited by
every engine) → `fit(extra_callbacks=...)` in the train-val and train-only runs; extra
callbacks precede the toolbox's own, and `Checkpoint`/`EarlyStopping` are rejected
(`runs/common/run_trainer.py::parse_extra_callbacks`).

## Invariants

- One device, automatic optimization only (the probe raises otherwise).
- No host↔device sync inside a step; one `event.synchronize()` per epoch close.
- Report thresholds are PROVISIONAL named constants; the report prints raw ratios next to
  every flag so they can be calibrated per server.

## Consumers

A project turns timing on by building its fit engine through the selector and threading a
`--timed` flag, e.g. `train_only_engine_class(is_timed=...)`. No timing code in the project.
