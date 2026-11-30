# Precision (proposal)

Precision is its own configuration. A recipe states **intent** (which bit-width
computes, which bit-width stores, how fp32 matmuls run). The machine decides the
**realization** (the Lightning flag). Intent is hashed; realization is recorded.

Scope: 16 and 32 bits only. FP8 and FP64 are out on purpose.

Code: `src/dl_toolbox/dl_engine/dl_engine_utils/precision/resolve.py`.
Tests: `tests/dl_engine/dl_engine_utils/test_precision_resolve.py`.

## 1. Breakdown: what a Lightning flag is

A precision flag encodes three behaviors:

- **compute**: the dtype of the forward ops and of the activation gradients in
  the backward pass. Under autocast this is a per-op policy (matmuls in the low
  type; softmax, norms, sums and losses forced to fp32), not one dtype.
- **storage**: the persistent state. Weights, optimizer state, and the `.grad`
  buffers (gradient accumulation happens in the storage dtype).
- **scaler**: `GradScaler`, the loss-scaling trick that makes fp16 compute
  trainable.

Verified against Lightning 2.6.6 / torch 2.7.1, single device and DDP
(FSDP and DeepSpeed have their own plugins and are not covered):

| Flag | Plugin | Storage | Compute | Scaler |
|---|---|---|---|---|
| `32-true` | `Precision` (no-op) | fp32 | fp32, matmul internals set by `torch.set_float32_matmul_precision` | none |
| `16-mixed` | `MixedPrecision` | fp32 | autocast fp16 | `GradScaler` |
| `bf16-mixed` | `MixedPrecision` | fp32 | autocast bf16 | none (refuses one) |
| `16-true` | `HalfPrecision` | fp16 | fp16 | none |
| `bf16-true` | `HalfPrecision` | bf16 | bf16 | none |

Facts the decisions below rest on:

- `torch.set_float32_matmul_precision` is **not** part of the flag. It is
  process-global and only affects CUDA. `"highest"` = fp32 internals (default),
  `"high"` = TF32 or bf16x3, `"medium"` = bf16 internals. On a GPU without the
  fast kernels (compute capability < 8, e.g. V100) `"high"` and `"medium"` fall
  back to `"highest"`. It never changes a matmul's output dtype, and it does not
  touch convolutions (`cudnn.allow_tf32`, already `True` by default).
- `16-mixed` skips `optimizer.step` on inf/nan gradients (the LR scheduler
  still steps), syncs the host once per step for the inf check, and refuses
  gradient clipping with optimizers that unscale internally (fused).
- `16-true` has fp16 storage and no scaler: gradients underflow, and Adam's
  `eps=1e-8` rounds to 0 in fp16. Not a training mode.
- `bf16-true` trains, but bf16 storage drops updates smaller than ~0.4% of a
  weight. Its effect on convergence is a hyperparameter question.
- `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True` and
  returns `True` on a V100 (bf16 works there, slowly). "Supported" is the wrong
  test. The right one is **native** bf16: compute capability major >= 8.

## 2. Choices

- `16-true` is never produced.
- `bf16-true` is legal. Whether it converges is tested in an overfit grid
  search, so storage family is intent and belongs in the hash.
- `fp32_matmul_precision` is always stated explicitly and always applied, even
  where it is a no-op (mixed and true-16 run few or no fp32 matmuls; a V100
  ignores it).
- 16-bit storage with no native bf16 is an **error**: there is no substitute.
- 16-bit compute with 32-bit storage and no native bf16 **falls back** to
  `16-mixed` with a warning: a working substitute exists, but it brings the
  scaler's behavior with it.
- CPU (tests, laptop smoke runs): no hardware check. torch's bf16 is functional
  on CPU and speed does not matter there; fp16 is never chosen on CPU (lean).
- DDP: every listed GPU must pass the check. One GPU without native bf16 makes
  the whole run resolve as if none had it.

## 3. Entity: `PrecisionConfig` (intent)

Spec = product of three properties:

| Property | Values | Question it answers |
|---|---|---|
| `compute_family` | `16`, `32` | which bit-width the forward/backward ops run in |
| `storage_family` | `16`, `32` | which bit-width weights, optimizer state and grads live in |
| `fp32_matmul_precision` | `"highest"`, `"high"`, `"medium"` | how fp32 matmuls compute internally |

Illegal combination, rejected by the constructor: `compute_family=32` with
`storage_family=16`.

Source: the recipe's JSON object, exact keys, strict types
(`PrecisionConfig.model_validate`). No default config: the recipe names all
three.

## 4. Conversion: `resolve_precision(config, target) -> ResolvedPrecision`

`target` is a `PrecisionTarget`: the accelerator plus the compute capability of
every device the run uses. `PrecisionTarget.from_devices` reads them from torch.
Resolution itself is pure, so it is testable without a GPU.

| compute | storage | native bf16 on every GPU | Lightning flag |
|---|---|---|---|
| 32 | 32 | any | `32-true` |
| 16 | 16 | yes (or CPU) | `bf16-true` |
| 16 | 16 | no | `PrecisionResolutionError`: switch `storage_family` to 32 |
| 16 | 32 | yes (or CPU) | `bf16-mixed` |
| 16 | 32 | no | `16-mixed` + `PrecisionFallbackWarning` |

`ResolvedPrecision` carries `lightning_flag`, `fp32_matmul_precision`, and
`fallback_from` (`"bf16-mixed"` when the fallback fired, else `None`). It is the
realization: it is recorded next to the run (fingerprint, run log), never hashed.

`apply_fp32_matmul_precision(resolved)` sets the torch global. It must run in
the process that trains (every DDP rank), before the Trainer is built.

## 5. Integration (incubating in ccf_tabformer)

Default path, unchanged: recipe `trainer.precision` (raw `int | str`) →
`FitRecipe.precision` → `DefaultLayout*Engine.get_trainer()` →
`TrainerConfig.precision` → `fit()` → `L.Trainer(precision=...)`. The value is
in `trainer_payload`, so it is hashed.

The one toolbox change: `FitTrainerDocument.precision` also accepts a JSON
object (`int | str | dict`). Existing string recipes hash exactly as before. A
default engine handed an object fails in `TrainerConfig` (`int | str` only).

Project engines (`ccf_tabformer_dl/task_engines/project_engines.py`,
`ProjectTrainValEngine` / `ProjectTrainOnlyEngine`; the timed engines subclass
them):

- `__init__` parses `trainer.precision` into a `PrecisionConfig`. A raw
  Lightning flag fails at construction, before any identity claim.
- `get_trainer()` on a fit: `PrecisionTarget.from_devices` on the resolved
  device indices → `resolve_precision` → `apply_fp32_matmul_precision` →
  `TrainerConfig(precision=<resolved flag>)`. Cached, so it runs once per
  process; every DDP rank builds its own engine. A resolution error is raised
  inside `train()`'s try, so the failed claim is cleaned up.
- `get_trainer()` on an inspect: never resolves. Inspect runs no Lightning fit
  (evaluation is fp32 on `eval_device`), so the config is only read for
  `max_epochs` and carries `32-true`. A `bf16-true` run trained on an A100 can
  be inspected on a V100.
- `get_run_log()` adds `precision_realization` (the `ResolvedPrecision` dict) to
  the logged config. The identity payload is untouched.
- `apply_seed()` calls the project `seed_everything` (`ccf_tabformer_dl/seed.py`):
  the toolbox one minus `set_float32_matmul_precision`.

Moving to the toolbox later: the overrides become the default engines'
`get_trainer` / `apply_seed`, and `trainer.precision` drops the raw form.

Open items:

- **Grid search.** `bf16-true` belongs in an overfit grid search, but the grid
  only spans `experiment_config`. Varying `trainer.precision.storage_family`
  needs trainer axes in the grid.

- **Identity migration.** A recipe moved from a string to an object gets a new
  hash. Done for ccf_tabformer's recipes; other projects are untouched until
  they opt in.
- **find-lr.** Its manual loop builds `AmpSession.from_precision(raw value)`.
  It cannot do `bf16-true` (that needs module conversion). Either it moves to
  `PrecisionConfig` with true-16 refused, or it stays raw for now.
- **`seed_everything`** (toolbox) sets `"medium"` globally. The project copy
  drops that line; the toolbox one should too once this moves.
- **Determinism costs speed.** `seed_everything` turns on
  `use_deterministic_algorithms(warn_only=True)` and turns off
  `cudnn.benchmark`. The old default `apply_seed` did neither, so a project run
  may now be slower. Measure it with a timed run.
- **Cross-host resume.** A `16-mixed` checkpoint carries scaler state; a
  `bf16-mixed` one does not. Lightning's behavior on a mismatch is unverified.
