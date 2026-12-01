# Single-device batch size + the sub-config/resolve/validate pattern (proposal)

A design map, not code. One pattern, two uses: precision (a **revision** of code
already written) and single-device batch size (**new**). The batch-size engine's
precedent is `find_lr_engine/` — a non-train `RunOccupancy` run with its own
recipe and getters.

## 0. The pattern (replaces intent -> resolved mutation)

Earlier precision work mutated the config: a recipe stated intent, the engine
resolved it to a Lightning flag, and the realization was recorded beside the
identity. That intent/realization split is dropped.

- A **config section** states the behavior exactly. It is part of the recipe and
  is hashed like everything else.
- Heavy or hardware-specific **resolution runs as its own command**, writing a
  keyed artifact.
- A real run only **validates / looks up**. It never mutates its own config and
  never silently substitutes a different behavior. If the config cannot be
  honored on this machine, that is an **error**, and the user writes a new config
  for this machine.

Cost: more commands. Gain: the config is the single source of truth, the
identity needs no realization side-channel, and every behavior change is a
visible config change.

## 1. Where these configs live — not in the trainer

Both are **top-level recipe sections**, siblings of `experiment_config`, not
fields of the trainer block. This is the first step of the stated end goal:
**remove `TrainerConfig` as a recipe-facing schema**, because "the trainer" is an
internal object the engine assembles, not something a recipe should describe.
Precision and batch size are run-level needs, so they leave the trainer block
first; the remaining trainer fields (devices, max_epochs, accumulation,
early_stopping) stay as an internal assembly target until a later change moves
them out too.

Consequence for `TrainerConfig`: its `precision` field goes back to a plain
resolved flag (`int | str`), set internally by the engine from the top-level
precision section — it is no longer parsed from the recipe.

### 1a. PrecisionConfig (revision)

The two-axis model in code (`compute_family` x `storage_family`) relied on the
bf16-mixed -> 16-mixed **fallback** to disambiguate the 16-bit case. With the
fallback gone, `(compute=16, storage=32)` no longer says whether the dtype is
bf16 or fp16 — both are legal on different hardware. So the config names the
behavior directly.

*Lean:* a single mode plus the matmul knob.

| field | values | -> Lightning flag |
|---|---|---|
| `mode` | `fp32` | `32-true` |
|        | `bf16_mixed` | `bf16-mixed` |
|        | `fp16_mixed` | `16-mixed` |
|        | `bf16_true` | `bf16-true` |
| `fp32_matmul_precision` | `highest` / `high` / `medium` | `torch.set_float32_matmul_precision` |

`16-true` is not offered. Validation against the device:

- `bf16_mixed` / `bf16_true`: require **native** bf16 (compute capability >= 8),
  else **error** ("this GPU has no native bf16; write an fp16_mixed config for
  it"). No fallback, no warning-and-switch.
- `fp16_mixed`: requires CUDA tensor cores (sm70+); error on CPU (fp16 autocast
  is CPU-unsupported) and on a GPU without them.
- `fp32`: always legal.

The flag is a pure function of `mode`; the device only gates legality. So
`PrecisionConfig` sits in the hashed identity and nothing precision-related is
recorded as realization. This retires `resolve.py`'s `PrecisionFallbackWarning` /
`fallback_from` and the `ResolvedPrecision` realization dict in the run log.

### 1b. BatchSizeConfig (new)

Two fields, exactly one active; the other holds a sentinel.

| field | meaning |
|---|---|
| `fixed_batch_size_single_device` | enforce this micro-batch; sentinel = resolve instead |
| `memory_budget_gb` | resolve the largest micro-batch fitting this budget; sentinel = enforced |

- **enforced**: `fixed_batch_size_single_device = N`. Used directly, is in the
  identity, needs no search and no lookup. Device-independent intent.
- **budget**: `memory_budget_gb = G`. The micro-batch is resolved by the separate
  search run (section 3). At a real run's launch the engine computes the identity,
  looks it up, and **errors if absent** — never searches inline.

The recipe identity carries the config (N, or the budget G), never a
budget-resolved N. The resolved N depends on the device and lives only in the
search artifact (section 4), keyed by an identity that includes the device.

## 2. The resolution methods live in the abstraction, implemented by default

Precision and batch size each get their **own method on the abstract engine**,
concrete and inherited — not logic buried in `get_trainer()`. A recipe section
deserves a method that processes it. The engines that fit a model (train,
train-only, and the new search engine) share these through one **mixin** (lean),
so the implementation exists once and the search run and the train run compute an
identical fingerprint by construction.

Concrete, default-implemented on the mixin:

- `resolve_precision()` -> resolved flag + matmul setting. Reads the precision
  config, validates against the target device, errors on an illegal pair.
  `get_trainer()` and the search run *call* this; neither re-derives it.
  (Applying the matmul setting process-globally stays a separate call in the run
  path, so every DDP rank does it; `resolve_precision` itself is pure.)
- `batch_size_fingerprint()` -> hash. The shared cache key (section 4), built
  from the **constructed objects**.
- `get_batch_size()` -> int. The train-side consumer (section 5).

Abstract getters these rest on — most already exist:

- `get_net()`, `get_optimization()` — exist, reused.
- `get_precision_config()`, `get_batch_size_config()` — the two new top-level
  sections (DefaultLayout reads them from the parsed recipe).
- `get_largest_input_shape()` — **new**, project-provided (constant for
  fixed-width); the one input no existing getter supplies.
- a target-device accessor — the engine already resolves devices for the trainer.

This **does** extend the train engine ABCs (one new abstract getter plus the
inherited methods), reversing the previous draft's "don't touch them" — on
purpose: if precision and batch size are first-class config, processing them is
first-class engine behavior, not a project patch.

## 3. The search engine (new, mirrors `find_lr_engine/`)

New package `dl_engine/exp_engine/batch_size_engine/`.
`BatchSizeSearchEngine(RunOccupancy, mixin)` — inherits the mixin's
`resolve_precision()` and `batch_size_fingerprint()`, and the project fills the
same abstract getters (`get_net`, `get_optimization`, `get_largest_input_shape`,
`get_precision_config`, `get_batch_size_config`, `apply_seed`, `get_run_log`).
Because it shares the mixin with the train engines, the fingerprint it writes is
the one they later read.

`search()` (entry point, like `find()`):

1. apply seed + resolve precision (same numeric environment as the real run, or
   the measurement is for a different setup).
2. build model + optimizer; synthesize the worst-case batch from the shape.
3. power search (double until over budget / OOM) then binary search; each trial
   runs **forward -> backward -> optimizer.step()** (Adam state is allocated on
   the first step — a forward-only probe understates peak), reading
   `max_memory_allocated()` against `budget x margin`.
4. write the fitting micro-batch to the cache (section 4).

## 4. Identity + cache

The batch-size **fingerprint** hashes what sets single-device peak memory:
model module structure + parameter shapes (from the built model, so a forgotten
field cannot silently reuse a wrong answer), optimizer class, resolved precision
flag, worst-case input shape, budget G, and the **device signature** (GPU model +
torch/CUDA/cuDNN).

Stored by `ProjectLayout` in a scaffolding-readable location — a new
`batch_size_index()` directory beside `identity_index()`, one small JSON per
fingerprint: `{fingerprint -> {batch_size, device, measured_peak_gib, budget_gb,
margin}}`. Device is in the key, so servers A and B get separate entries and the
cache is safe to sync between machines.

## 5. get_batch_size() — a default method in every fitting engine

`get_batch_size()` is inherited from the mixin, not a project override:

- read and validate the batch-size config.
- enforced mode -> return `fixed_batch_size_single_device`.
- budget mode -> `batch_size_fingerprint()` over the built objects, read
  `batch_size_index()`, return the stored value or **raise** ("run the batch-size
  search for this config on this device first"). Never searches inline.

`experiment_config.data.batch_size` is removed; the experiment receives the value
from `get_batch_size()`. (Open: whether the engine passes N into `build_fit`, or
the experiment calls `get_batch_size`.)

## 6. Config structure

```mermaid
graph TD
  R["fit recipe"]
  R --> PR["precision section<br/>mode, fp32_matmul_precision"]
  R --> BS["batch_size section<br/>fixed_single_device or memory_budget_gb"]
  R --> EC["experiment_config<br/>model, optimizer, data shape"]
  R --> TRM["trainer section, shrinking, internal target<br/>devices, max_epochs, accumulate, early_stopping"]
  PR --> ID["run identity, hashed"]
  BS --> ID
  EC --> ID
  TRM --> ID
```

Note: in budget mode the `batch_size` section contributes the budget G to the
identity, never the resolved N.

## 7. Resolve / lookup flow

```mermaid
graph LR
  subgraph s1["batch-size search run"]
    A["recipe plus budget"] --> B["build model, optimizer, shape<br/>resolve precision"]
    B --> C["fingerprint of model, optimizer,<br/>precision, shape, budget, device"]
    C --> D["power then binsearch<br/>fwd, bwd, optimizer.step"]
    D --> E[("batch_size_index<br/>fingerprint maps to N")]
  end
  subgraph s2["train run"]
    F["same recipe"] --> G{"batch_size mode"}
    G -->|"fixed"| H["use N directly"]
    G -->|"budget"| I["recompute same fingerprint"]
    I --> E
    E -->|"hit"| J["use N to build loaders"]
    E -->|"miss"| K["raise: run search first"]
  end
```

## 8. dl_toolbox file-change map

```mermaid
graph TD
  classDef new fill:#1b5e20,stroke:#a5d6a7,color:#ffffff;
  classDef mod fill:#4a3b00,stroke:#ffd54f,color:#ffffff;

  REC["recipe.py schema<br/>precision and batch_size top-level, out of trainer"]:::mod
  RUNC["run_config.py<br/>TrainerConfig.precision back to resolved flag"]:::mod
  PC["precision_config.py<br/>PrecisionConfig, mode enum"]:::new
  BC["batch_size_config.py<br/>BatchSizeConfig, sentinels"]:::new
  RES["precision/resolve.py<br/>drop fallback, validate to flag, error"]:::mod
  SEED["seed.py<br/>drop set_float32_matmul_precision"]:::mod
  BSUTIL["dl_engine_utils/batch_size/<br/>search, fingerprint, cache"]:::new
  MIX["runtime resolution mixin<br/>resolve_precision, batch_size_fingerprint, get_batch_size"]:::new
  BSE["exp_engine/batch_size_engine/<br/>new ABC plus default_layout"]:::new
  PL["project_layout.py<br/>add batch_size_index"]:::mod
  ABC["train and train-only engines<br/>inherit mixin, add get_largest_input_shape"]:::mod

  PC --> REC
  BC --> REC
  REC --> RUNC
  RES --> MIX
  PC --> MIX
  BC --> MIX
  BSUTIL --> MIX
  PL --> MIX
  MIX --> ABC
  MIX --> BSE
  BSUTIL --> BSE
  PL --> BSE
```

## 9. Project (ccf_tabformer) consequences — noted, not the focus

- Precision resolution moves from `project_engines.py` into the shared mixin's
  `resolve_precision()`; the project's `seed.py` copy dissolves (the matmul
  setting rides with precision now).
- `get_batch_size()` and `resolve_precision()` are inherited, so the project only
  supplies `get_largest_input_shape()` (constant for fixed-width) and the two
  config-section getters, adds a concrete `BatchSizeSearchEngine`, and a launch
  script (like step-timing / find-lr).
- `experiment_config.data.batch_size` is removed; recipes gain top-level
  `precision` and `batch_size` sections. Every recipe identity changes again.
- The search is a server tool; on the laptop it must be budget-capped or refused
  (large allocations freeze the machine).

## 10. Decisions + the one open question

Decided:

1. **TrainerConfig removal pace** — gradual: only precision + batch size leave the
   trainer now.
2. **PrecisionConfig shape** — single `mode` enum + the matmul knob.
3. **Identity source** — fingerprint the **built objects**, not recipe-level
   values.
4. **budget curve** — measure once per budget; no analytic curve fit.

Open:

- **batch-size handoff**: the engine passes N into `build_fit`, vs. the
  experiment calling `get_batch_size()`. (The only remaining wiring choice.)
