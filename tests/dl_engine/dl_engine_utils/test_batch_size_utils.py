"""No GPU load here: the search driver uses a synthetic measure, the fingerprint
a tiny CPU model, the cache a temp dir."""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from dl_toolbox.base.file_management.directory import Directory, DirectoryParsePolicy
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.cache import (
    BatchSizeRecord,
    read_batch_size,
    write_batch_size,
)
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.config import (
    BATCH_SIZE_RESOLVE,
    MEMORY_BUDGET_ENFORCED,
    BatchSizeConfig,
    BatchSizeMode,
)
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.fingerprint import (
    batch_size_fingerprint,
    device_signature,
)
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.search import (
    BatchSizeSearchError,
    MeasureOutcome,
    search_max_batch_size,
)

CPU = torch.device("cpu")


def _model(d: int = 8) -> nn.Module:
    return nn.Sequential(nn.Linear(4, d), nn.ReLU(), nn.Linear(d, 2))


def _budget() -> BatchSizeConfig:
    return BatchSizeConfig.model_validate(
        {"fixed_batch_size_single_device": BATCH_SIZE_RESOLVE, "memory_budget_gb": 40}
    )


# ---- config ----

def test_enforced_and_budget_modes_parse() -> None:
    enforced = BatchSizeConfig.model_validate(
        {"fixed_batch_size_single_device": 512, "memory_budget_gb": MEMORY_BUDGET_ENFORCED}
    )
    assert enforced.mode == BatchSizeMode.ENFORCED
    assert enforced.fixed_batch_size_single_device == 512
    budget = _budget()
    assert budget.mode == BatchSizeMode.BUDGET
    assert budget.memory_budget_gb == 40.0  # int coerced to float


@pytest.mark.parametrize(
    "payload",
    [
        {"fixed_batch_size_single_device": 512, "memory_budget_gb": 40.0},  # both active
        {
            "fixed_batch_size_single_device": BATCH_SIZE_RESOLVE,
            "memory_budget_gb": MEMORY_BUDGET_ENFORCED,
        },  # neither active
        {"fixed_batch_size_single_device": 0, "memory_budget_gb": MEMORY_BUDGET_ENFORCED},
        {"fixed_batch_size_single_device": BATCH_SIZE_RESOLVE, "memory_budget_gb": 0.0},
        {"fixed_batch_size_single_device": BATCH_SIZE_RESOLVE, "memory_budget_gb": -5.0},
        {"fixed_batch_size_single_device": True, "memory_budget_gb": MEMORY_BUDGET_ENFORCED},
        {"fixed_batch_size_single_device": 512, "memory_budget_gb": "40"},
        {
            "fixed_batch_size_single_device": 512,
            "memory_budget_gb": MEMORY_BUDGET_ENFORCED,
            "extra": 1,
        },
    ],
)
def test_malformed_config_is_rejected(payload: dict) -> None:
    with pytest.raises(ValidationError):
        BatchSizeConfig.model_validate(payload)


# ---- search driver ----

def _monotonic(true_max: int):
    return lambda n: MeasureOutcome(fits=n <= true_max, peak_bytes=n)


def test_search_finds_exact_boundary_uncapped() -> None:
    for true_max in (1, 2, 3, 7, 16, 17, 100, 513, 2029):
        result = search_max_batch_size(measure=_monotonic(true_max), max_trials=200)
        assert result.batch_size == true_max, true_max
        assert result.peak_bytes == true_max


def test_search_respects_the_cap() -> None:
    # true_max beyond the cap -> return the cap
    result = search_max_batch_size(measure=_monotonic(10_000), max_batch=256, max_trials=200)
    assert result.batch_size == 256
    # true_max below the cap -> return true_max
    result = search_max_batch_size(measure=_monotonic(200), max_batch=256, max_trials=200)
    assert result.batch_size == 200


def test_search_init_equals_cap_that_fits() -> None:
    result = search_max_batch_size(
        measure=_monotonic(10), init=4, max_batch=4, max_trials=50
    )
    assert result.batch_size == 4


def test_search_raises_when_smallest_does_not_fit() -> None:
    with pytest.raises(BatchSizeSearchError):
        search_max_batch_size(measure=lambda n: MeasureOutcome(fits=False, peak_bytes=None))


def test_search_validates_arguments() -> None:
    good = _monotonic(8)
    with pytest.raises(ValueError):
        search_max_batch_size(measure=good, init=0)
    with pytest.raises(ValueError):
        search_max_batch_size(measure=good, init=4, max_batch=2)
    with pytest.raises(ValueError):
        search_max_batch_size(measure=good, max_trials=1)


# ---- fingerprint ----

def test_fingerprint_is_deterministic_and_sensitive() -> None:
    def fp(model, opt_cls, flag="bf16-mixed", shape=(32, 10), budget=40.0):
        model_ = model
        opt = opt_cls(model_.parameters(), lr=0.1)
        return batch_size_fingerprint(
            model=model_, optimizer=opt, precision_flag=flag,
            largest_input_shape=shape, budget_gb=budget, device=CPU,
        )

    base = fp(_model(8), torch.optim.Adam)
    # same inputs -> same hash (lr differs, does not matter)
    again = batch_size_fingerprint(
        model=_model(8), optimizer=torch.optim.Adam(_model(8).parameters(), lr=0.9),
        precision_flag="bf16-mixed", largest_input_shape=(32, 10), budget_gb=40.0, device=CPU,
    )
    assert base == again
    assert len(base) == 64
    # each memory-relevant input changes the hash
    assert fp(_model(16), torch.optim.Adam) != base          # model size
    assert fp(_model(8), torch.optim.SGD) != base            # optimizer class
    assert fp(_model(8), torch.optim.Adam, flag="16-mixed") != base   # precision
    assert fp(_model(8), torch.optim.Adam, shape=(64, 10)) != base    # input shape
    assert fp(_model(8), torch.optim.Adam, budget=24.0) != base       # budget


def test_fingerprint_rejects_bad_inputs() -> None:
    model, opt = _model(), torch.optim.SGD(_model().parameters(), lr=0.1)
    with pytest.raises(ValueError):
        batch_size_fingerprint(
            model=model, optimizer=opt, precision_flag="",
            largest_input_shape=(32,), budget_gb=40.0, device=CPU,
        )
    with pytest.raises(ValueError):
        batch_size_fingerprint(
            model=model, optimizer=opt, precision_flag="bf16-mixed",
            largest_input_shape=(0,), budget_gb=40.0, device=CPU,
        )
    with pytest.raises(ValueError):
        batch_size_fingerprint(
            model=model, optimizer=opt, precision_flag="bf16-mixed",
            largest_input_shape=(32,), budget_gb=0.0, device=CPU,
        )


def test_cpu_device_signature_needs_no_cuda() -> None:
    sig = device_signature(CPU)
    assert sig["kind"] == "cpu"
    assert "torch" in sig["libraries"]


# ---- cache ----

def test_cache_round_trip(tmp_path) -> None:
    index = Directory.from_absolute(path=tmp_path, policy=DirectoryParsePolicy.CREATE)
    digest = batch_size_fingerprint(
        model=_model(), optimizer=torch.optim.Adam(_model().parameters(), lr=0.1),
        precision_flag="bf16-mixed", largest_input_shape=(32, 10), budget_gb=40.0, device=CPU,
    )
    assert read_batch_size(index=index, fingerprint=digest) is None
    record = BatchSizeRecord(
        batch_size=2028, measured_peak_gib=31.4, budget_gb=40.0, margin=0.9,
        device_name="Tesla V100S-PCIE-32GB",
    )
    write_batch_size(index=index, fingerprint=digest, record=record)
    read = read_batch_size(index=index, fingerprint=digest)
    assert read is not None
    assert read.batch_size == 2028
    assert read.device_name == "Tesla V100S-PCIE-32GB"


def test_cache_rejects_non_sha256_key(tmp_path) -> None:
    index = Directory.from_absolute(path=tmp_path, policy=DirectoryParsePolicy.CREATE)
    with pytest.raises(ValueError):
        read_batch_size(index=index, fingerprint="not-a-hash")


# ---- run orchestrator ----

def _digest() -> str:
    return batch_size_fingerprint(
        model=_model(), optimizer=torch.optim.Adam(_model().parameters(), lr=0.1),
        precision_flag="bf16-mixed", largest_input_shape=(32, 10), budget_gb=40.0, device=CPU,
    )


def test_run_searches_then_caches_and_reuses(tmp_path) -> None:
    from dl_toolbox.dl_engine.dl_engine_utils.batch_size.run import run_batch_size_search

    index = Directory.from_absolute(path=tmp_path, policy=DirectoryParsePolicy.CREATE)
    digest = _digest()
    calls = {"n": 0}

    def measure(n):
        calls["n"] += 1
        return MeasureOutcome(fits=n <= 300, peak_bytes=n)

    rec = run_batch_size_search(
        index=index, fingerprint=digest, budget_gb=40.0, device_name="cpu",
        measure=measure, margin=0.9,
    )
    assert rec.batch_size == 300
    assert rec.budget_gb == 40.0 and rec.margin == 0.9 and rec.device_name == "cpu"
    first_calls = calls["n"]
    assert first_calls > 0

    # second call hits the cache: measure is not invoked again
    rec2 = run_batch_size_search(
        index=index, fingerprint=digest, budget_gb=40.0, device_name="cpu",
        measure=measure,
    )
    assert rec2.batch_size == 300
    assert calls["n"] == first_calls

    # force re-runs the search
    run_batch_size_search(
        index=index, fingerprint=digest, budget_gb=40.0, device_name="cpu",
        measure=measure, force=True,
    )
    assert calls["n"] > first_calls
