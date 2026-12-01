"""The mixin, exercised through a fake engine on CPU. No GPU load."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from dl_toolbox.base.file_management.directory import Directory, DirectoryParsePolicy
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.cache import (
    BatchSizeRecord,
    write_batch_size,
)
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.config import (
    BATCH_SIZE_RESOLVE,
    MEMORY_BUDGET_ENFORCED,
    BatchSizeConfig,
)
from dl_toolbox.dl_engine.dl_engine_utils.precision.resolve import (
    PrecisionConfig,
    PrecisionResolutionError,
)
from dl_toolbox.dl_engine.exp_engine.runtime_resolution import (
    RuntimeResolutionError,
    RuntimeResolutionMixin,
)


class FakeEngine(RuntimeResolutionMixin):
    def __init__(self, *, precision: PrecisionConfig, batch_size: BatchSizeConfig, index: Directory) -> None:
        self._precision = precision
        self._batch_size = batch_size
        self._index = index
        self._net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
        self._optimizer = torch.optim.Adam(self._net.parameters(), lr=0.1)

    def get_precision_config(self) -> PrecisionConfig:
        return self._precision

    def get_batch_size_config(self) -> BatchSizeConfig:
        return self._batch_size

    def build_model_and_optimizer(self) -> tuple[nn.Module, torch.optim.Optimizer]:
        return self._net, self._optimizer

    def get_largest_input_shape(self) -> tuple[int, ...]:
        return (32, 4)

    def get_resolution_device(self) -> torch.device:
        return torch.device("cpu")

    def get_batch_size_index(self) -> Directory:
        return self._index


def _precision(mode: str = "bf16_mixed") -> PrecisionConfig:
    return PrecisionConfig.model_validate({"mode": mode, "fp32_matmul_precision": "medium"})


def _enforced(n: int) -> BatchSizeConfig:
    return BatchSizeConfig.model_validate(
        {"fixed_batch_size_single_device": n, "memory_budget_gb": MEMORY_BUDGET_ENFORCED}
    )


def _budget(gb: float) -> BatchSizeConfig:
    return BatchSizeConfig.model_validate(
        {"fixed_batch_size_single_device": BATCH_SIZE_RESOLVE, "memory_budget_gb": gb}
    )


def _index(tmp_path) -> Directory:
    return Directory.from_absolute(path=tmp_path, policy=DirectoryParsePolicy.CREATE)


def test_resolve_precision_uses_config_and_device(tmp_path) -> None:
    engine = FakeEngine(precision=_precision("bf16_mixed"), batch_size=_enforced(8), index=_index(tmp_path))
    # bf16 is native on CPU in our rules
    assert engine.resolve_precision().lightning_flag == "bf16-mixed"
    engine_fp16 = FakeEngine(precision=_precision("fp16_mixed"), batch_size=_enforced(8), index=_index(tmp_path))
    with pytest.raises(PrecisionResolutionError):  # fp16 autocast unsupported on CPU
        engine_fp16.resolve_precision()


def test_enforced_mode_returns_value_without_cache(tmp_path) -> None:
    engine = FakeEngine(precision=_precision(), batch_size=_enforced(512), index=_index(tmp_path))
    assert engine.get_batch_size() == 512
    # no fingerprint in enforced mode
    with pytest.raises(RuntimeResolutionError):
        engine.batch_size_fingerprint()


def test_budget_mode_raises_until_cached_then_returns(tmp_path) -> None:
    index = _index(tmp_path)
    engine = FakeEngine(precision=_precision(), batch_size=_budget(40.0), index=index)
    with pytest.raises(RuntimeResolutionError, match="run the batch-size search"):
        engine.get_batch_size()
    fingerprint = engine.batch_size_fingerprint()
    write_batch_size(
        index=index,
        fingerprint=fingerprint,
        record=BatchSizeRecord(
            batch_size=2028, measured_peak_gib=31.0, budget_gb=40.0, margin=0.9,
            device_name="cpu",
        ),
    )
    assert engine.get_batch_size() == 2028


def test_fingerprint_is_stable_across_calls(tmp_path) -> None:
    engine = FakeEngine(precision=_precision(), batch_size=_budget(40.0), index=_index(tmp_path))
    assert engine.batch_size_fingerprint() == engine.batch_size_fingerprint()
