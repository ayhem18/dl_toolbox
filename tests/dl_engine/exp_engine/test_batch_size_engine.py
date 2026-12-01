"""The batch-size search engine, orchestration only: build_measure is overridden
with a synthetic measure so no CUDA runs."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn

from dl_toolbox.base.file_management.directory import Directory
from dl_toolbox.base.file_management.file import File
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.cache import read_batch_size
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.search import MeasureOutcome
from dl_toolbox.dl_engine.exp_engine.batch_size_engine.engine import (
    DefaultLayoutBatchSizeSearchEngine,
)
from dl_toolbox.dl_engine.runs.common.run_config import OptimizationConfig
from tests.dl_engine.exp_engine.support import (
    cpu_fit_payload,
    layout_from_root,
    scaffold_project,
    write_recipe,
)


class _FakeSearchExperiment:
    def build_net_optimization(self, experiment_config, *, project_root):
        del experiment_config, project_root
        net = nn.Linear(4, 2)
        return net, OptimizationConfig(
            optimizer=torch.optim.Adam(net.parameters(), lr=0.1),
            scheduler=OptimizationConfig.ABSENT,
        )

    def largest_input_shape(self, experiment_config, *, project_root):
        del experiment_config, project_root
        return (4,)

    def build_measure_step(self, experiment_config, *, project_root, device):
        del experiment_config, project_root, device
        return lambda n: None  # unused: build_measure is overridden below


class _CpuSearchEngine(DefaultLayoutBatchSizeSearchEngine):
    true_max = 123

    def build_measure(self):
        return lambda n: MeasureOutcome(fits=n <= self.true_max, peak_bytes=n)


def _budget_recipe(root: Directory, *, name: str, budget_gb: float) -> File:
    payload = copy.deepcopy(
        cpu_fit_payload(name=name, run_group=["bs"], seed=1)
    )
    payload["batch_size"] = {
        "fixed_batch_size_single_device": -1,
        "memory_budget_gb": budget_gb,
    }
    return write_recipe(root, relative_path=f"run_recipes/{name}.json", payload=payload)


def test_search_writes_cache_then_reuses(tmp_path: Path) -> None:
    root = scaffold_project(tmp_path, name="proj_bs", backend="tensorboard")
    recipe = _budget_recipe(root, name="bs_run", budget_gb=8.0)
    layout = layout_from_root(root, name="proj_bs", backend="tensorboard")

    engine = _CpuSearchEngine(layout=layout, recipe=recipe, experiment=_FakeSearchExperiment())
    record = engine.search()
    assert record.batch_size == 123
    assert record.budget_gb == 8.0
    assert record.device_name == "cpu"

    # it is now cached under the fingerprint
    index = layout.batch_size_index()
    cached = read_batch_size(index=index, fingerprint=engine.batch_size_fingerprint())
    assert cached is not None and cached.batch_size == 123

    # a fresh engine for the same recipe reads the cache (search returns the record)
    engine2 = _CpuSearchEngine(layout=layout, recipe=recipe, experiment=_FakeSearchExperiment())
    engine2.true_max = 999  # would change the answer if it re-searched
    assert engine2.search().batch_size == 123


def test_search_requires_budget_mode(tmp_path: Path) -> None:
    import pytest

    from dl_toolbox.dl_engine.exp_engine.batch_size_engine.engine import BatchSizeSearchError

    root = scaffold_project(tmp_path, name="proj_enf", backend="tensorboard")
    # cpu_fit_payload is enforced mode (fixed batch size)
    recipe = write_recipe(
        root, relative_path="run_recipes/enf.json",
        payload=cpu_fit_payload(name="enf", run_group=["bs"], seed=1),
    )
    layout = layout_from_root(root, name="proj_enf", backend="tensorboard")
    engine = _CpuSearchEngine(layout=layout, recipe=recipe, experiment=_FakeSearchExperiment())
    with pytest.raises(BatchSizeSearchError, match="budget"):
        engine.search()
