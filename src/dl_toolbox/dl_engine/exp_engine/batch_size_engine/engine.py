"""The single-device batch-size search run.

Not a tracked experiment: it populates the project batch-size cache keyed by the
memory fingerprint (standards/contract/proposals/batch_size_single_device.md).
It reuses the fit recipe (budget mode) and the mixin's resolve/fingerprint, and
asks the experiment for one measurement step. Server tool: it allocates the
largest tensors that fit.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from dl_toolbox.base.file_management.directory import Directory
from dl_toolbox.base.file_management.file import File
from dl_toolbox.base.input_output.json_io import read_object
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.cache import BatchSizeRecord
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.config import BatchSizeMode
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.run import run_batch_size_search
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.search import (
    DEFAULT_MARGIN,
    cuda_measure,
)
from dl_toolbox.dl_engine.dl_engine_utils.precision.resolve import (
    apply_fp32_matmul_precision,
)
from dl_toolbox.dl_engine.exp_engine.runtime_resolution import RuntimeResolutionMixin
from dl_toolbox.dl_engine.exp_engine.train_val_engine.default_layout import (
    devices_and_strategy,
)
from dl_toolbox.dl_engine.exp_engine.train_val_engine.recipe import parse_fit_recipe
from dl_toolbox.dl_engine.runs.common.run_config import OptimizationConfig
from dl_toolbox.project_layout.project_layout import ProjectLayout

_BYTES_PER_GIB = 2**30


class BatchSizeSearchError(ValueError):
    pass


class DefaultLayoutBatchSizeSearchEngine(RuntimeResolutionMixin):
    """Resolve the single-device batch size for a budget-mode recipe and cache it."""

    def __init__(
        self,
        *,
        layout: ProjectLayout,
        recipe: File,
        experiment: object,
        force: bool = False,
    ) -> None:
        if not isinstance(layout, ProjectLayout):
            raise TypeError(f"layout must be ProjectLayout, got {type(layout)!r}")
        if not isinstance(recipe, File):
            raise TypeError(f"recipe must be File, got {type(recipe)!r}")
        if not isinstance(force, bool):
            raise TypeError(f"force must be bool, got {type(force)!r}")
        self._layout = layout
        self._recipe = parse_fit_recipe(
            read_object(file=recipe),
            tracking_backend=layout.tracking_backend,
            hash_manager=layout.hash_manager,
        )
        self._experiment = _bind_search_experiment(experiment)
        self._force = force
        self._devices_strategy: tuple[tuple[int, ...], str] | None = None

    # --- RuntimeResolutionMixin getters ---

    def build_model_and_optimizer(self) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
        net, optimization = self._experiment.build_net_optimization(
            self._recipe.experiment_config, project_root=self._layout.root
        )
        if not isinstance(net, torch.nn.Module):
            raise TypeError(f"build_net_optimization net must be nn.Module, got {type(net)!r}")
        if not isinstance(optimization, OptimizationConfig):
            raise TypeError(
                "build_net_optimization optimization must be OptimizationConfig, "
                f"got {type(optimization)!r}"
            )
        return net, optimization.optimizer

    def get_largest_input_shape(self) -> tuple[int, ...]:
        shape = self._experiment.largest_input_shape(
            self._recipe.experiment_config, project_root=self._layout.root
        )
        return tuple(int(dim) for dim in shape)

    def get_precision_config(self):
        return self._recipe.precision_config

    def get_batch_size_config(self):
        return self._recipe.batch_size_config

    def get_resolution_device(self) -> torch.device:
        devices, _ = self._resolved_devices()
        if self._recipe.accelerator == "cpu":
            return torch.device("cpu")
        return torch.device("cuda", devices[0])

    def get_batch_size_index(self) -> Directory:
        return self._layout.batch_size_index()

    def _resolved_devices(self) -> tuple[tuple[int, ...], str]:
        if self._devices_strategy is None:
            self._devices_strategy = devices_and_strategy(
                accelerator=self._recipe.accelerator,
                devices_field=self._recipe.devices_field,
            )
        return self._devices_strategy

    def apply_seed(self) -> None:
        seed = self._recipe.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # --- search ---

    def build_measure(self):
        """A measure(n) -> MeasureOutcome. Overridden in tests to avoid CUDA."""
        device = self.get_resolution_device()
        config = self.get_batch_size_config()
        run_step = self._experiment.build_measure_step(
            self._recipe.experiment_config,
            project_root=self._layout.root,
            device=device,
        )
        return cuda_measure(
            run_step=run_step,
            device=device,
            budget_bytes=int(config.memory_budget_gb * _BYTES_PER_GIB),
            margin=DEFAULT_MARGIN,
        )

    def search(self) -> BatchSizeRecord:
        config = self.get_batch_size_config()
        if config.mode != BatchSizeMode.BUDGET:
            raise BatchSizeSearchError(
                "batch-size search needs a budget-mode recipe (memory_budget_gb set)"
            )
        self.apply_seed()
        apply_fp32_matmul_precision(self.resolve_precision())
        return run_batch_size_search(
            index=self.get_batch_size_index(),
            fingerprint=self.batch_size_fingerprint(),
            budget_gb=config.memory_budget_gb,
            device_name=_device_name(self.get_resolution_device()),
            measure=self.build_measure(),
            margin=DEFAULT_MARGIN,
            force=self._force,
        )


def _device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return device.type


def _bind_search_experiment(experiment: object) -> object:
    bound = experiment() if isinstance(experiment, type) else experiment
    for method in ("build_net_optimization", "largest_input_shape", "build_measure_step"):
        if not callable(getattr(bound, method, None)):
            raise TypeError(f"search experiment must have {method}")
    return bound
