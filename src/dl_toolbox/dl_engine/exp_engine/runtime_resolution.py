"""Runtime resolution shared by the engines that fit a model.

Precision and batch size each get their own default-implemented method here, so
the search run and the train run compute an identical fingerprint by inheriting
the same code. Only the raw-material getters are abstract.

See standards/contract/proposals/batch_size_single_device.md.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.optim import Optimizer

from dl_toolbox.base.file_management.directory import Directory
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.cache import read_batch_size
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.config import (
    BatchSizeConfig,
    BatchSizeMode,
)
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.fingerprint import (
    batch_size_fingerprint,
)
from dl_toolbox.dl_engine.dl_engine_utils.precision.resolve import (
    PrecisionConfig,
    PrecisionTarget,
    ResolvedPrecision,
    resolve_precision,
)


class RuntimeResolutionError(RuntimeError):
    """A budget-mode batch size was requested but not resolved yet."""


class RuntimeResolutionMixin(ABC):
    """Default resolve_precision / batch_size_fingerprint / get_batch_size."""

    @abstractmethod
    def get_precision_config(self) -> PrecisionConfig:
        raise NotImplementedError

    @abstractmethod
    def get_batch_size_config(self) -> BatchSizeConfig:
        raise NotImplementedError

    @abstractmethod
    def build_model_and_optimizer(self) -> tuple[nn.Module, Optimizer]:
        """A fresh (net, optimizer) for fingerprinting / measuring. No loaders."""
        raise NotImplementedError

    @abstractmethod
    def get_largest_input_shape(self) -> tuple[int, ...]:
        raise NotImplementedError

    @abstractmethod
    def get_resolution_device(self) -> torch.device:
        raise NotImplementedError

    @abstractmethod
    def get_batch_size_index(self) -> Directory:
        raise NotImplementedError

    def resolve_precision(self) -> ResolvedPrecision:
        target = PrecisionTarget.from_device(self.get_resolution_device())
        return resolve_precision(self.get_precision_config(), target=target)

    def batch_size_fingerprint(self) -> str:
        config = self.get_batch_size_config()
        if config.mode != BatchSizeMode.BUDGET:
            raise RuntimeResolutionError(
                "batch_size_fingerprint is only defined in budget mode"
            )
        model, optimizer = self.build_model_and_optimizer()
        return batch_size_fingerprint(
            model=model,
            optimizer=optimizer,
            precision_flag=self.resolve_precision().lightning_flag,
            largest_input_shape=self.get_largest_input_shape(),
            budget_gb=config.memory_budget_gb,
            device=self.get_resolution_device(),
        )

    def get_batch_size(self) -> int:
        """Enforced value, or the cached budget-mode result; never searches here."""
        config = self.get_batch_size_config()
        if config.mode == BatchSizeMode.ENFORCED:
            return config.fixed_batch_size_single_device
        fingerprint = self.batch_size_fingerprint()
        record = read_batch_size(
            index=self.get_batch_size_index(), fingerprint=fingerprint
        )
        if record is None:
            raise RuntimeResolutionError(
                "no batch size cached for this config on device "
                f"{self.get_resolution_device()}; run the batch-size search for it "
                f"first (fingerprint {fingerprint[:12]})"
            )
        return record.batch_size
