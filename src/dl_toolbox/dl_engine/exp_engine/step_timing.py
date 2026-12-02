"""Timed engine variants: a default-layout engine plus one StepTimingProbe.

A timed engine is its own type, not an `if` inside the default engine. The shared
`StepTimingMixin.get_callbacks()` places the probe under `<run artifacts>/step_timing/`.
`get_callbacks()` is called by `train()` after the identity claim, so the artifacts
directory exists by then. Mix it into any Lightning-fit engine (train-val, train-only,
and find-lr when wanted); the batch-size search engine runs no Lightning fit and does
not get it.
"""

from __future__ import annotations

import lightning as L

from dl_toolbox.base.file_management.directory import (
    Directory,
    DirectoryParsePolicy,
    DirectorySpec,
)
from dl_toolbox.dl_engine.dl_engine_utils.step_timing import StepTimingProbe
from dl_toolbox.dl_engine.exp_engine.train_only_engine.default_layout import (
    DefaultLayoutTrainOnlyEngine,
)
from dl_toolbox.dl_engine.exp_engine.train_val_engine.default_layout import (
    DefaultLayoutTrainValEngine,
)

STEP_TIMING_DIRNAME = "step_timing"


class StepTimingMixin:
    """Adds one StepTimingProbe, under <run artifacts>/step_timing/, to get_callbacks().

    Depends on the RunOccupancy getters every engine has (require_identity,
    get_artifacts_directory); it is only mixed into concrete default-layout engines.
    """

    def get_callbacks(self) -> tuple[L.Callback, ...]:
        self.require_identity()
        artifacts = self.get_artifacts_directory()
        if artifacts.spec != DirectorySpec.EXISTS:
            raise FileNotFoundError(
                f"artifacts directory does not exist: {artifacts.path}"
            )
        output = Directory.from_under(
            root=artifacts,
            relative_path=STEP_TIMING_DIRNAME,
            policy=DirectoryParsePolicy.CREATE,
        )
        return (StepTimingProbe(output=output),)


class TimedTrainValEngine(StepTimingMixin, DefaultLayoutTrainValEngine):
    pass


class TimedTrainOnlyEngine(StepTimingMixin, DefaultLayoutTrainOnlyEngine):
    pass


def train_val_engine_class(*, is_timed: bool) -> type[DefaultLayoutTrainValEngine]:
    _require_bool(is_timed)
    return TimedTrainValEngine if is_timed else DefaultLayoutTrainValEngine


def train_only_engine_class(*, is_timed: bool) -> type[DefaultLayoutTrainOnlyEngine]:
    _require_bool(is_timed)
    return TimedTrainOnlyEngine if is_timed else DefaultLayoutTrainOnlyEngine


def _require_bool(is_timed: object) -> None:
    if not isinstance(is_timed, bool):
        raise TypeError(f"is_timed must be bool, got {type(is_timed)!r}")
