from __future__ import annotations

from pathlib import Path

import pytest

from dl_toolbox.dl_engine.exp_engine.step_timing import (
    StepTimingMixin,
    TimedTrainOnlyEngine,
    TimedTrainValEngine,
    train_only_engine_class,
    train_val_engine_class,
)
from dl_toolbox.dl_engine.exp_engine.train_only_engine.default_layout import (
    DefaultLayoutTrainOnlyEngine,
)
from dl_toolbox.dl_engine.exp_engine.train_val_engine.default_layout import (
    DefaultLayoutTrainValEngine,
)
from dl_toolbox.dl_engine.exp_engine.train_val_engine.train_val_engine import (
    EnginePurpose,
    IdentityOverwritePolicy,
)

from tests.dl_engine.exp_engine.support import (
    LinearBinaryExperiment,
    cpu_fit_payload,
    layout_from_root,
    scaffold_project,
    write_recipe,
)


def test_selectors_pick_type_from_is_timed() -> None:
    assert train_val_engine_class(is_timed=True) is TimedTrainValEngine
    assert train_val_engine_class(is_timed=False) is DefaultLayoutTrainValEngine
    assert train_only_engine_class(is_timed=True) is TimedTrainOnlyEngine
    assert train_only_engine_class(is_timed=False) is DefaultLayoutTrainOnlyEngine


def test_is_timed_must_be_bool() -> None:
    with pytest.raises(TypeError, match="is_timed"):
        train_val_engine_class(is_timed=1)
    with pytest.raises(TypeError, match="is_timed"):
        train_only_engine_class(is_timed=1)


def test_timed_types_are_default_layout_plus_mixin() -> None:
    assert issubclass(TimedTrainValEngine, DefaultLayoutTrainValEngine)
    assert issubclass(TimedTrainValEngine, StepTimingMixin)
    assert issubclass(TimedTrainOnlyEngine, DefaultLayoutTrainOnlyEngine)
    assert issubclass(TimedTrainOnlyEngine, StepTimingMixin)


def _timed_fit_engine(root, *, recipe):
    layout = layout_from_root(root, name="proj_timed", backend="tensorboard")
    return TimedTrainValEngine(
        purpose=EnginePurpose.FIT,
        layout=layout,
        fit_recipe=recipe,
        experiment=LinearBinaryExperiment(),
        force=IdentityOverwritePolicy.OFF,
    )


def test_plain_engine_has_no_callbacks_and_timed_needs_identity(tmp_path: Path) -> None:
    root = scaffold_project(tmp_path, name="proj_timed", backend="tensorboard")
    recipe = write_recipe(
        root,
        relative_path="run_recipes/timed.json",
        payload=cpu_fit_payload(name="timed", run_group=[], seed=1),
    )
    plain = DefaultLayoutTrainValEngine(
        purpose=EnginePurpose.FIT,
        layout=layout_from_root(root, name="proj_timed", backend="tensorboard"),
        fit_recipe=recipe,
        experiment=LinearBinaryExperiment(),
        force=IdentityOverwritePolicy.OFF,
    )
    assert plain.get_callbacks() == ()
    timed = _timed_fit_engine(root, recipe=recipe)
    # The probe needs the claimed artifacts directory; get_callbacks before the claim errors.
    with pytest.raises(RuntimeError, match="claim"):
        timed.get_callbacks()
