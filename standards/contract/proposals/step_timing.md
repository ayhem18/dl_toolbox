# Step timing (incubating in a project)

Draft lives in `kaggle_comps/CreditCardFraud/ccf_tabformer/documentation/step_timing.md`. Use case there: a 3–5 epoch timed test run. It moves here only after its acceptance tests pass in that project.

Toolbox part already in code: `RunOccupancy.get_callbacks()` (default `()`, inherited by every engine) → `fit(extra_callbacks=...)` in `runs/train_val_run/train_val_fit.py` and `runs/train_only_run/train_only_fit.py`. Extra callbacks are placed before the toolbox's own. `Checkpoint` and `EarlyStopping` are rejected (`runs/common/run_trainer.py::parse_extra_callbacks`).
