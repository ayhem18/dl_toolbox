"""Single-device batch-size config: enforce a value, or resolve under a budget.

Exactly one field is active; the other holds its sentinel. See
standards/contract/proposals/batch_size_single_device.md.
"""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

_STRICT = ConfigDict(extra="forbid", frozen=True, strict=True)

# Sentinels: the inactive field holds its sentinel.
BATCH_SIZE_RESOLVE = -1  # fixed_batch_size_single_device unset -> resolve by budget
MEMORY_BUDGET_ENFORCED = -1.0  # memory_budget_gb unset -> use the fixed value


class BatchSizeMode:
    ENFORCED = "enforced"
    BUDGET = "budget"


class BatchSizeConfig(BaseModel):
    model_config = _STRICT

    fixed_batch_size_single_device: int
    memory_budget_gb: float

    @field_validator("memory_budget_gb", mode="before")
    @classmethod
    def _int_budget_to_float(cls, value: object) -> object:
        # A JSON budget of 40 is friendlier than 40.0; bool stays rejected by strict.
        if isinstance(value, int) and not isinstance(value, bool):
            return float(value)
        return value

    @model_validator(mode="after")
    def _exactly_one_active(self) -> Self:
        fixed_set = self.fixed_batch_size_single_device != BATCH_SIZE_RESOLVE
        budget_set = self.memory_budget_gb != MEMORY_BUDGET_ENFORCED
        if fixed_set == budget_set:
            raise ValueError(
                "set exactly one of fixed_batch_size_single_device "
                f"(!= {BATCH_SIZE_RESOLVE}) or memory_budget_gb "
                f"(!= {MEMORY_BUDGET_ENFORCED}); got fixed="
                f"{self.fixed_batch_size_single_device}, budget={self.memory_budget_gb}"
            )
        if fixed_set and self.fixed_batch_size_single_device < 1:
            raise ValueError(
                "fixed_batch_size_single_device must be >= 1 when active, got "
                f"{self.fixed_batch_size_single_device}"
            )
        if budget_set and self.memory_budget_gb <= 0.0:
            raise ValueError(
                f"memory_budget_gb must be > 0 when active, got {self.memory_budget_gb}"
            )
        return self

    @property
    def mode(self) -> str:
        if self.fixed_batch_size_single_device != BATCH_SIZE_RESOLVE:
            return BatchSizeMode.ENFORCED
        return BatchSizeMode.BUDGET
