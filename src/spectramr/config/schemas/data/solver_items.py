"""``data.solver_items``: what is scored of the items ``dataset_type: solver_items`` serves."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["SolverItemsConfigSchema"]


class SolverItemsConfigSchema(BaseModel):
    """Which references of an item grade the method, and up to what.

    The items state the rest themselves: their arrays, axes and units (``solver_items_record``).
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    score: list[str] = Field(
        default_factory=list,
        description="The references of the items to score, by name. The first is the primary one: "
        "its metrics are also reported without its name (val_mae beside val_md_mae).",
    )
    up_to: dict[str, Literal["constant", "scale"]] = Field(
        default_factory=dict,
        description="What the data do not determine of a scored map. constant: the mean over the "
        "scored voxels is removed from both sides (a susceptibility). scale: the output is first "
        "multiplied by the factor that fits it to the reference (a gridded image); the factor is "
        "reported as val_<name>_scale.",
    )

    @model_validator(mode="after")
    def validate_names(self) -> SolverItemsConfigSchema:
        if len(set(self.score)) != len(self.score):
            raise ValueError(f"solver_items.score repeats a name: {self.score}.")
        if unscored := sorted(set(self.up_to) - set(self.score)):
            raise ValueError(
                f"solver_items.up_to names {unscored}, which solver_items.score lacks."
            )
        return self
