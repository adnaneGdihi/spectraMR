"""``data.groups``: the axes that define a sample's group (SPEC-LIFECYCLE-001 D12).

The default declares no axis, so nothing is resolved, nothing raises and no batch carries a
``group_index``. A declared axis is read from the record (``data/splits/group_labels.AXIS_SOURCES``),
else from ``constants``, else the build raises. :func:`coerce_group_label` is the one rule for
what a label may be; the loader applies the same function to record values.
"""

import math
from typing import Any

from pydantic import BaseModel, Field, model_validator

from spectramr.config.schemas.data.loader import _DATA_SUBBLOCK
from spectramr.config.schemas.enums import GroupAxis

__all__ = ["DataGroupsConfigSchema", "coerce_group_label", "group_balanced_is_backed"]


def coerce_group_label(axis: GroupAxis, value: Any) -> float | str:
    """``value`` as a label on ``axis``: a positive finite tesla float for ``field``, else a string.

    Raises ``ValueError`` naming the axis. ``bool`` is refused (it is an ``int``), as is an
    empty string, so a blank manifest cell never becomes a group of its own.
    """
    if axis is GroupAxis.FIELD:
        if isinstance(value, bool) or not isinstance(value, int | float | str):
            raise ValueError(f"axis 'field' needs a number in tesla, got {value!r}")
        try:
            tesla = float(value)
        except ValueError:
            raise ValueError(f"axis 'field' needs a number in tesla, got {value!r}") from None
        if not math.isfinite(tesla) or tesla <= 0:
            raise ValueError(f"axis 'field' needs a positive finite tesla value, got {value!r}")
        return tesla
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"axis {axis.value!r} needs a non-empty string, got {value!r}")
    return value


class DataGroupsConfigSchema(BaseModel):
    """Which group axes every record must resolve, and run-level values for absent ones."""

    model_config = _DATA_SUBBLOCK

    required_axes: list[GroupAxis] = Field(
        default_factory=list,
        description=(
            "Axes of the group tuple (field, vendor, site, contrast, pathology, anatomy). "
            "Each record must resolve every listed axis from its own keys or from "
            "`constants`, or the loader build raises. Non-empty adds a 0-dim int64 "
            "`group_index` to every sample and stamps the vocabulary in provenance. "
            "Empty (the default) changes nothing."
        ),
    )
    constants: dict[GroupAxis, Any] = Field(
        default_factory=dict,
        description=(
            "Run-level value per axis, used when a record has no key for it (a record "
            "key wins). Pathology has no record-level source, so requiring it needs a "
            "constant. Every key must also be listed in `required_axes`."
        ),
    )

    @model_validator(mode="after")
    def _axes_are_unique_and_constants_are_read(self) -> "DataGroupsConfigSchema":
        if len(set(self.required_axes)) != len(self.required_axes):
            axes = [a.value for a in self.required_axes]
            raise ValueError(f"data.groups.required_axes repeats an axis: {axes}")
        unread = sorted(a.value for a in self.constants if a not in self.required_axes)
        if unread:
            raise ValueError(
                f"data.groups.constants sets {unread}, which required_axes does not list; "
                "a constant is read only for a required axis"
            )
        for axis, value in self.constants.items():
            coerce_group_label(axis, value)
        return self


def group_balanced_is_backed(data: Any) -> None:
    """``data.sampling.group_balanced`` needs group labels and an unchanged training index space.

    Raises ``ValueError`` when no axis is required (one group: nothing to balance) or when
    ``data.meta_learning`` re-indexes the training set into tasks the weights do not describe.
    """
    if not data.sampling.group_balanced:
        return
    if not data.groups.required_axes:
        raise ValueError(
            "data.sampling.group_balanced: true needs a non-empty data.groups.required_axes; "
            "with no axis every item is in one group and the knob would do nothing"
        )
    if data.meta_learning.enabled:
        raise ValueError(
            "data.sampling.group_balanced cannot be combined with data.meta_learning.enabled: "
            "the meta-learning wrapper draws tasks, not the tagged items the weights index"
        )
