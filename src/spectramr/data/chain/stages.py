"""The slots of the transform chain, and one row of the table that fills them.

:class:`StagePlacement` lists the slots in chain order. A built-in step (a row of the
table in :mod:`~spectramr.data.chain.chain_plan`) and a registered transform
(``@register_transform(..., placement=...)``) both name the slot they occupy, so the
order of a chain is a property of the table rather than of the position of an append.
This module imports nothing from the package, so the registry can depend on it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final

__all__ = [
    "ROLES",
    "StagePlacement",
    "TransformStage",
    "placement_index",
    "resolve_placement",
]

#: The chains the table builds.
ROLES: Final[tuple[str, ...]] = ("train", "val")


class StagePlacement(StrEnum):
    """The ordered slots of a chain; declaration order is chain order."""

    METADATA = "metadata"
    HEAD_AUGMENTATION = "head_augmentation"
    COIL_COMPRESS = "coil_compress"
    COIL_SELECT = "coil_select"
    COIL_WHITEN = "coil_whiten"
    GEOMETRY = "geometry"
    COIL_LAYOUT = "coil_layout"
    AUGMENTATION = "augmentation"
    PHYSICS_SYNC = "physics_sync"
    MASK = "mask"
    COIL_COMBINE_AFTER_MASK = "coil_combine_after_mask"
    MEASUREMENT_CHECK = "measurement_check"
    IMAGE_NORMALIZE = "image_normalize"
    ENCODE = "encode"
    DEBUG = "debug"
    FINAL_GEOMETRY = "final_geometry"
    COORDINATES = "coordinates"
    DECLARED = "declared"
    BRIDGE = "bridge"
    SYNC = "sync"


# A StrEnum compares as its string, so sorting by member would sort alphabetically.
_ORDER: Final[Mapping[StagePlacement, int]] = MappingProxyType(
    {placement: index for index, placement in enumerate(StagePlacement)}
)


def placement_index(placement: StagePlacement) -> int:
    """Position of ``placement`` in the chain."""
    return _ORDER[placement]


def resolve_placement(value: StagePlacement | str, *, owner: str) -> StagePlacement:
    """``value`` as a :class:`StagePlacement`.

    Raises:
        ValueError: ``value`` names no slot; the message lists the valid ones.
    """
    try:
        return StagePlacement(value)
    except ValueError:
        raise ValueError(
            f"{owner} declares placement={value!r}; expected one of "
            f"{[p.value for p in StagePlacement]}."
        ) from None


def _always(config: Any) -> bool:
    return True


@dataclass(frozen=True)
class TransformStage:
    """One built-in step of the chain.

    Attributes:
        name: Unique row name.
        placement: The slot the step fills; rows sharing a slot keep table order.
        step: The function, called ``step(transforms, config, **kwargs)``.
        roles: Chains the row applies to.
        condition: Whether the row runs for a config. Steps that validate even when
            their knob is off keep the default and decide inside.
        role_kwargs: Keyword arguments per role, for a step whose arguments differ
            between the chains.
        mounts: Registered transform names this row mounts itself; a declared entry
            under one of these names is left to the row (which mounts or refuses it).
        takes_state: Whether the step also receives the per-build state as ``state=``.
    """

    name: str
    placement: StagePlacement
    step: Callable[..., None]
    roles: frozenset[str] = frozenset(ROLES)
    condition: Callable[[Any], bool] = _always
    role_kwargs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    mounts: tuple[str, ...] = ()
    takes_state: bool = False

    def __post_init__(self) -> None:
        owner = f"Transform stage {self.name!r}"
        object.__setattr__(self, "placement", resolve_placement(self.placement, owner=owner))
        unknown = (set(self.roles) | set(self.role_kwargs)) - set(ROLES)
        if unknown:
            raise ValueError(f"{owner} names unknown roles {sorted(unknown)}; expected {ROLES}.")
        if not self.roles:
            raise ValueError(f"{owner} applies to no role.")

    def applies(self, role: str, config: Any) -> bool:
        """Whether the row runs in the ``role`` chain for ``config``."""
        return role in self.roles and bool(self.condition(config))

    def build(self, transforms: list, config: Any, role: str, state: Any) -> None:
        """Append this row's transforms for ``role``."""
        kwargs = dict(self.role_kwargs.get(role, {}))
        if self.takes_state:
            kwargs["state"] = state
        self.step(transforms, config, **kwargs)
