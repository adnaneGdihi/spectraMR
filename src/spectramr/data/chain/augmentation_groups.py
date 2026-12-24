"""``data.augmentation.transforms``: the declared OneOf groups folded into a built augmentation list."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from spectramr.config.schemas.augmentation import OneOfGroupSchema


def fold_one_of_groups(
    transforms: Sequence[Any], groups: Mapping[str, OneOfGroupSchema], stock: Any
) -> list[Any]:
    """``transforms`` with each group's members replaced by one ``OneOf`` at the first member's slot.

    Raises:
        ValueError: A member was enabled but not built (skipped on complex data).
    """
    built = {type(t).__name__: t for t in transforms}
    out = list(transforms)
    for name, group in groups.items():
        missing = sorted(set(group.members) - set(built))
        if missing:
            raise ValueError(
                f"augmentation.transforms.{name}: {missing} was not built for this arm "
                "(skipped for complex data); remove it from the group."
            )
        members = {built[m]: w for m, w in group.members.items()}
        slot = min(out.index(t) for t in members)
        out = [t for t in out if t not in members]
        out.insert(slot, stock.OneOf(members))
    return out


__all__ = ["fold_one_of_groups"]
