"""Lift the misplaced ``model_kwargs`` of a run snapshot to their owners (Article 8.3).

Authored YAML never comes through here: it is refused by ``refuse_misplaced_model_kwargs``.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.child_node import backbone_scope
from spectramr.infrastructure.builders.model_kwarg_child_lift import (
    complete_child_types,
    lift_scoped_key,
)
from spectramr.infrastructure.builders.model_kwarg_relocation_table import record_for
from spectramr.infrastructure.builders.model_kwarg_relocations import KwargClass, judge_model_kwargs

logger = logging.getLogger(__name__)

__all__ = ["relocate_snapshot_model_kwargs"]


def _get(obj: Any, path: str) -> Any:
    for part in path.split("."):
        obj = obj.get(part) if isinstance(obj, Mapping) else getattr(obj, part, None)
    return obj


def _set(tree: dict[str, Any], path: str, key: str, value: Any) -> None:
    *parents, leaf = path.split(".")
    for part in parents:
        tree = tree.setdefault(part, {})
    if leaf in tree and tree[leaf] == value:  # the home already says it: nothing to lift
        return
    if leaf in tree:
        raise ValueError(
            f"model.model_kwargs.{key} and {path} both declare it; the run is ambiguous."
        )
    tree[leaf] = value


def relocate_snapshot_model_kwargs(
    declared: dict[str, Any], settings: Any, path: Any
) -> dict[str, Any]:
    """Lift the misplaced keys of a run snapshot's ``_declared`` block to their owners.

    ``settings`` is ``declared`` validated as it stands; ``declared`` itself is returned
    when nothing is misplaced.

    An SSOT copy is dropped when it equals its owner and raises otherwise; a moved key is
    lifted to its home with a warning; a renamed key, under its own model_type only, is
    lifted to its new name, and raises when the new name is also declared with another value.
    A key the constructor does not declare, with no relocation, is dropped with a warning:
    the run that wrote the snapshot built without it. Authored YAML never comes through
    here: it is refused.

    A child key is written to every target node; a node left without a type takes the
    constructor's default node's type.

    Raises:
        ValueError: On a differing SSOT copy, a moved key whose home is also declared, a child
            target declared with another value, or a misplaced key the table does not record.
    """
    from spectramr.infrastructure.builders.discriminator_kwarg_judge import (
        DISC_PREFIX,
        lift_discriminator_kwargs,
    )
    from spectramr.models.constructor_schema import model_constructor_schema
    from spectramr.models.registry import get_model_class

    judged = {k: j for k, j in judge_model_kwargs(settings).items() if j.misplaced}
    declared = lift_discriminator_kwargs(
        declared,
        settings,
        {k: j.message for k, j in judged.items() if k.startswith(DISC_PREFIX)},
        path,
    )
    judged = {k: j for k, j in judged.items() if not k.startswith(DISC_PREFIX)}
    if not judged:
        return declared
    out = copy.deepcopy(declared)
    kept = out["model"]["model_kwargs"]
    model_type = str(settings.model.model_type)
    lifted, dropped = [], []
    touched: set[str] = set()
    schema = model_constructor_schema(model_type)
    top = {"in_channels": settings.model.in_channels, "out_channels": settings.model.out_channels}
    # A dotted key is a child node's own defect, never a legacy spelling.
    backbone = backbone_scope(kept)
    recs = {
        k: None if "." in k else record_for(k, kept.get(k), schema, model_type, backbone)
        for k in judged
    }
    # A scalar legacy slot value is lifted first: its key is the node the other keys join.
    for key in sorted(judged, key=lambda k: not (recs[k] and recs[k].when)):
        rec, judgement = recs[key], judged[key]
        if rec is None and judgement.kind is KwargClass.STRIPPED and "." not in key:
            kept.pop(key)
            dropped.append(f"`{key}` ({judgement.fate.reason})")
            continue
        if rec is None:  # a dotted key is a child node's own defect, not a legacy spelling
            suffix = "" if "." in key else " No relocation is recorded for it."
            raise ValueError(f"{path}: {judgement.message}{suffix}")
        if rec.kind == "unbuilt":
            raise ValueError(f"{path}: {judgement.message}")
        value = kept.pop(key)
        if rec.kind in ("renamed", "child"):
            slots, text = lift_scoped_key(kept, key, value, rec, path=path, top=top)
            touched |= slots
            lifted.append(text)
            continue
        if rec.kind == "ssot-copy":
            owner = _get(settings, rec.canonical)
            if owner != value:
                raise ValueError(
                    f"{path}: model.model_kwargs.{key}={value!r} disagrees with "
                    f"{rec.canonical}={owner!r}; the snapshot cannot say which one the run used."
                )
            continue
        _set(out, rec.canonical, key, value)
        lifted.append(f"`{key}` -> `{rec.canonical}` (moved {rec.since})")
    if touched:
        complete_child_types(kept, touched, get_model_class(model_type), path=path)
    if lifted:
        logger.warning(
            "[config] %s: model_kwargs lifted to their owners or new names: %s",
            path,
            "; ".join(lifted),
        )
    if dropped:
        logger.warning(
            "[config] %s: model_kwargs the %r constructor does not declare are dropped; the "
            "run was built without them, and authored YAML refuses them: %s",
            path,
            model_type,
            "; ".join(dropped),
        )
    return out
