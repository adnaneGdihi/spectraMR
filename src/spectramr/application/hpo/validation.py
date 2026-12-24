"""Load-time validation of an HPO search space against the 1.0 schema and the arm's strategy.

Three refusals, each reusing an existing owner instead of a second table:

* a path the 1.0 schema does not have raises (walks ``TrainingSettings``; ``RENAMES`` canonicalises);
* a path the arm's strategy never reads raises (the ``hpo_strategy_spaces`` table, else the arm
  must already declare the key, else a typed ``training.<block>`` owned by another strategy);
* a bound outside a field's validator raises (every bound is written into the base config and
  re-validated by ``TrainingSettings.settings_from_dict``).
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from types import NoneType
from typing import Annotated, Any, get_args, get_origin

from pydantic import BaseModel

from spectramr.application.hpo.strategy_spaces import KNOBS_BY_PATH, inactive_reason
from spectramr.config.schemas.renames import canonical_override_path
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.hpo.dotted_override import apply_dotted_override, has_dotted_path

_SCHEDULER_PATHS = {"optimization.lr_scheduler_strategy", "optimization.warmup_steps"}


class HPOSearchSpaceError(ValueError):
    """A search space that cannot be searched on this arm."""


def _unwrap(ann: Any, models: list[type], open_: list[bool]) -> None:
    origin = get_origin(ann)
    if ann is Any or ann is dict or origin is dict:
        open_.append(True)
    elif isinstance(ann, type) and issubclass(ann, BaseModel):
        models.append(ann)
    elif origin is Annotated:
        _unwrap(get_args(ann)[0], models, open_)
    else:
        for arg in get_args(ann):
            if arg is not NoneType:
                _unwrap(arg, models, open_)


def classify_path(path: str) -> str:
    """``field`` (a declared schema field), ``open`` (inside a free-form container) or ``missing``."""
    head = re.sub(r"\[[^\]]*\]", "", canonical_override_path(path))
    tokens = head.split(".")
    models: list[type] = [TrainingSettings]
    for i, tok in enumerate(tokens):
        nxt: list[type] = []
        open_: list[bool] = []
        found = False
        for m in models:
            info = m.model_fields.get(tok)
            if info is not None:
                found = True
                _unwrap(info.annotation, nxt, open_)
            elif m.model_config.get("extra") == "allow":
                found = True
                open_.append(True)
        if not found:
            return "missing"
        if i == len(tokens) - 1:
            return "field"
        if not nxt:
            return "open" if open_ else "missing"
        models = nxt
    return "field"


def _bounds(dist: Any) -> list[Any]:
    if dist.kind == "categorical":
        return list(dist.choices)
    cast = int if dist.kind.startswith("int") else float
    return [cast(dist.low), cast(dist.high)]


def _check_value(base_cfg: dict, path: str, value: Any) -> None:
    cfg = copy.deepcopy(base_cfg)
    apply_dotted_override(cfg, path, value)
    try:
        settings = TrainingSettings.settings_from_dict(cfg)
        if canonical_override_path(path) in _SCHEDULER_PATHS:
            from spectramr.infrastructure.training.scheduler_resolution import (
                resolve_scheduler_spec,
            )

            resolve_scheduler_spec(settings.optimization, settings.training.max_iterations)
    except Exception as exc:  # pydantic ValidationError, ValueError and ConfigurationError alike
        first = str(exc).strip().splitlines()
        raise HPOSearchSpaceError(
            f"search path {path!r} cannot take {value!r}: {' '.join(first[:3])[:300]}. Change the range or choices so every value is accepted."
        ) from exc


def validate_search_space(
    space: Mapping[str, Any], base_cfg: dict, settings: Any, strategy_cls: type
) -> None:
    """Raise ``HPOSearchSpaceError`` unless every path exists, is read, and holds its bounds.

    ``space`` maps a dotted path to anything carrying ``kind``, ``low``, ``high`` and ``choices``.
    """
    from spectramr.infrastructure.training.strategies.strategy_settings import STRATEGY_BLOCKS

    for path, dist in space.items():
        canonical = canonical_override_path(path)
        kind = classify_path(path)
        if kind == "missing":
            raise HPOSearchSpaceError(
                f"search path {path!r} is not in the 1.0 schema. Use an existing dotted path (a legacy spelling is folded through RENAMES)."
            )
        knob = KNOBS_BY_PATH.get(canonical)
        parts = canonical.split(".")
        if knob is not None:
            reason = inactive_reason(knob, settings, strategy_cls)
            if reason:
                raise HPOSearchSpaceError(
                    f"search path {path!r} is never read on this arm: {reason}. Remove it from `parameters`, or change the arm so the knob is read and run again."
                )
        elif len(parts) > 2 and parts[0] == "training" and parts[1] in STRATEGY_BLOCKS:
            if getattr(strategy_cls, "settings_block", None) != parts[1]:
                raise HPOSearchSpaceError(
                    f"search path {path!r} is read only by the strategy whose settings_block "
                    f"is {parts[1]!r}; this arm resolves to {strategy_cls.__name__}. Remove the path, or point `base` at an arm that uses that strategy."
                )
        elif not has_dotted_path(base_cfg, path):
            raise HPOSearchSpaceError(
                f"search path {path!r} is not in the audited knob table and the base arm does "
                "not declare it, so no read can be shown. Declare the key in the base arm (with its current value) first."
            )
        for value in _bounds(dist):
            _check_value(base_cfg, path, value)


def validate_sampled_config(cfg: Mapping[str, Any]) -> None:
    """Revalidate one trial's whole config in-process; a joint sample can fail where each bound passed.

    Host-side, once per trial, one pydantic validation.
    """
    try:
        TrainingSettings.settings_from_dict(dict(cfg))
    except Exception as exc:  # pydantic ValidationError, ValueError and ConfigurationError alike
        first = " ".join(str(exc).strip().splitlines()[:3])[:300]
        raise HPOSearchSpaceError(f"the sampled trial config is invalid: {first}") from exc
