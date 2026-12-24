"""Name the network settings a load changes from the run that wrote the checkpoint.

Loading matches parameter names and shapes, so a setting that holds no tensor (a scan
order, an activation, a mask ratio) can differ and every weight still loads. A fine-tune may
change one on purpose, so by default the difference is a warning. Only the ``model`` block is
compared: values other blocks inject into the constructor are not.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from spectramr.infrastructure.builders.generator_contract import SKIP_MODEL_FIELDS
from spectramr.infrastructure.checkpointing.horizon_evidence import recorded_settings
from spectramr.infrastructure.checkpointing.restore import WeightsReport

logger = logging.getLogger(__name__)

#: Fields that shape no network. The channel counts stay out too: the weights' shapes hold them.
_NOT_COMPARED = (SKIP_MODEL_FIELDS - {"model_type", "model_kwargs"}) | {
    "allow_frozen_physics_override"
}
_ABSENT = "not set"


def _flat(value: Any, path: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return {
            k: v for key, item in value.items() for k, v in _flat(item, f"{path}.{key}").items()
        }
    return {path: value}


def check_network_settings(
    report: WeightsReport, model_cfg: Any, *, model_type: str | None = None, refuse: bool = False
) -> None:
    """Name each network setting of ``model_cfg`` that differs from the run that wrote the file.

    Args:
        report: What ``weights`` loaded.
        model_cfg: The ``config.model`` the loaded network was built from.
        model_type: The type actually built, when it is not ``model_cfg.model_type``.
        refuse: Raise instead of warning, for a network that must be the trained one.

    Raises:
        ValueError: ``refuse`` is set and a setting differs.
    """
    found = recorded_settings(report.source, report.meta)
    if found is None:
        logger.info(
            "[checkpoint] no run record ties to %s; its network settings were not compared",
            report.source,
        )
        return
    settings, record = found
    trained, current = settings.get("model") or {}, model_cfg.model_dump(mode="json")
    if model_type is not None:
        current["model_type"] = model_type
    # A field only one side has was added to or removed from the schema since the parent ran.
    fields = (trained.keys() & current.keys()) - _NOT_COMPARED
    old = _flat({k: trained[k] for k in fields}, "model")
    new = _flat({k: current[k] for k in fields}, "model")
    changes = [
        f"{key}: {old.get(key, _ABSENT)!r} -> {new.get(key, _ABSENT)!r}"
        for key in sorted(old.keys() | new.keys())
        if old.get(key, _ABSENT) != new.get(key, _ABSENT)
    ]
    if not changes:
        logger.info("[checkpoint] model settings match the run that wrote %s", report.source)
        return
    message = (
        f"this run changes {len(changes)} network setting(s) of the checkpoint {report.source}, "
        f"and weights load without an error either way: {'; '.join(changes)} "
        f"(trained with: {record})"
    )
    if refuse:
        raise ValueError(message)
    logger.warning("[checkpoint] %s", message)


__all__ = ["check_network_settings"]
