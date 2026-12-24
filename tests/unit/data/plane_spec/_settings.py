"""A minimal ``TrainingSettings`` with dotted-path edits, for the plane-spec tests."""

from __future__ import annotations

from typing import Any

from spectramr.config.settings import TrainingSettings
from tests.unit.config.test_settings import _minimal_config


def make_settings(**edits: Any) -> TrainingSettings:
    """Edits are ``data__loader__num_workers=2`` style (``__`` is the nesting)."""
    cfg = _minimal_config()
    for dotted, value in edits.items():
        *parents, leaf = dotted.split("__")
        node = cfg
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return TrainingSettings(**cfg)
