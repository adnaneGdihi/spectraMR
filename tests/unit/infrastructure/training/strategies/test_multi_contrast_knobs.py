"""``multi_contrast_knobs``: knob resolution of ``MultiContrastContrastiveStrategy``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.infrastructure.training.strategies.multi_contrast_knobs import resolve_mc_knobs


def test_an_absent_block_raises_instead_of_defaulting() -> None:
    config = SimpleNamespace(training=SimpleNamespace(ssl={}))
    with pytest.raises(ValueError, match="requires the nested block"):
        resolve_mc_knobs(config)
