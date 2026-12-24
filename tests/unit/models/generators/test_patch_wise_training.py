"""Patch blending refuses a mode name it does not implement."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr.models.generators.patch_wise_training import (  # noqa: E402
    PatchConfig,
    PatchExtractor,
)


def test_unknown_blend_mode_raises_instead_of_blending_linearly():
    extractor = PatchExtractor(PatchConfig())
    with pytest.raises(ValueError, match="Unknown blend mode"):
        extractor._create_blend_weights((8, 8), "hann")
    for mode in ("gaussian", "cosine", "linear"):
        assert extractor._create_blend_weights((8, 8), mode).shape == (8, 8)


def test_the_unreached_memory_efficient_trainer_is_gone():
    from spectramr.models.generators import patch_wise_training as pwt

    assert not hasattr(pwt, "MemoryEfficientTrainer")
    assert not hasattr(pwt, "create_memory_efficient_trainer")
