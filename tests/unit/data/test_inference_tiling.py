"""Per-strategy opt-in audit for sliding-window inference (Phase 2).

``check_grid_tiling_supported`` accepts compatible strategies and rejects incompatible ones with
actionable messages. The tiling wrapper itself is gone: ``spectramr infer`` feeds whole volumes
and refuses ``data.modes.infer.sampler.type: grid`` (``pipelines/infer_director.py``).
"""

from __future__ import annotations

import pytest

from spectramr.data.builders.inference_tiling_audit import (
    check_grid_tiling_supported,
    list_grid_tiling_compatible_strategies,
)


# ── Per-strategy opt-in audit ───────────────────────────────────────────────


def test_audit_no_op_for_non_grid_sampler() -> None:
    """``sampler.type`` other than 'grid' (or None) → audit passes
    regardless of strategy support."""

    class DiffusionLike:
        supports_grid_tiling = False

    # All three of these should be no-ops:
    check_grid_tiling_supported(DiffusionLike, "full")
    check_grid_tiling_supported(DiffusionLike, "uniform")
    check_grid_tiling_supported(DiffusionLike, None)


def test_audit_accepts_strategy_that_opts_in() -> None:
    class FastReconStrategy:
        supports_grid_tiling = True

    check_grid_tiling_supported(FastReconStrategy, "grid")  # no raise


def test_audit_rejects_strategy_that_does_not_opt_in() -> None:
    """The error must NAME the strategy and point at the fix.

    Failing fast at config-load is the CLAUDE.md #9 principle — we
    cannot silently produce wrong outputs by naively tiling a
    diffusion paradigm.
    """

    class LatentDiffusionLike:
        supports_grid_tiling = False

    with pytest.raises(ValueError) as exc_info:
        check_grid_tiling_supported(LatentDiffusionLike, "grid")
    msg = str(exc_info.value)
    assert "LatentDiffusionLike" in msg
    assert "supports_grid_tiling" in msg
    # The error tells the user how to fix it.
    assert "(a)" in msg and "(b)" in msg


def test_audit_uses_strategy_name_override() -> None:
    class LatentDiffusionLike:
        supports_grid_tiling = False

    with pytest.raises(ValueError, match="MyCustomName"):
        check_grid_tiling_supported(
            LatentDiffusionLike, "grid", strategy_name="MyCustomName"
        )


def test_list_grid_tiling_compatible_filters_classes() -> None:
    class A:
        supports_grid_tiling = True
    class B:
        supports_grid_tiling = False
    class C:
        supports_grid_tiling = True

    A.__name__ = "A"
    B.__name__ = "B"
    C.__name__ = "C"

    result = list_grid_tiling_compatible_strategies([A, B, C])
    assert result == ["A", "C"]


# ── Real-strategy compatibility table ───────────────────────────────────────


def test_real_strategies_opt_in_correctly() -> None:
    """Pin which inference strategies opt in to grid tiling — flipping
    these requires a deliberate decision (and an implementation, if
    flipping a False to True)."""
    from spectramr.infrastructure.inference.gan_inference_strategy import (
        GANInferenceStrategy,
    )
    from spectramr.infrastructure.inference.reconstruction_inference_strategy import (
        ReconstructionInferenceStrategy,
    )
    from spectramr.infrastructure.inference.vae_inference_strategy import (
        VAEInferenceStrategy,
    )
    from spectramr.infrastructure.inference.domain_adaptation_inference_strategy import (
        DomainAdaptationInferenceStrategy,
    )
    from spectramr.infrastructure.inference.latent_diffusion_inference_strategy import (
        LatentDiffusionInferenceStrategy,
    )
    from spectramr.infrastructure.inference.cold_diffusion_inference_strategy import (
        ColdDiffusionInferenceStrategy,
    )
    from spectramr.infrastructure.inference.mae_inference_strategy import (
        MAEInferenceStrategy,
    )

    compatible = [
        GANInferenceStrategy,
        ReconstructionInferenceStrategy,
        VAEInferenceStrategy,
        DomainAdaptationInferenceStrategy,
    ]
    incompatible = [
        LatentDiffusionInferenceStrategy,
        ColdDiffusionInferenceStrategy,
        MAEInferenceStrategy,
    ]
    for c in compatible:
        assert c.supports_grid_tiling is True, (
            f"{c.__name__} regressed: supports_grid_tiling should be True"
        )
    for c in incompatible:
        assert c.supports_grid_tiling is False, (
            f"{c.__name__} flipped to True — confirm per-tile inference "
            "is correctly implemented before opting in."
        )
