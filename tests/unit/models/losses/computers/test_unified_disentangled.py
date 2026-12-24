"""Every component the disentangled computer stacks resolves through the shared weight table.

The computer used to translate component names into ``lambda_*`` field names and read them
with ``getattr``, falling back to 1.0, so a stale field trained the term at a weight nobody
chose. Weights now come from ``build_loss_weight_table``/``resolve_loss_weight``, which raise
on a name declared nowhere; these tests pin that every component the computer can produce
has a schema field to default from, so an undeclared term resolves rather than crashing.
"""

from __future__ import annotations

import pytest

from spectramr.config.schemas.loss import ReconstructionLossesConfig
from spectramr.models.losses.computers.unified_disentangled import (
    _LEGACY_STRUCTURAL,
    _WEIGHT_NAMES,
)
from spectramr.models.losses.weights import (
    build_loss_weight_table,
    canonical_loss_name,
    resolve_loss_weight,
)

#: Keys the computer stacks besides the declared reconstruction loss (``tv_bias_field``
#: is gated on a table declaration and so never resolves undeclared).
_STACKED = {
    "recon_b",
    "recon_ba",
    "style_consistency",
    "bloch_regression",
    "patch_nce",
    "kl",
    *_LEGACY_STRUCTURAL,
}


class TestMappingTargetsAreRealSchemaFields:
    def test_every_stacked_component_resolves_undeclared(self):
        """A name with no schema field raises in the resolver: it must not be stacked."""
        empty = build_loss_weight_table(None)
        for key in sorted(_STACKED):
            resolve_loss_weight(empty, _WEIGHT_NAMES.get(key, key), iteration=0)

    def test_content_consistency_and_perceptual_stay_distinct(self):
        """#421 split an overloaded key; ``content`` is a registry alias of ``perceptual``."""
        assert canonical_loss_name("content_consistency") == "content_consistency"
        assert canonical_loss_name("content_consistency") != canonical_loss_name("perceptual")

    def test_both_components_are_declared_distinct(self):
        from spectramr.models.losses.computers.unified_disentangled import (
            KNOWN_LOSS_COMPONENTS,
        )

        assert "content_consistency" in KNOWN_LOSS_COMPONENTS
        assert "perceptual" in KNOWN_LOSS_COMPONENTS


def _weighted_computer(**latent):
    """The computer with only the config sections ``_get_loss_weight`` searches."""
    from types import SimpleNamespace

    import torch.nn as nn

    from spectramr.config.schemas.loss import LatentLossesConfig
    from spectramr.models.losses.computers.unified_disentangled import (
        UnifiedDisentangledLossComputer,
    )

    comp = UnifiedDisentangledLossComputer.__new__(UnifiedDisentangledLossComputer)
    nn.Module.__init__(comp)
    comp.config = SimpleNamespace(
        losses=SimpleNamespace(
            reconstruction=ReconstructionLossesConfig(), latent=LatentLossesConfig(**latent)
        )
    )
    return comp


def test_patch_nce_trains_at_the_declared_weight() -> None:
    """The term was always on at a weight no config could change: the field did not exist."""
    assert _weighted_computer(lambda_patch_nce=0.25)._get_loss_weight("cut_patch_nce", iteration=0) == 0.25
    assert _weighted_computer(lambda_patch_nce=0.0)._get_loss_weight("cut_patch_nce", iteration=0) == 0.0


def test_patch_nce_default_keeps_the_weight_every_earlier_arm_trained_at() -> None:
    assert _weighted_computer()._get_loss_weight("cut_patch_nce", iteration=0) == 1.0


def _recon_computer(loss_type: str):
    """The computer with only what _compute_recon_losses reads (#2016)."""
    from types import SimpleNamespace

    import torch.nn as nn

    from spectramr.models.losses.computers.unified_disentangled import (
        UnifiedDisentangledLossComputer,
    )

    comp = UnifiedDisentangledLossComputer.__new__(UnifiedDisentangledLossComputer)
    nn.Module.__init__(comp)
    comp.losses = {"l2": nn.MSELoss()}
    comp.config = SimpleNamespace(
        losses=SimpleNamespace(reconstruction=SimpleNamespace(loss_type=loss_type))
    )
    return comp


def test_recon_trains_the_declared_loss() -> None:
    import torch

    pred, target = torch.full((1, 1, 2, 2), 2.0), torch.zeros(1, 1, 2, 2)
    out = _recon_computer("l2")._compute_recon_losses(pred, target)
    assert torch.isclose(out["recon_a"], torch.tensor(4.0))  # mse; the old L1 gave 2.0


def test_an_unbuilt_loss_type_is_refused_at_construction() -> None:
    """Fail where audit and smoke see it, not at the first training step (#2016)."""
    from types import SimpleNamespace

    import torch.nn as nn

    from spectramr.models.losses.computers.unified_disentangled import (
        UnifiedDisentangledLossComputer,
    )

    cfg = SimpleNamespace(losses=SimpleNamespace(reconstruction=SimpleNamespace(loss_type="l1")))
    with pytest.raises(ValueError, match="not among the built losses"):
        UnifiedDisentangledLossComputer(cfg, losses={"l2": nn.MSELoss()})


def test_recon_refuses_a_loss_type_that_was_not_built() -> None:
    """The old path built a bare nn.L1Loss weighted 10.0 that no YAML declared (#2016)."""
    import torch

    with pytest.raises(ValueError, match="not among the built losses"):
        _recon_computer("l1")._compute_recon_losses(torch.ones(1), torch.zeros(1))


@pytest.mark.parametrize("declared", ["l2", "L2"])
def test_latent_and_bloch_terms_use_the_built_l2_under_either_spelling(declared: str) -> None:
    """Renaming a declared ``mse`` to ``l2`` must not swap the built module for a bare MSE."""
    import torch.nn as nn

    built = nn.MSELoss(reduction="sum")  # distinguishable from the plain fallback
    comp = _recon_computer("l2")
    comp.losses = {declared: built}
    assert comp._built_l2() is built
