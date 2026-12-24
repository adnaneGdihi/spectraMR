"""The critic-diagnostic decision table: which loss families define accuracy, and the reductions."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr.models.losses import gan_loss_library as lib  # noqa: E402
from spectramr.models.losses.critic_diagnostics import (  # noqa: E402
    CRITIC_DECISION_THRESHOLDS,
    critic_accuracy,
    critic_decision_threshold,
    critic_diagnostic_columns,
)

FAMILIES = sorted(CRITIC_DECISION_THRESHOLDS, key=lambda cls: cls.__name__)


def _composite(adv: lib.AdversarialLossStrategy, lambda_gp: float) -> lib.CompositeGANLoss:
    return lib.CompositeGANLoss(
        adv_strategy=adv,
        perceptual_loss=None,
        lambda_l1=0.0,
        lambda_perceptual=0.0,
        lambda_adv=1.0,
        lambda_feat_match=0.0,
        lambda_gp=lambda_gp,
    )


@pytest.mark.parametrize("family", FAMILIES, ids=lambda cls: cls.__name__)
def test_accuracy_is_undefined_exactly_where_the_critic_loss_is_shift_invariant(family) -> None:
    """The table's rule, checked against each family's own discriminator loss."""
    torch.manual_seed(0)
    real, fake = torch.randn(4, 1, 3, 3), torch.randn(4, 1, 3, 3)
    loss = family()
    before = sum(loss.compute_discriminator_loss(real, fake))
    after = sum(loss.compute_discriminator_loss(real + 0.7, fake + 0.7))
    shift_invariant = torch.allclose(before, after, atol=1e-6)
    assert (CRITIC_DECISION_THRESHOLDS[family] is None) == shift_invariant


def test_every_real_fake_family_in_the_package_has_a_row() -> None:
    """Every subclass anywhere under ``models.losses``, so a new family cannot raise at init."""
    import importlib
    import pkgutil

    import spectramr.models.losses as pkg

    for module in pkgutil.walk_packages(pkg.__path__, f"{pkg.__name__}."):
        importlib.import_module(module.name)

    def subclasses(cls):
        return {s for direct in cls.__subclasses__() for s in {direct, *subclasses(direct)}}

    families = {
        c for c in subclasses(lib.AdversarialLossStrategy) if "<locals>" not in c.__qualname__
    }
    assert families == set(CRITIC_DECISION_THRESHOLDS)


def test_an_undeclared_family_raises() -> None:
    class _NewFamily(lib.StandardGANLoss):
        pass

    with pytest.raises(TypeError, match="CRITIC_DECISION_THRESHOLDS"):
        critic_decision_threshold(_composite(_NewFamily(), 0.0))


def test_columns_follow_the_family_and_the_penalty() -> None:
    assert critic_diagnostic_columns(_composite(lib.StandardGANLoss(), 0.0)) == ("d_acc",)
    assert critic_diagnostic_columns(_composite(lib.LSGANLoss(), 10.0)) == ("d_acc", "gp_norm")
    assert critic_diagnostic_columns(_composite(lib.WGANLoss(), 10.0)) == ("gp_norm",)
    assert critic_diagnostic_columns(_composite(lib.RALSGANLoss(), 0.0)) == ()
    # Not a library module (absent, or a stand-in): nothing to measure.
    assert critic_diagnostic_columns(None) == ()
    assert critic_diagnostic_columns(object()) == ()


def test_a_constant_critic_scores_half_and_a_perfect_one_scores_one() -> None:
    big = torch.full((2, 1, 4, 4), 50.0)
    assert critic_accuracy(big, big, 0.0).item() == 0.5
    assert critic_accuracy(-big, -big, 0.0).item() == 0.5
    assert critic_accuracy(big, -big, 0.0).item() == 1.0
    # LSGAN threshold: 0.6 says real, 0.4 says fake.
    assert critic_accuracy(torch.full((3,), 0.6), torch.full((3,), 0.4), 0.5).item() == 1.0


def test_a_multiscale_critic_pools_every_scale_and_a_complex_one_is_skipped() -> None:
    real = [torch.ones(2, 1, 4, 4), -torch.ones(2, 1, 2, 2)]  # 32 right, 8 wrong
    fake = [-torch.ones(2, 1, 4, 4), -torch.ones(2, 1, 2, 2)]  # all right
    assert critic_accuracy(real, fake, 0.0).item() == pytest.approx(0.5 * (32 / 40 + 1.0))
    z = torch.ones(2, dtype=torch.complex64)
    assert critic_accuracy(z, z, 0.0) is None
