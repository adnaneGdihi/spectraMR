"""One signal-domain vocabulary, and a gate that keeps it that way.

The vocabulary lived as bare strings in four places that had drifted apart:

* ``domain/workflows/profiles.py`` — knew ``spectrum``, not ``latent``
* ``config/schemas/loss.py`` — hardcoded the opposite pair
* ``data/axis_exposure.py`` — knew only three
* ``models/capabilities.Domain`` — knew all seven

The practical cost: ``mri_spectroscopy`` is a **LIVE** regime whose only signal
domain is ``spectrum``, and the loss layer had no way to name it. These tests
pin every consumer to :class:`SignalDomain` so that cannot recur.
"""

from __future__ import annotations

import pytest

from spectramr.config.schemas.enums import SignalDomain


def _values() -> set[str]:
    return {d.value for d in SignalDomain}


class TestEveryConsumerDrawsFromTheEnum:
    def test_workflow_profiles(self) -> None:
        from spectramr.domain.workflows.profiles import WORKFLOW_PROFILES

        used = {d for p in WORKFLOW_PROFILES.values() for d in p.signal_domains}
        unknown = sorted(used - _values())
        assert not unknown, (
            f"WorkflowProfile.signal_domains names {unknown}, which SignalDomain "
            "does not define. Add the member or fix the profile."
        )

    def test_dataset_signal_domains(self) -> None:
        from spectramr.data.dataset_type_domains import DATASET_TYPE_SIGNAL_DOMAINS

        used = {d for s in DATASET_TYPE_SIGNAL_DOMAINS.values() for d in s}
        unknown = sorted(used - _values())
        assert not unknown, f"axis_exposure names {unknown}, absent from SignalDomain"

    def test_model_capabilities_domain(self) -> None:
        """``capabilities.Domain`` is the widest of the four and is where these
        members came from, so it must match the enum exactly — not merely be a
        subset. A member here that the enum lacks means the SSOT was seeded from
        a stale copy."""
        import typing

        from spectramr.models.capabilities import Domain

        literal = set(typing.get_args(Domain))
        assert literal == _values(), (
            "models.capabilities.Domain and SignalDomain have diverged.\n"
            f"  only in capabilities: {sorted(literal - _values())}\n"
            f"  only in SignalDomain: {sorted(_values() - literal)}"
        )

    def test_loss_output_domain_accepts_exactly_the_bridgeable_domains(self) -> None:
        """The legal set is the domains a loss list can grade in, drawn from the enum.

        e8072a8191 narrowed it from the whole enum: ``loss_builder`` bridges four
        domains and raises for the rest, so accepting all seven validated arms that
        could not build.
        """
        from spectramr.config.schemas.loss import LOSS_LIST_DOMAINS, LossConfigSchema

        legal = {domain.value for domain in LOSS_LIST_DOMAINS.values()}
        assert legal <= _values()
        for value in sorted(legal):
            LossConfigSchema(policy={"output_domain": value})  # must not raise

        for value in [*sorted(_values() - legal), "not_a_domain"]:
            with pytest.raises(ValueError, match="invalid"):
                LossConfigSchema(policy={"output_domain": value})


class TestRepresentationsAreNotAcquiredSignals:
    """``latent`` / ``pde_grid`` / ``mesh`` are representations, so a model or
    loss may operate in them while no imaging regime lists them. The asymmetry is
    deliberate — this pins it so a future edit does not "fix" it by adding them
    to a profile."""

    def test_no_profile_claims_a_representation_domain(self) -> None:
        from spectramr.domain.workflows.profiles import WORKFLOW_PROFILES

        representations = {
            SignalDomain.LATENT.value,
            SignalDomain.PDE_GRID.value,
            SignalDomain.MESH.value,
        }
        for regime, profile in WORKFLOW_PROFILES.items():
            overlap = sorted(set(profile.signal_domains) & representations)
            assert not overlap, (
                f"{regime.value} lists {overlap} as a signal domain, but those are "
                "representations, not acquired signals. A regime declares what the "
                "scanner produces."
            )

    def test_spectroscopy_names_a_domain_the_loss_layer_cannot_bridge_yet(self) -> None:
        """The enum can name ``spectrum``; a loss list for it needs its own bridge first."""
        from spectramr.config.schemas.enums import Regime
        from spectramr.config.schemas.loss import LossConfigSchema
        from spectramr.domain.workflows.profiles import WORKFLOW_PROFILES

        profile = WORKFLOW_PROFILES[Regime.SPECTROSCOPIC]
        assert profile.signal_domains == {SignalDomain.SPECTRUM.value}
        with pytest.raises(ValueError, match="invalid"):
            LossConfigSchema(policy={"output_domain": SignalDomain.SPECTRUM.value})
