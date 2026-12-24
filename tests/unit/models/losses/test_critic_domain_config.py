"""The critic's name and loss domain are read straight off the declared config fields."""

from types import SimpleNamespace

import pytest

from spectramr.models.losses.critic_domain_config import (
    critic_accepts_complex,
    critic_component_name,
    loss_output_domain,
)


def _cfg(component=None, domain=None):
    model = SimpleNamespace(discriminator_component=component)
    losses = SimpleNamespace(policy=SimpleNamespace(output_domain=domain))
    return SimpleNamespace(model=model, losses=losses)


def test_name_is_none_without_a_critic_and_the_string_with_one() -> None:
    assert critic_component_name(_cfg()) is None
    assert critic_component_name(_cfg(SimpleNamespace(name=""))) is None
    assert critic_component_name(_cfg(SimpleNamespace(name="patchgan"))) == "patchgan"
    assert critic_accepts_complex(_cfg()) is False


def test_a_missing_field_raises_instead_of_reporting_no_critic() -> None:
    with pytest.raises(AttributeError):
        critic_component_name(SimpleNamespace(model=SimpleNamespace()))


def test_loss_output_domain_is_stringified_or_none() -> None:
    assert loss_output_domain(_cfg(domain="kspace")) == "kspace"
    assert loss_output_domain(_cfg()) is None
