"""Resolver-level plants of the C4 sampling rule: an undeclared or unread mask family.

The undeclared family is the default route the law admits; the plan reports it as
unverified (``declared_mask_family_is_built``). A family declared on a kwarg the
resolver does not read is a silent default in the resolver, held here as a strict xfail;
the generator refuses ``model_kwargs.mask_type`` before the resolver runs.
"""

from __future__ import annotations

import pytest

from spectramr.models.diffusion import kspace_process as kp


def test_an_undeclared_family_builds_only_the_block_default() -> None:
    """Undeclared on every surface, the schema default builds; declared on one, it does."""
    from spectramr.config.schemas.acceleration import AccelerationConfigSchema

    bare = AccelerationConfigSchema()
    default = kp.SamplingSurfaces.read(bare, {}).of("mask_type")[2]
    assert kp.resolve_undersampling_kwargs(bare, {})["mask_type"] == default
    for declared in ("random", "radial"):
        built = kp.resolve_undersampling_kwargs(bare, {"acceleration_type": declared})
        assert built["mask_type"] == declared != default


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Counterexample at the resolver: model_kwargs.mask_type is no surface it reads, so "
        "called directly it builds the block's variable_density. The generator refuses the "
        "key (_BRANCH_OWNED_KNOBS, 431e2967d0), so no arm reaches this; the resolver itself "
        "still ignores it. model_kwarg_acceptance is its natural owner."
    ),
)
def test_a_mask_family_on_an_unread_kwarg_is_not_silently_defaulted() -> None:
    from spectramr.config.schemas.acceleration import AccelerationConfigSchema

    try:
        built = kp.resolve_undersampling_kwargs(AccelerationConfigSchema(), {"mask_type": "radial"})
    except ValueError:
        return
    assert built["mask_type"] == "radial"
