"""Characterization of the BART canonical role order and :func:`canonicalize_bart_array`."""


from spectramr.config.schemas.data.bart import _BART_DIM_ROLES, BART_ROLE_ORDER


def test_the_role_order_lists_each_declarable_role_once():
    assert len(BART_ROLE_ORDER) == len(set(BART_ROLE_ORDER))
    assert set(BART_ROLE_ORDER) == set(_BART_DIM_ROLES)


def test_the_spatial_roles_come_last():
    assert BART_ROLE_ORDER[0] == "coil"
    assert BART_ROLE_ORDER[-4:] == ("readout", "phase", "phase2", "spoke")
