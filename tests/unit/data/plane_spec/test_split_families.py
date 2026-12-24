"""Each split route maps to the function its plane shell calls, so the spec and the shell derive
the same options; every family it names is one the Rust listing declares."""

from __future__ import annotations

from spectramr_io.dataset_option_table import DATASET_OPTIONS

from spectramr.data.plane_spec.bart_options import bart_split
from spectramr.data.plane_spec.ismrmrd_options import FAMILY, ismrmrd_split
from spectramr.data.plane_spec.split_families import SPLIT_FAMILIES


def test_the_ismrmrd_and_bart_routes_map_to_their_shells_split():
    assert SPLIT_FAMILIES["ismrmrd_kspace"] is ismrmrd_split
    assert SPLIT_FAMILIES["bart_kspace"] is bart_split


def test_the_ismrmrd_family_is_declared_by_the_rust_listing():
    assert FAMILY in DATASET_OPTIONS


def test_every_run_seeded_route_is_a_split_route_whose_derivation_takes_the_run_seed():
    import inspect

    from spectramr.data.plane_spec.split_families import RUN_SEEDED

    for route in RUN_SEEDED:
        assert "run_seed" in inspect.signature(SPLIT_FAMILIES[route]).parameters, route
    for route in set(SPLIT_FAMILIES) - set(RUN_SEEDED):
        assert "run_seed" not in inspect.signature(SPLIT_FAMILIES[route]).parameters, route
