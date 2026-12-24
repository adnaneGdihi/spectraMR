"""Every route and second-decision source names a kind Rust serves, a kind with members always
carries its picking option, and the option leads what is sent."""

from __future__ import annotations

import pytest

from spectramr.data.staging import plane_sources as S

SOURCES = {
    **S.PLANE_SOURCES,
    "raw_repetition_triplets": S.RAW_REPETITION_TRIPLETS,
    "unpaired_training": S.UNPAIRED_TRAINING,
    "fmri_volumes": S.FMRI_VOLUMES,
    "merged_kspace": S.MERGED_KSPACE,
}
PICKED_BY = {"volume": "layout", "m4raw_group": "group"}


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_a_kind_with_members_carries_exactly_its_picking_option(name):
    source = SOURCES[name]
    want = PICKED_BY.get(source.kind)
    assert [o for o, _ in source.pick] == ([want] if want else []), name


def test_the_picking_option_leads_the_options():
    got = S.PLANE_SOURCES["cine"].options([("precision", "single")])
    assert got == [("layout", "frames"), ("precision", "single")]
    assert S.PLANE_SOURCES["kspace"].options([("a", 1)]) == [("a", 1)]


def test_every_kind_and_picking_option_is_one_rust_lists():
    native = pytest.importorskip("spectramr_io")
    served = native.plane_table()["dataset"]
    for name, source in SOURCES.items():
        assert source.kind in served, name
        assert {o for o, _ in source.pick} <= set(served[source.kind]["options"]), name


def test_every_picked_value_is_a_member_of_its_kind():
    native = pytest.importorskip("spectramr_io")
    for name, source in SOURCES.items():
        if not source.pick:
            continue
        # An empty entry list still parses the options: a member's own required option may be
        # missing, but the picked value must be one the kind has.
        try:
            native.DatasetIndex(source.kind, [], source.options([("precision", "single")]))
        except ValueError as e:
            assert "is not one of" not in str(e), (name, str(e))
