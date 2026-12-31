"""Which blood values each option gives a tissue. All values are those of the simulator."""

from types import SimpleNamespace

import pytest

pytest.importorskip("spectramr_io.body_perfusion", reason="needs a spectramr_io with it")

from spectramr.core.blood_tables import BLOOD_TABLES, blood_table


def _config(published=None, organs=False, rest=False):
    options = SimpleNamespace(organ_perfusion=organs, rest_unperfused=rest)
    return SimpleNamespace(published_values=published, patient_options=options)


@pytest.mark.parametrize("name", list(BLOOD_TABLES))
def test_each_option_adds_tissues_and_none_changes_a_known_value(name):
    own, nothing = blood_table(_config(), name), BLOOD_TABLES[name][2]
    assert blood_table(SimpleNamespace(published_values=None, patient_options=None), name) == own
    organs = blood_table(_config(organs=True), name)
    rest = blood_table(_config(organs=True, rest=True), name)
    assert set(own) < set(organs) < set(rest)
    assert organs.items() >= own.items() and rest.items() >= organs.items()
    assert rest["cartilage"] == nothing and "cartilage" not in organs


def test_a_measured_value_goes_before_every_other():
    from spectramr_io.published_values import CBF

    table = blood_table(
        _config(["cerebral_blood_flow"], organs=True, rest=True), "cerebral_blood_flow"
    )
    assert table.items() >= dict(CBF).items()
