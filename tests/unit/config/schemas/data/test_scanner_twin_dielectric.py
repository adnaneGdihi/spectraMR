"""``coils.dielectric``: which coils read it and what it hands the library."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_dielectric import dielectric_options
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_preset import ScannerTwinCoilSchema


def _config(field_t, **medium):
    return ScannerTwinConfigSchema(
        patients=["brain/healthy"],
        scanners={
            "a": {
                "field_t": field_t,
                "snr0": {"brain": 9},
                "coils": {"kind": "dielectric", "dielectric": medium},
            }
        },
    )


def test_only_what_is_set_is_handed_on():
    assert dielectric_options(ScannerTwinCoilSchema(kind="dielectric")) == {}
    coils = _config(7.0, eps_r=60, head_radius_mm=90).scanners["a"].coils
    assert dielectric_options(coils) == {"eps_r": 60, "radius_mm": 90}
    assert ScannerTwinCoilSchema.model_fields["dielectric"].json_schema_extra == LATE


def test_coils_that_become_dielectric_above_their_field_read_it_too():
    row = {"kind": "loop_ring", "dielectric": {"sigma_s_m": 0.5}}
    with pytest.raises(ValueError, match="loop_ring does not read"):
        ScannerTwinCoilSchema(**row)
    assert ScannerTwinCoilSchema(**row, high_field_kind="dielectric").dielectric.sigma_s_m == 0.5


def test_the_library_refuses_an_array_inside_the_head_at_load():
    pytest.importorskip("spectramr_io.scanner_fields")
    with pytest.raises(ValueError, match=r"outside 1\.1 radius"):
        _config(7.0, head_radius_mm=120, array_radius_mm=125)


BALL = {"body": "sphere", "head_radius_mm": 90, "array_radius_mm": 130, "loop_radius_mm": 40}


@pytest.mark.parametrize("redraw", ["patient", "item"])
def test_a_seed_changes_nothing_about_the_loops_of_a_sphere(redraw):
    row = {"kind": "dielectric", "redraw": redraw}
    with pytest.raises(ValueError, match=f"redraw {redraw}: a seed changes nothing"):
        ScannerTwinCoilSchema(**row, dielectric=BALL)
    assert ScannerTwinCoilSchema(**row, dielectric={"eps_r": 60}).redraw == redraw


def test_a_sphere_needs_its_array_and_holds_at_a_low_field():
    pytest.importorskip("spectramr_io.sphere_fields")
    assert _config(0.3, **BALL)
    with pytest.raises(ValueError, match="body sphere needs head_radius_mm"):
        _config(3.0, body="sphere")
    with pytest.raises(ValueError, match="read with body: sphere"):
        _config(3.0, loop_radius_mm=40)
    with pytest.raises(ValueError, match=r"a wire .* must be 1\.1 radius"):
        _config(3.0, **BALL | {"array_radius_mm": 70})
    assert dielectric_options(_config(3.0, **BALL).scanners["a"].coils) == {"radius_mm": 90}
