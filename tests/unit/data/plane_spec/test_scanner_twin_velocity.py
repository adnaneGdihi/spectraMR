"""``data.phase_contrast`` and ``scanner_twin.phase_contrast`` state one scan."""

from typing import Any

import pytest

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.data.plane_spec.scanner_twin_velocity import velocity_defects, velocity_encoding

RING = {"kind": "dielectric"}


def _data(pc=None, block=None, output="kspace", twin=True, preset=None):
    scan = {
        "item": "phase_contrast",
        "patients": ["heart/healthy"],
        "protocols": {"pc": {"family": "phase_contrast", "tr_ms": 20, "te_ms": 6, "flip_deg": 20}},
        "protocol_of": {"heart": ["pc"]},
        "scanners": {"a": {"snr0": {"heart": 6.0}} | (preset or {})},
        "phase_contrast": block or {},
    }
    row: dict[str, Any] = {
        "dataset_type": "scanner_twin",
        "domain": {"output": output},
        "phase_contrast": {"enabled": True, "venc": 1.5} if pc is None else pc,
    }
    if twin:
        row["scanner_twin"] = scan
    return DataConfigSchema(**row)


def test_the_encoding_is_that_of_the_data_block():
    assert velocity_encoding(_data()) == (1.5, "four_point_reference", ("x", "y", "z"))
    two = _data({"enabled": True, "venc": 2.0, "encoding_scheme": "two_point"}, {"axis": "y"})
    assert velocity_encoding(two) == (2.0, "two_point", ("y",))
    assert not velocity_defects(two) and not velocity_defects(_data())


@pytest.mark.parametrize(
    ("data", "key"),
    [
        (lambda: _data({"enabled": False}), "data.phase_contrast.enabled"),
        (lambda: _data(twin=False), "data.phase_contrast.enabled"),
        (lambda: _data(block={"axis": "x"}), "data.scanner_twin.phase_contrast.axis"),
        (
            lambda: _data(block={"reference": "opposite"}),
            "data.scanner_twin.phase_contrast.reference",
        ),
        (lambda: _data(block={"heart_phases": 2}, output="image"), "data.domain.output"),
        (
            lambda: _data({"enabled": True, "encoding_scheme": "two_point"}, output="image"),
            "data.domain.output",
        ),
    ],
)
def test_two_blocks_that_disagree_are_refused(data, key):
    assert [k for k, _ in velocity_defects(data())] == [key]


def test_a_velocity_has_no_shading_to_take_out():
    key = "data.scanner_twin.scanners.a.target_receive"
    for output, found in (("image", [key]), ("kspace", [])):
        data = _data(output=output, preset={"target_receive": "uniform", "coils": RING})
        assert [k for k, _ in velocity_defects(data)] == found


def test_a_config_without_either_has_no_encoding():
    plain = DataConfigSchema(dataset_type="scanner_twin")
    assert velocity_encoding(plain) is None and not velocity_defects(plain)


def test_the_analytic_volumes_refuse_a_scheme_they_do_not_encode():
    from spectramr.data.plane_spec.family_options import flow_synthetic_blocks

    def data(scheme):
        return DataConfigSchema(
            dataset_type="flow_synthetic",
            phase_contrast={"enabled": True, "venc": 1.5, "encoding_scheme": scheme},
            flow_synthetic={"enabled": True, "grid": (8, 8, 8), "frames": 2, "coils": 2},
        )

    flow_synthetic_blocks(data("four_point_reference"))
    with pytest.raises(ValueError, match="two_point is served by scanner_twin"):
        flow_synthetic_blocks(data("two_point"))
