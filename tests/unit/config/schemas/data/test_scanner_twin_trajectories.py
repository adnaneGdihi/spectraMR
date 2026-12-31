"""``data.scanner_twin.protocols`` of the radial and spiral families: what a config may say."""

from __future__ import annotations

from typing import Any

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema

ECHO = {"tr_ms": 100, "te_ms": 6, "flip_deg": 40}
RADIAL = {"family": "radial", **ECHO}
SPIRAL = {"family": "spiral", "interleaves": 8, **ECHO}
CARTESIAN = {"tr_ms": 600, "te_ms": 20}


def _config(row: dict[str, Any], scanner: dict[str, Any] | None = None, **given: Any):
    block = {
        "matrix": 32,
        "patients": ["brain/healthy"],
        "protocols": {"p": row},
        "protocol_of": {"brain": ["p"]},
        "scanners": {"a": {"snr0": {"brain": 9.0}, **(scanner or {})}},
    }
    return ScannerTwinConfigSchema.model_validate({**block, **given})


@pytest.mark.parametrize("row", [RADIAL, SPIRAL], ids=["radial", "spiral"])
def test_a_slice_takes_both_families(row):
    assert _config(row).protocols["p"].family == row["family"]
    pair = {"protocols": {"p": row, "q": CARTESIAN}, "protocol_of": {"brain": ["p", "q"]}}
    assert _config(row, item="session", **pair).protocols["p"].family == row["family"]


@pytest.mark.parametrize(
    ("row", "why"),
    [
        (SPIRAL | {"interleaves": None}, r"family spiral needs \['interleaves'\]"),
        (SPIRAL | {"spokes": 64}, r"family spiral does not read \['spokes'\]"),
        (RADIAL | {"interleaves": 4}, r"family radial does not read \['interleaves'\]"),
        (CARTESIAN | {"golden_angle": True}, r"spin_echo does not read \['golden_angle'\]"),
        (RADIAL | {"spokes": 50}, r"protocols\.p\.spokes 50 leaves gaps .* needs 51"),
        (RADIAL | {"spokes": 100, "half_spokes": True}, "needs 101"),
        (RADIAL | {"acquired_lines": 16}, "acquired_lines is not simulated with .* radial"),
        (RADIAL | {"echo_shift": 1.0}, "echo_shift is not simulated with .* radial"),
        (RADIAL | {"family": "propeller"}, "family"),
    ],
)
def test_an_option_of_another_family_and_a_target_with_gaps_are_refused(row, why):
    with pytest.raises(ValueError, match=why):
        _config({k: v for k, v in row.items() if v is not None})


@pytest.mark.parametrize(
    ("scanner", "why"),
    [
        ({"acceleration": 2.5}, r"scanners\.a\.acceleration must be one whole number"),
        ({"draw": {"acceleration": [2, 6]}}, r"scanners\.a\.acceleration must be one whole"),
        ({"center_fraction": 0.1}, r"scanners\.a\.center_fraction is not read by protocols"),
    ],
)
def test_an_undersampling_the_trajectory_does_not_read_is_refused(scanner, why):
    with pytest.raises(ValueError, match=why):
        _config(RADIAL, scanner)


@pytest.mark.parametrize("row", [RADIAL, SPIRAL], ids=["radial", "spiral"])
@pytest.mark.parametrize(
    ("given", "why"),
    [
        ({"matrix": [32, 48]}, "radial or spiral"),
        ({"fov_mm": {"brain": [224, 200]}}, "radial or spiral"),
        ({"phase_encode_axis": -1}, r"protocols\.p\.family"),
        ({"item": "phase_contrast"}, "phase_contrast"),
        (
            {"item": "volume", "volume": {}},
            "is read by item: scan, session, course, stack, not by volume",
        ),
    ],
)
def test_a_grid_or_item_that_steps_through_ky_rows_refuses_both(row, given, why):
    with pytest.raises(ValueError, match=why):
        _config(row, **given)


def test_a_config_without_these_families_keeps_its_evaluation_digest():
    """The digest leaves out an option at its default; one that is set is in it."""
    from spectramr.config.schemas.data.scanner_twin_options import drop_options_left_off

    for row, present in ((CARTESIAN, set()), (SPIRAL, {"interleaves"})):
        config = _config(row)
        state = config.model_dump(mode="json")
        drop_options_left_off(config, state)
        new = {"spokes", "golden_angle", "half_spokes", "interleaves"}
        assert new & set(state["protocols"]["p"]) == present
