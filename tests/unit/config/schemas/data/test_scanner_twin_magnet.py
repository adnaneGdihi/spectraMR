"""Refusals and the task of ``scanners.*.magnet``, ``prescan`` and ``coils.solver``."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_magnet import halbach_of
from spectramr.config.schemas.data.scanner_twin_options import stated

SOLVER = {"coils": {"kind": "solver", "solver": {"file": "head.npz"}}}
X = {"b0_axis": "x"}


def _config(scanner, **twin):
    row = {"snr0": {"brain": 9}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": (1.0, 1.0)}
    base = {
        "matrix": 32, "field_t": 0.05, "patients": ["brain/healthy"],
        "protocols": {"p": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"brain": ["p"]},
        "scanners": {"a": row | scanner},
    }  # fmt: skip
    return ScannerTwinConfigSchema.model_validate(base | twin)


@pytest.mark.parametrize(
    ("scanner", "twin", "message"),
    [
        ({"magnet": {}}, {}, "across the bore"),
        (X | {"magnet": {"strength_spread": 0.5}}, {}, "strength_spread must be in"),
        (X | {"magnet": {"shim": {"radius_mm": 150}}}, {}, "shim"),
        (X | {"magnet": {"shim": {"step": 2.0}}}, {}, "magnet.shim: .*step must be in"),
        ({"prescan": {}}, {}, "adjusts nothing"),
        ({"prescan": {"gain_error": 0.1}}, {}, "acts on a digitiser"),
        ({"prescan": {"max_shim_hz": 9.0, "shim_order": 0}}, {}, "shim_order 1 or 2"),
        ({"prescan": {"max_shim_hz": 9.0, "shim_order": 1}}, {"susceptibility": True}, "set it to 0"),
        ({"prescan": {"flip_error": 0.1}}, {}, "calibrate_flip, which is off"),
        ({"prescan": {"shim_order": 3}}, {}, "shim_order must be one of"),
        ({"coils": {"kind": "solver"}}, {}, "needs solver.file"),
        ({"coils": SOLVER["coils"] | {"redraw": "item"}}, {}, "redraw: run"),
        ({"coils": {"solver": {"file": "a"}}}, {}, "does not read"),
        (SOLVER | X, {}, "solver holds for b0_axis z"),
        (SOLVER | {"draw": {"field_t": {"low": 0.04, "high": 0.06}}}, {}, "is of one field"),
    ],
)  # fmt: skip
def test_what_has_no_meaning_is_refused(scanner, twin, message):
    with pytest.raises(ValueError, match=message):
        _config(scanner, **twin)


def test_one_magnet_has_one_temperature_coefficient():
    gre = {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4.6, "flip_deg": 15}
    warm = {"line_terms": {"warming": {"c_per_s": 0.01, "ppm_per_c": -300}}}
    slab = {"item": "volume", "volume": {}, "protocols": {"p": gre}}
    with pytest.raises(ValueError, match="ppm_per_c is not that of errors"):
        _config(X | {"magnet": {}, "errors": warm}, **slab)
    assert _config(X | {"magnet": {"ppm_per_c": -300}, "errors": warm}, **slab)


@pytest.mark.parametrize(
    ("scanner", "names"),
    [
        (X | {"magnet": {}}, ["b0"]),
        ({"prescan": {"shim_order": 0, "map_error_hz": 1.0}}, ["b0"]),
        ({"prescan": {"calibrate_flip": True, "flip_error": 0.1}}, ["b1"]),
        ({"coils": {"kind": "solver", "solver": {"file": "a", "transmit": True}}}, ["b1"]),
    ],
)
def test_each_is_a_degradation_to_correct(scanner, names):
    ideal = {"target_scanner": "ideal"}
    with pytest.raises(ValueError, match=rf"puts \['{names[0]}'\] in the input"):
        _config(scanner | ideal, corrects=["noise"])
    assert _config(scanner | ideal, corrects=["noise", *names])


def test_an_unset_block_is_not_stated():
    row = stated(_config({}))["scanners"]["a"]
    assert not {"magnet", "prescan"} & set(row) and "solver" not in row["coils"]


def test_the_tray_of_shim_magnets_is_that_of_the_library():
    library = pytest.importorskip("spectramr_io.halbach_magnet")
    if not hasattr(library, "SHIMMED_HEAD"):
        pytest.skip("needs a spectramr_io with shimmed magnets")
    row = _config(X | {"magnet": {"strength_spread": 0.01, "shim": {}}}).scanners["a"].magnet
    assert halbach_of(row, 1) == library.SHIMMED_HEAD
    bare = stated(_config(X | {"magnet": {}}))["scanners"]["a"]["magnet"]
    assert "shim" not in bare
