"""What a record must state for a method: each rule fails on a planted record."""

from __future__ import annotations

from dataclasses import replace

import pytest
from spectramr_io import solvers

from spectramr.data.index.solver_items_record import Reference, SolverItem
from spectramr.models.generators.classical_recon import solver_meta
from spectramr.models.generators.classical_recon_item_checks import (
    item_defects,
    item_parameters,
    library_names,
    magnitude_refusal,
)

KNOWN = library_names()
DTI = SolverItem(
    simulated=True,
    domain="image",
    axes=("diffusion_encoding", "row", "column"),
    unit="a.u.",
    holds="magnitude",
    arrays={"b_values": "s/mm^2", "directions": ""},
    references={"md": Reference("mm^2/s", "md")},
    has_valid=True,
)
TOFTS = replace(
    DTI,
    axes=("temporal", "row", "column"),
    unit="mM",
    holds="signed",
    arrays={"time": "s", "aif": "mM"},
    references={"ktrans": Reference("1/s", "ktrans")},
)
SENSE = replace(
    DTI,
    domain="kspace",
    axes=("coil", "row", "column"),
    holds="complex",
    arrays={"mask": "", "maps": ""},
    references={"image": Reference("a.u.", "image")},
)


def _defects(method: str, item: SolverItem, up_to=None, given=None) -> list[str]:
    meta, given = solver_meta(method), given or {}
    params = item_parameters(meta, given)
    return item_defects(meta, params, given, item, list(item.references), up_to or {}, KNOWN)


@pytest.mark.parametrize(
    ("method", "item"),
    [
        ("dti_wls", DTI),
        ("dti_wls", replace(DTI, axes=("slice", *DTI.axes))),
        ("dti_wls", replace(DTI, arrays={**DTI.arrays, "maps": ""})),
        ("tofts_linear", TOFTS),
        ("cg_sense", SENSE),
        ("grappa", replace(SENSE, references={"rss": Reference("a.u.", "combined_image")})),
    ],
)
def test_a_record_that_fits_has_no_defect(method: str, item: SolverItem) -> None:
    assert _defects(method, item) == []


@pytest.mark.parametrize(
    ("method", "item", "says"),
    [
        ("dti_wls", replace(DTI, domain="kspace"), "reads 'image' data"),
        ("dti_wls", replace(DTI, axes=("temporal", "row", "column")), "reads the axes"),
        ("dti_wls", replace(DTI, axes=("diffusion_encoding", "column", "row")), "reads the axes"),
        ("dti_wls", replace(DTI, arrays={"b_values": "s/mm^2"}), "requires {'directions'"),
        ("dti_wls", replace(DTI, arrays={**DTI.arrays, "bvals": ""}), "no solver reads"),
        ("dti_wls", replace(DTI, arrays={**DTI.arrays, "b_values": "s/m^2"}), "in 's/mm^2'"),
        ("dti_wls", replace(DTI, references={"md": Reference("um^2/ms", "md")}), "returns 'md' in"),
        ("dti_wls", replace(DTI, references={"t1": Reference("ms", "t1")}), "not 't1'"),
        ("dti_wls", replace(DTI, parameters={"tee": 1}), "no solver takes"),
        ("dti_wls", replace(DTI, parameters={"reweight": 3}), "made with reweight = 3"),
        ("tofts_linear", replace(TOFTS, unit="a.u."), "'aif' in 'a.u.'"),
        ("tofts_linear", replace(TOFTS, holds="magnitude"), "needs signed data"),
        ("cg_sense", replace(SENSE, holds="magnitude"), "needs complex data"),
        ("cg_sense", replace(SENSE, arrays={"mask": ""}), "requires {'maps'"),
        ("linfit", replace(DTI, axes=("echo", "row", "column"), arrays={"design": ""},
                           references={"c": Reference("", "coefficients")}), "as_model"),
    ],
)  # fmt: skip
def test_planted_each_mismatch_is_named(method: str, item: SolverItem, says: str) -> None:
    (defect,) = _defects(method, item)
    assert says in defect


def test_a_model_that_is_itself_a_magnitude_takes_magnitudes() -> None:
    item = replace(DTI, axes=("echo", "row", "column"), arrays={"design": ""},
                   references={"c": Reference("", "coefficients")}, array_holds={"design": "magnitude"})  # fmt: skip
    assert _defects("linfit", item) == []


def test_a_map_known_up_to_a_constant_must_say_so() -> None:
    item = replace(DTI, axes=("slice", "row", "column"), unit="ppm", holds="signed",
                   arrays={"mask": ""}, references={"chi": Reference("ppm", "chi")})  # fmt: skip
    voxel = {"voxel_z": 1.0, "voxel_y": 1.0, "voxel_x": 1.0}
    (defect,) = _defects("qsm_tkd", item, given=voxel)
    assert "up to a constant" in defect
    assert _defects("qsm_tkd", item, {"chi": "constant"}, voxel) == []


def test_a_drawing_method_refuses_a_seed_of_its_own() -> None:
    (defect,) = _defects("l1_wavelet", SENSE, given={"lam": 0.01, "seed": 3})
    assert "run.seed" in defect


def test_a_scale_free_reference_may_have_another_unit() -> None:
    item = replace(SENSE, references={"image": Reference("other", "image")})
    assert len(_defects("cg_sense", item)) == 1
    assert _defects("cg_sense", item, {"image": "scale"}) == []


@pytest.mark.parametrize("method", solvers.list_solvers())
def test_every_installed_method_is_judged_by_its_row(method: str) -> None:
    """An item with nothing in it is judged, never a crash: the next method needs no code here."""
    meta = solver_meta(method)
    params = {k: v.get("default") for k, v in meta["parameters"].items()}
    empty = replace(DTI, axes=(), arrays={}, references={})
    assert any("reads the axes" in d for d in item_defects(meta, params, {}, empty, [], {}, KNOWN))
    assert magnitude_refusal(meta, params, "complex") is None


def test_planted_a_need_no_one_knows_raises() -> None:
    meta = dict(solver_meta("cg_sense"), needs_phase="partly")
    with pytest.raises(ValueError, match="unknown phase need"):
        magnitude_refusal(meta, {}, "complex")


def test_the_named_parameter_value_lifts_the_need_of_a_sign() -> None:
    meta = solver_meta("t1_ir")
    assert "needs signed" in magnitude_refusal(meta, {}, "magnitude")  # ty: ignore[unsupported-operator]
    assert magnitude_refusal(meta, {"data": "magnitude"}, "magnitude") is None
