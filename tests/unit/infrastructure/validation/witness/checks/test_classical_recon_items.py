"""Planted violations of the rules for ``classical_recon`` on ``solver_items``."""

from __future__ import annotations

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.witness.checks import classical_recon_checks as crc
from spectramr.models.generators.classical_recon import solver_meta
from tests.unit.data import _solver_items as items
from tests.unit.data._solver_map_items import MAP_CASES


def _defects(settings: TrainingSettings) -> list[tuple[str, str]]:
    meta = solver_meta(settings.model.model_kwargs["method"])
    return crc.classical_recon_defects(settings, meta)


@pytest.mark.parametrize("method", items.CASES)
def test_an_arm_that_runs_has_no_defect(tmp_path, method: str) -> None:
    params, make, _ = items.CASES[method]
    regime = sorted(solver_meta(method)["workflows"])[0]
    task = solver_meta(method)["task"]
    given = items.settings(
        tmp_path, method, make(), params, workflow={"regime": regime, "task": task}
    )
    assert _defects(given) == []


def test_a_manifest_that_is_elsewhere_is_not_judged(tmp_path) -> None:
    given = items.settings(tmp_path, "dti_wls", items.dti())
    (tmp_path / "in" / "manifest.json").unlink()
    assert _defects(given) == []


@pytest.mark.parametrize(
    ("blocks", "key"),
    [
        ({"validation": {"loader": {"batch_size": 2}}}, "validation.loader.batch_size"),
        ({"validation": {"per_batch_rows": True}}, "validation.per_batch_rows"),
        ({"training": {"strategy_class": None, "training_mode": "reconstruction"}}, "training.strategy_class"),
        ({"metadata": {"name": "dti_wls"}}, "metadata.name"),
        ({"metadata": {"description": "A fit."}}, "metadata.description"),
        ({"validation": {"scoring": {"primary": "nmse", "compute": ["nmse", "ssim"], "domain": "image"}}}, "validation.scoring.compute"),
        ({"validation": {"scoring": {"primary": "nmse", "compute": ["nmse"], "domain": "image", "output_transform": "magnitude"}}}, "validation.scoring.output_transform"),
        ({"workflow": {"regime": "mri_structural", "task": "reconstruction"}}, "workflow.regime"),
        ({"workflow": {"regime": "mri_diffusion_weighted", "task": "reconstruction"}}, "workflow.task"),
    ],
)  # fmt: skip
def test_planted_each_rule_turns_red(tmp_path, blocks: dict, key: str) -> None:
    given = items.settings(tmp_path, "dti_wls", items.dti(), **blocks)
    assert key in [k for k, _ in _defects(given)]


def test_planted_a_wrong_unit_axis_or_phase_in_the_record_is_red(tmp_path) -> None:
    dti, tofts = items.dti(), items.tofts()
    b_values, _ = dti["arrays"]["b_values"]
    wrong = {
        "in 's/mm^2'": ("dti_wls", dti | {"arrays": dti["arrays"] | {"b_values": (b_values, "s/m^2")}}),
        "reads the axes": ("dti_wls", dti | {"axes": ["echo", "row", "column"]}),
        "needs signed": ("tofts_linear", tofts | {"holds": "magnitude"}),
    }  # fmt: skip
    for number, (says, (method, item)) in enumerate(wrong.items()):
        root = tmp_path / str(number)
        root.mkdir()
        found = [m for k, m in _defects(items.settings(root, method, item)) if "index_path" in k]
        assert len(found) == 1 and says in found[0] and "2 in all" in found[0]


@pytest.mark.parametrize(
    "method", [m for m in MAP_CASES if solver_meta(m)["needs_phase"] != "none"]
)
def test_planted_magnitudes_for_a_method_that_needs_more_are_red(tmp_path, method: str) -> None:
    params, make, _ = MAP_CASES[method]
    item = make()
    item |= {"data": abs(item["data"]), "holds": "magnitude"}
    found = [m for k, m in _defects(items.settings(tmp_path, method, item, params))]
    needs = {"complex": "needs complex", "sign": "needs signed", "as_model": "needs signed"}
    assert any(needs[solver_meta(method)["needs_phase"]] in message for message in found)


def test_planted_an_option_of_another_route_is_refused_by_the_model() -> None:
    from spectramr.models.generators.classical_recon import ClassicalRecon

    block = {"score": ["md"], "up_to": {}}
    ClassicalRecon(1, 1, method="dti_wls", solver_items=block)
    with pytest.raises(ValueError, match="density_weights"):
        ClassicalRecon(1, 1, method="dti_wls", solver_items=block, density_weights=True)
    refusals = ClassicalRecon.model_kwarg_refusals(
        {"method": "dti_wls", "solver_items": block, "phase_rad_per_ppm": 1.0},
        out_channels=1,
    )
    assert "phase_rad_per_ppm" in refusals[0].message
