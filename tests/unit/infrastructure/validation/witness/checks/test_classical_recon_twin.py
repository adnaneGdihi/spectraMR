"""Planted violations of the rules for ``classical_recon`` on a simulated saturation series."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.witness.checks import classical_recon_checks as crc
from spectramr.infrastructure.validation.witness.checks.classical_recon_twin import (
    twin_series_defects,
)
from spectramr.models.generators.classical_recon import solver_meta
from tests.unit.data.plane.datasets._quantity_items import quantity_row

ARM = "experiments/inprogress/scanner_twin/scanner_twin_cest_llr.yaml"


def _arm(
    in_channels: int = 8, joint: int | None = 8, model_domain: str = "kspace", **scanner
) -> TrainingSettings:
    arm = TrainingSettings.from_yaml(ARM)
    twin = arm.data.scanner_twin
    scanners = {k: v.model_copy(update=scanner) for k, v in twin.scanners.items()}
    data = arm.data.model_copy(
        update={"scanner_twin": twin.model_copy(update={"scanners": scanners})}
    )
    kwargs = {**arm.model.model_kwargs, "joint_images": joint}
    model = arm.model.model_copy(
        update={"in_channels": in_channels, "model_kwargs": kwargs, "model_domain": model_domain}
    )
    return arm.model_copy(update={"data": data, "model": model})


def test_the_shipped_arm_needs_no_store_or_masking_transform() -> None:
    assert crc.classical_recon_defects(_arm(), solver_meta("llr")) == []


def test_images_solved_one_by_one_need_no_count() -> None:
    assert crc.classical_recon_defects(_arm(joint=None), solver_meta("cg_sense")) == []


@pytest.mark.parametrize(
    ("method", "change", "key", "says"),
    [
        ("llr", {"joint": None}, "model.model_kwargs.joint_images", "set joint_images: 8"),
        ("llr", {"model_domain": "image"}, "model.model_domain", "model_domain: kspace"),
        ("llr", {"in_channels": 2}, "model.in_channels", "n_coils: 4 gives 8"),
        (
            "llr",
            {"line_pattern": "equispaced"},
            "data.scanner_twin.scanners.nominal.line_pattern",
            "incoherent",
        ),
    ],
)
def test_planted_what_the_solver_cannot_take_names_its_key(method, change, key, says) -> None:
    found = dict(crc.classical_recon_defects(_arm(**change), solver_meta(method)))
    assert says in found[key]


def test_planted_an_axis_a_saturation_series_lacks() -> None:
    meta = {**solver_meta("llr"), "coupled": ["frame", "velocity_encoding"]}
    found = dict(twin_series_defects(_arm(), meta))
    assert "['velocity_encoding']" in found["model.model_kwargs.method"]


def test_another_loader_is_not_judged_here() -> None:
    other = SimpleNamespace(data=SimpleNamespace(dataset_type="m4raw"))
    assert twin_series_defects(other, solver_meta("llr")) is None


def test_the_images_of_a_quantity_scan_are_counted_like_offsets() -> None:
    pytest.importorskip("spectramr_io.t1rho")
    row = quantity_row("t1rho", block={"target": "series"}, scanner={"n_coils": 4})
    arm = _arm(joint=None)
    data = arm.data.model_copy(update={"scanner_twin": ScannerTwinConfigSchema(**row)})
    found = twin_series_defects(arm.model_copy(update={"data": data}), solver_meta("llr"))
    assert found is not None and "3" in dict(found)["model.model_kwargs.joint_images"]
