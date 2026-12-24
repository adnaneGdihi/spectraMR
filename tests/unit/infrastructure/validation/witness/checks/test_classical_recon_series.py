"""Planted violations of the rules for ``classical_recon`` on the k-space series loader."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.flow_synthetic import FlowSyntheticConfigSchema
from spectramr.infrastructure.validation.witness.checks import classical_recon_checks as crc
from tests.unit.infrastructure.validation.witness.checks.test_classical_recon_checks import (
    _GRAPPA,
    META,
)

_FRAMES = {
    **META,
    "name": "llr",
    "coupled": ["frame"],
    "sampling": "incoherent",
    "workflows": ["mri_flow"],
}


def _settings(mode: str = "phase_contrast_recon", regime: str = "mri_flow") -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(
            model_type="classical_recon",
            in_channels=8,
            out_channels=2,
            spatial_dims=2,
            model_kwargs={},
        ),
        training=SimpleNamespace(training_mode=mode, strategy_class=None),
        workflow=SimpleNamespace(regime=SimpleNamespace(value=regime)),
        data=SimpleNamespace(
            dataset_type="flow_synthetic",
            flow_synthetic=SimpleNamespace(
                enabled=True,
                sampling_pattern="kt_vd_gaussian",
                acceleration=6.0,
                center_fraction=0.08,
                coils=4,
                frames=12,
            ),
        ),
    )


@pytest.mark.parametrize(
    "meta",
    [
        _FRAMES,
        {**META, "workflows": ["mri_flow"]},
        {**_FRAMES, "coupled": ["velocity_encoding"]},
    ],
)
def test_an_arm_needs_no_store_or_masking_transform(meta) -> None:
    assert crc.classical_recon_defects(_settings(), meta) == []


@pytest.mark.parametrize(
    ("settings", "meta", "key"),
    [
        (_settings(mode="reconstruction"), _FRAMES, "training.strategy_class"),
        (_settings(regime="mri_structural"), _FRAMES, "workflow.regime"),
        (_settings(), {**_FRAMES, "coupled": ["echo"]}, "data.dataset_type"),
        (_settings(), {**_FRAMES, "input_domain": "image"}, "model.model_kwargs.method"),
        (
            _settings(),
            {**_FRAMES, "sampling": "lattice_with_calibration"},
            "data.flow_synthetic.sampling_pattern",
        ),
    ],
)
def test_planted_each_rule_turns_red(settings, meta, key: str) -> None:
    assert [k for k, _ in crc.classical_recon_defects(settings, meta)] == [key]


def test_planted_a_coil_resolved_method_cannot_be_scored() -> None:
    settings = _settings()
    settings.model.out_channels = 8
    [(key, message)] = crc.classical_recon_defects(settings, {**_FRAMES, "output_domain": "kspace"})
    assert key == "model.model_kwargs.method" and "scores images" in message


def test_every_key_a_mask_refusal_names_is_a_field_of_the_schema() -> None:
    meta = {**_GRAPPA, "workflows": ["mri_flow"], "output_domain": "image", "coupled": []}
    settings = _settings()
    settings.data.flow_synthetic.center_fraction = 0.0
    keys = [key for key, _ in crc.classical_recon_defects(settings, meta)]
    assert keys == ["data.flow_synthetic.sampling_pattern", "data.flow_synthetic.center_fraction"]
    assert {k.rsplit(".", 1)[1] for k in keys} <= set(FlowSyntheticConfigSchema.model_fields)


def _planted(key: str) -> tuple[SimpleNamespace, dict]:
    settings, meta = _settings(), dict(_FRAMES)
    if key == "model.in_channels":
        settings.data.flow_synthetic.coils = 6
    elif key == "data.flow_synthetic.enabled":
        settings.data.flow_synthetic.enabled = False
    elif key == "model.model_kwargs.method":
        meta["arrays"] = {"te": {"required": True, "unit": "ms"}}
    else:
        meta["arrays"] = {"basis": {"required": True, "unit": ""}}
        settings.model.model_kwargs = {"temporal_basis": {"kind": "fourier", "components": 13}}
    return settings, meta


@pytest.mark.parametrize(
    ("key", "says"),
    [
        ("model.in_channels", "12 real/imag"),
        ("data.flow_synthetic.enabled", "enabled"),
        ("model.model_kwargs.method", "hands no scan arrays"),
        ("model.model_kwargs.temporal_basis", "12 frames"),
    ],
)
def test_planted_what_the_solve_would_refuse_is_refused_by_the_audit(key: str, says: str) -> None:
    [(found, message)] = crc.classical_recon_defects(*_planted(key))
    assert found == key and says in message


def test_a_basis_as_long_as_the_series_is_accepted() -> None:
    settings, meta = _planted("model.model_kwargs.temporal_basis")
    settings.model.model_kwargs["temporal_basis"]["components"] = 11
    assert crc.classical_recon_defects(settings, meta) == []
