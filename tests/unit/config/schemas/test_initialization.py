"""``model.initialization``: load-time refusal, read-set validation and snapshot round-trip."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from spectramr.config.schemas.initialization import InitializationConfigSchema
from spectramr.config.schemas.model import ModelConfigSchema
from spectramr.config.settings import TrainingSettings
from tests.fixtures.tiny_kspace_settings import TINY_ARMS

KAIMING = {"scheme": "kaiming_normal", "nonlinearity": "relu"}


def test_unknown_scheme_lists_the_registered_names() -> None:
    with pytest.raises(ValidationError, match="registered: \\['default', 'kaiming_normal'"):
        InitializationConfigSchema(scheme="nope")


@pytest.mark.parametrize(
    ("block", "match"),
    [
        ({"scheme": "kaiming_normal"}, "needs `nonlinearity`"),
        ({**KAIMING, "std": 0.1}, "`std=0.1` is not read by scheme `kaiming_normal`"),
        ({"scheme": "default", "bias": "keep"}, "not read by scheme `default`"),
        ({"scheme": "default", "nonlinearity": "relu"}, "not read by scheme `default`"),
        ({"scheme": "trunc_normal", "mode": "fan_out"}, "not read by scheme `trunc_normal`"),
        ({"scheme": "xavier_normal", "nonlinearity": "linear", "mode": "fan_out"}, "mode"),
        ({**KAIMING, "negative_slope": 0.2}, "only applies to nonlinearity='leaky_relu'"),
        ({**KAIMING, "targets": []}, "at least one layer kind"),
        ({**KAIMING, "targets": ["conv", "conv"]}, "duplicates"),
        ({**KAIMING, "targets": ["norm"]}, "targets"),
        ({**KAIMING, "nonlinearity": "gelu"}, "nonlinearity"),
        ({**KAIMING, "gain": 2.0}, "gain"),
    ],
)
def test_refusals(block: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        InitializationConfigSchema(**block)


def test_a_dump_of_every_field_at_its_default_loads_under_default() -> None:
    """The resolved-config dump carries all seven fields; read-set is differs-from-default."""
    dumped = InitializationConfigSchema().model_dump(mode="json")
    assert set(dumped) == set(InitializationConfigSchema.model_fields)
    assert InitializationConfigSchema(**dumped).scheme == "default"


def test_leaky_relu_takes_a_slope() -> None:
    cfg = InitializationConfigSchema(
        scheme="kaiming_uniform", nonlinearity="leaky_relu", negative_slope=0.2
    )
    assert cfg.negative_slope == 0.2
    zero = InitializationConfigSchema(
        scheme="kaiming_uniform", nonlinearity="leaky_relu", negative_slope=0.0
    )
    assert InitializationConfigSchema.model_validate(zero.model_dump(mode="json")) == zero


def test_leaky_relu_without_a_slope_is_refused() -> None:
    """With none, calculate_gain would silently use slope 0: ReLU's gain."""
    with pytest.raises(ValidationError, match="needs an explicit `negative_slope`"):
        InitializationConfigSchema(scheme="kaiming_normal", nonlinearity="leaky_relu")


@pytest.mark.parametrize("std", [0.6, 3.0])
def test_trunc_normal_std_is_bounded(std: float) -> None:
    with pytest.raises(ValidationError, match=r"less than or equal to 0\.5"):
        InitializationConfigSchema(scheme="trunc_normal", std=std)
    assert "absolute bounds [-2, 2]" in InitializationConfigSchema.model_fields["std"].description


def test_mode_states_the_transposed_and_grouped_fan_convention() -> None:
    text = InitializationConfigSchema.model_fields["mode"].description
    assert "ConvTranspose" in text and "groups" in text


def test_the_block_is_frozen() -> None:
    with pytest.raises(ValidationError):
        InitializationConfigSchema().scheme = "orthogonal"  # type: ignore[misc]


def test_two_owners_are_refused_on_the_model_block() -> None:
    with pytest.raises(ValidationError, match="two owners of weight initialisation"):
        ModelConfigSchema(
            model_type="disentangled_mri",
            model_kwargs={"weight_init": "he_normal"},
            initialization=KAIMING,
        )
    # The constructor kwarg alone is the live, separate knob of one generator.
    ModelConfigSchema(model_type="disentangled_mri", model_kwargs={"weight_init": "he_normal"})


def test_an_absent_block_means_default() -> None:
    assert ModelConfigSchema(model_type="complex_unet").initialization.scheme == "default"


@pytest.mark.parametrize("block", [{}, KAIMING, {"scheme": "trunc_normal", "std": 0.05}])
def test_snapshot_round_trip(block: dict) -> None:
    cfg = InitializationConfigSchema(**block)
    assert InitializationConfigSchema.model_validate(cfg.model_dump(mode="json")) == cfg


@pytest.mark.parametrize("initialization", [None, {**KAIMING, "mode": "fan_in"}])
def test_resolved_config_round_trip(tmp_path: Path, initialization: dict | None) -> None:
    """The infer/resume reload path: a run's resolved_config must rebuild the same block."""
    from spectramr.infrastructure.validation.resolved_config_rebuild import (
        settings_from_resolved_config,
    )
    from spectramr.infrastructure.validation.resolved_config_writer import write_resolved_config

    arm, _ = TINY_ARMS["complex_unet"]
    raw = yaml.safe_load(arm.read_text())
    if initialization is not None:
        raw["model"]["initialization"] = initialization
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    settings = TrainingSettings.from_yaml(str(path))
    run = tmp_path / "run"
    run.mkdir()
    again = settings_from_resolved_config(write_resolved_config(run, settings, run_id="t"))
    assert again.model.initialization == settings.model.initialization
    expected = "default" if initialization is None else "kaiming_normal"
    assert again.model.initialization.scheme == expected


@pytest.mark.parametrize(("scheme", "code"), [("kaiming_normal", 0), ("nope", 1)])
def test_cold_subprocess_reaches_the_registry(scheme: str, code: int) -> None:
    """Registered is not reachable: a cold import of the schema alone must see the schemes."""
    block = {"scheme": scheme, "nonlinearity": "relu"}
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from spectramr.config.schemas.model import ModelConfigSchema;"
            f"ModelConfigSchema(model_type='complex_unet', initialization={block!r})",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1"},
    )
    assert (out.returncode != 0) == bool(code), out.stderr[-2000:]
    if code:
        assert "is not registered; registered:" in out.stderr
