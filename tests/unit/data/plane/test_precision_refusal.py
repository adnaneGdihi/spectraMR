"""The plane refuses ``data.precision.mode: double`` with a float32-returning stage, by name."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("spectramr_io")

from spectramr.cli.commands.audit_plane import plane_preflight_result
from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.plane.precision_refusal import refuse_double_precision_stages
from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.infrastructure.builders.directors.build_preflight import preflight_plane
from spectramr.infrastructure.builders.directors.data_pipeline_director import DataPipelineDirector
from tests.unit.data.plane_spec._settings import make_settings

_GAMMA = {"enabled": True, "enable_gamma": True}
#: An image-domain route: gamma is skipped on the default complex k-space one.
_IMAGE = {"data__dataset_type": "nifti"}


def _director(settings):
    """A director whose build stops at the chain walk: a hollow ``_prepare_build`` result."""
    build = SimpleNamespace(
        data_config=settings.data,
        plan=SimpleNamespace(volume_ordered=False),
        sides=SimpleNamespace(train=False, val=False),
        torchio_config=chain_config_from_settings(settings),
    )
    return SimpleNamespace(
        _config=settings, _prepare_build=lambda *_a, **_k: build, patch_plan=None, device=None
    )


def _step(*transforms):
    return {"train": (SimpleNamespace(transforms=tuple(transforms)),)}


def _named(name):
    return type(name, (), {})()


def _compose(*members):
    return type("Compose", (), {"transforms": members})()


def test_double_precision_with_gamma_is_refused_through_the_preflight():
    settings = make_settings(data__precision__mode="double", data__augmentation=_GAMMA, **_IMAGE)
    with pytest.raises(PlaneRefused) as err:
        preflight_plane(_director(settings))
    assert (err.value.area, err.value.kind, err.value.option) == (
        "stage",
        "RandomGamma",
        "data.precision.mode",
    )
    message = str(err.value)
    assert "data.precision.mode: double" in message
    assert "data.augmentation.enable_gamma" in message
    assert "spectramr_io#182" in message


def test_double_precision_with_a_z_score_is_refused_through_the_preflight():
    settings = make_settings(
        data__precision__mode="double", data__processing__normalization_type="standard", **_IMAGE
    )
    with pytest.raises(
        PlaneRefused, match=r"data\.processing\.normalization_type: standard"
    ) as err:
        preflight_plane(_director(settings))
    assert err.value.kind == "ZNormalization"


def test_the_audit_reports_the_refusal(monkeypatch):
    settings = make_settings(data__precision__mode="double", data__augmentation=_GAMMA, **_IMAGE)
    monkeypatch.setattr(
        DataPipelineDirector,
        "preflight_plane",
        lambda self, *a, **k: preflight_plane(_director(settings)),
    )
    result = plane_preflight_result(settings)
    assert not result.passed
    assert "spectramr_io#182" in result.message


@pytest.mark.parametrize("kind", ["ZNormalization", "Gamma"])
def test_a_z_score_or_gamma_stage_is_refused_inside_a_container(kind):
    steps = _step(_compose(_named(kind)))
    with pytest.raises(PlaneRefused, match=kind):
        refuse_double_precision_stages("double", steps)


@pytest.mark.parametrize(
    ("mode", "augmentation"),
    [("double", {"enabled": False}), ("single", _GAMMA)],
)
def test_the_controls_are_not_refused(mode, augmentation):
    settings = make_settings(data__precision__mode=mode, data__augmentation=augmentation, **_IMAGE)
    from spectramr.data.chain.chain_plan import walk_chain

    steps = {
        r: tuple(walk_chain(chain_config_from_settings(settings), r))
        for r in ("train", "val")
    }
    refuse_double_precision_stages(settings.data.precision.mode, steps)
