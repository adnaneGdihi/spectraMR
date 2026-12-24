"""``bridge_seat_plan``: the seats the Fourier bridge opens, or every rule that refuses them."""

from __future__ import annotations

import pytest

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.generators.bridge_seats import (
    SEAT_IMAGE,
    SEAT_LOG1P,
    BackboneSeatFacts,
    SeatRefusedError,
    bridge_seat_plan,
)

_FEATURES = BackboneSeatFacts("complex_unet", False, False, False, False, True, True)
_TOKENS = BackboneSeatFacts("dit", False, False, False, False, False, False)
_OK = {"pure": True, "log_compress": False, "loader_log": False, "sigma_supplied": True}


def _plan(units: str, backbone: BackboneSeatFacts = _FEATURES, **change: bool) -> tuple[str, ...]:
    return bridge_seat_plan(units, backbone=backbone, sigma_source="whitened", **{**_OK, **change})


@pytest.mark.parametrize(
    ("units", "backbone", "change", "rule", "match"),
    [
        ("noise_log", _FEATURES, {}, "UnknownUnits", "unknown"),
        ("noise_log1p", _FEATURES, {"pure": False}, "BentNotPure", "force_pure_kspace"),
        ("noise", _FEATURES, {"sigma_supplied": False}, "NoSigma", "noise_sigma_source"),
        ("noise", _FEATURES, {"log_compress": True}, "TwoOwners", "network_log_compress"),
        ("noise", _FEATURES, {"loader_log": True}, "LoaderLog", "enable_log_scaling"),
        (
            "noise",
            BackboneSeatFacts("unet", True, False, False, False, False, False),
            {},
            "NoBridge",
            "PureKSpaceUNet",
        ),
        ("noise_log1p", _TOKENS, {}, "BentBackbone", "read their input as features"),
        ("none", _TOKENS, {"log_compress": True}, "LogcBackbone", "complex_unet"),
        (
            "none",
            _FEATURES,
            {"log_compress": True, "loader_log": True},
            "LogcLoader",
            "needs linear",
        ),
    ],
)
def test_each_rule_refuses_with_its_message(units, backbone, change, rule, match) -> None:
    with pytest.raises(SeatRefusedError) as info:
        _plan(units, backbone, **change)
    assert info.value.rules == (rule,) and match in info.value.defects[0]
    assert isinstance(info.value, ConfigurationError)


def test_every_unit_rule_is_reported_together() -> None:
    with pytest.raises(SeatRefusedError) as info:
        _plan("noise_asinh", pure=False, sigma_supplied=False, log_compress=True, loader_log=True)
    assert info.value.rules == (
        "LogcBackbone",
        "BentNotPure",
        "NoSigma",
        "TwoOwners",
        "LoaderLog",
        "LogcLoader",
    )
    assert len(info.value.defects) == len(info.value.rules)


@pytest.mark.parametrize(
    ("units", "backbone", "change", "seats"),
    [
        ("none", _FEATURES, {}, ()),
        ("none", _TOKENS, {"pure": False}, (SEAT_IMAGE,)),
        ("none", _FEATURES, {"log_compress": True}, (SEAT_LOG1P,)),
        ("noise_log1p", _FEATURES, {}, ("noise_log1p",)),
        ("noise", _TOKENS, {"pure": False}, ("noise", SEAT_IMAGE)),
        ("none", _FEATURES, {"loader_log": True, "sigma_supplied": False}, ()),
    ],
)
def test_legal_declarations_open_their_seats_outermost_first(
    units, backbone, change, seats
) -> None:
    assert _plan(units, backbone, **change) == seats


def test_every_seat_a_plan_returns_is_one_the_bridge_can_open_and_close() -> None:
    """The bridge dispatches on image, log1p, or a units name; nothing else may be planned."""
    from spectramr.models.blocks.noise_unit_encoding import NETWORK_KSPACE_UNITS

    openable = {SEAT_IMAGE, SEAT_LOG1P, *(u for u in NETWORK_KSPACE_UNITS if u != "none")}
    for units in NETWORK_KSPACE_UNITS:
        for pure in (True, False):
            try:
                seats = _plan(units, _TOKENS if not pure else _FEATURES, pure=pure)
            except SeatRefusedError:
                continue
            assert set(seats) <= openable, seats


def test_an_undeclared_sigma_source_is_the_physics_default() -> None:
    from spectramr.config.schemas.physics import DEFAULT_DC_NOISE_SIGMA_SOURCE
    from spectramr.models.generators.kspace_cold_diffusion_generator import network_seat_inputs

    assert network_seat_inputs({})["sigma_source"] == DEFAULT_DC_NOISE_SIGMA_SOURCE
