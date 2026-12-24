"""``dc_layer_plan``: which DC layer the k-space generator builds, in which basis, or why not.

The exhaustive check is the Bend differential (tests/verification/bend/test_bend_dc_selection.py);
these pin each refusal's message and the routes a reader looks for first.
"""

from __future__ import annotations

import pytest

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.dc_plan import (
    DCPlan,
    dc_partition_defect,
    dc_plan_from_kwargs,
    reverse_dc_method,
)


def plan(method: str | None = "hard", **kw) -> DCPlan:
    kwargs = {
        "use_dc": kw.pop("use_dc", True),
        "dc_noise_sigma_source": kw.pop("source", "estimate"),
    }
    if "beta" in kw:
        kwargs["wiener_learnable_beta"] = kw.pop("beta")
    if method is not None:
        kwargs["dc_method"] = method
    if kw.pop("radius", False):
        kwargs["dc_guard_radius"] = 3.0
    return dc_plan_from_kwargs(
        kwargs,
        backbone_owns_dc=kw.pop("owns", False),
        log_scaled=kw.pop("log", False),
        target_channels_known=kw.pop("target", True),
        backbone_type="diff_varnet",
    )


@pytest.mark.parametrize(
    "method", ["hard", "soft", "wiener_gain", "noise_adaptive", "target_aware_fsdc"]
)
def test_the_declared_method_is_the_layer(method: str) -> None:
    assert plan(method) == DCPlan(method, None)


def test_the_schema_default_fires_only_when_nothing_is_declared() -> None:
    assert plan(None) == DCPlan("hard", None)


@pytest.mark.parametrize("off", [{"use_dc": False}, {"method": "none"}, {"method": ""}])
def test_declared_off_builds_nothing(off: dict) -> None:
    assert plan(**{"method": "soft", **off}) == DCPlan(None, None)


@pytest.mark.parametrize(
    ("source", "basis"), [("committed", "committed"), ("whitened", "identity")]
)
def test_the_guard_takes_its_noise_basis_from_the_source(source: str, basis: str) -> None:
    assert plan("whitened_guard", source=source, radius=True) == DCPlan("whitened_guard", basis)


def test_a_backbone_that_owns_dc_admits_only_hard() -> None:
    assert plan("hard", owns=True, log=None) == DCPlan(None, None, backbone_owned=True)
    with pytest.raises(ConfigurationError, match="backbone_type='diff_varnet' runs its own hard"):
        plan("soft", owns=True)


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        ({"method": "whitened_gaurd"}, "unknown dc_method='whitened_gaurd'"),
        (
            {"method": "hard", "source": "measured"},
            "dc_noise_sigma_source='measured' is not one of",
        ),
        ({"method": "soft", "log": None}, "blends on linear k-space"),
        ({"method": "whitened_guard", "radius": True}, r"known noise basis.*not 'estimate'"),
        (
            {"method": "whitened_guard", "source": "committed"},
            r"needs physics\.data_consistency\.guard_radius",
        ),
        (
            {"method": "whitened_guard", "source": "committed", "radius": True, "log": True},
            "enable_log_scaling: false",
        ),
        ({"method": "target_aware_fsdc", "target": False}, "target_channels"),
        ({"method": "hard", "beta": False}, "read only by dc_method='wiener_gain', not 'hard'"),
        ({"method": "wiener_gain", "beta": "no"}, "wiener_learnable_beta must be a bool"),
    ],
)
def test_each_refusal_names_its_cause(kw: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        plan(**kw)


def test_the_wiener_trust_knob_reaches_wiener_gain() -> None:
    assert plan("wiener_gain", beta=False) == DCPlan("wiener_gain", None)


def test_an_unknown_method_is_not_judged_when_dc_is_off() -> None:
    """Settled definition 2: ``enabled: false`` is declared off and judged no further."""
    assert plan("simple", use_dc=False) == DCPlan(None, None)


@pytest.mark.parametrize(
    ("kw", "method"),
    [
        ({}, "hard"),
        ({"dc_method": "wiener_gain"}, "wiener_gain"),
        ({"dc_method": "off"}, "none"),
        ({"dc_method": None}, "none"),
        ({"use_dc": False, "dc_method": "soft"}, "soft"),
    ],
)
def test_the_reverse_loop_method_is_the_resolved_one(kw: dict, method: str) -> None:
    """``use_dc: false`` drops the layer only; the reverse loop keeps pinning the measurement."""
    assert reverse_dc_method(kw) == method


def test_the_nufft_method_is_the_layer_on_an_off_grid_process() -> None:
    kwargs = {"use_dc": True, "dc_method": "nufft_sample", "dc_noise_sigma_source": "estimate"}
    built = dc_plan_from_kwargs(
        kwargs, backbone_owns_dc=False, log_scaled=True, target_channels_known=True, off_grid=True
    )
    assert built == DCPlan("nufft_sample", None)


def test_the_nufft_method_is_refused_on_a_cartesian_process() -> None:
    with pytest.raises(ValueError, match="off-grid trajectory samples"):
        plan("nufft_sample")


@pytest.mark.parametrize("method", ["hard", "soft", "wiener_gain", "whitened_guard"])
def test_every_grid_method_is_refused_on_an_off_grid_process(method: str) -> None:
    assert "no Cartesian bin is a measurement" in dc_partition_defect(method, off_grid=True)
    assert dc_partition_defect(method, off_grid=False) is None


def _floor_plan(method: str, floor: object) -> DCPlan:
    return dc_plan_from_kwargs(
        {"use_dc": True, "dc_method": method, "wiener_floor": floor},
        backbone_owns_dc=False,
        log_scaled=False,
        target_channels_known=True,
    )


def test_the_wiener_floor_reaches_wiener_gain() -> None:
    assert _floor_plan("wiener_gain", "relative") == DCPlan("wiener_gain", None)


@pytest.mark.parametrize(
    ("method", "floor", "message"),
    [
        ("wiener_gain", "per_sample", "wiener_floor='per_sample' is not one of"),
        ("soft", "relative", "read only by dc_method='wiener_gain', not 'soft'"),
    ],
)
def test_a_misused_wiener_floor_refuses(method: str, floor: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _floor_plan(method, floor)


def test_the_built_layer_carries_the_declared_floor() -> None:
    from spectramr.models.generators.kspace_cold_diffusion.dc_layer_factory import (
        build_dc_layer,
        dc_layer_model_kwargs,
    )

    kwargs = dc_layer_model_kwargs({"wiener_floor": "relative"})
    layer = build_dc_layer(DCPlan("wiener_gain", None), dc_weight=1.0, log_scaled=False, **kwargs)
    assert layer.floor == "relative"
    default = build_dc_layer(DCPlan("wiener_gain", None), dc_weight=1.0, log_scaled=False)
    assert default.floor == "absolute"
