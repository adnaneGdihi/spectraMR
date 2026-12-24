"""Scan values reach the parameters that need them, from the data block alone."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
from spectramr.models.generators.classical_recon import ClassicalRecon
from spectramr.models.generators.classical_recon_scan import scan_values, with_scan_parameters

solvers = pytest.importorskip("spectramr_io.solvers")


def _config(model_kwargs: dict, **defaults) -> SimpleNamespace:
    block = SimpleNamespace(enabled=True, source="yaml_inline", defaults=defaults)
    return SimpleNamespace(
        model=SimpleNamespace(model_type="classical_recon", model_kwargs=model_kwargs),
        data=SimpleNamespace(acquisition_metadata=block),
    )


@pytest.mark.parametrize(
    ("method", "scan", "own", "want"),
    [
        ("t1_vfa", {"FA": [3, 20], "TR": 15.0}, {}, {"tr": 15.0}),
        ("t1_vfa", {"FA": [3, 20], "TR": "15.0"}, {}, {"tr": 15.0}),
        (
            "b1_dam",
            {"FA": [60, 120]},
            {"noise_sigma": 2.0},
            {"flip_angle": 60.0, "noise_sigma": 2.0},
        ),
        (
            "b1_afi",
            {"FA": [60, 60], "TR": [20, 100]},
            {"noise_sigma": 2.0},
            {"flip_angle": 60.0, "tr1": 20.0, "tr2": 100.0, "noise_sigma": 2.0},
        ),
        ("t2_loglin", {"TE": [10, 20], "TR": 2000.0}, {}, {}),
    ],
)
def test_the_built_model_holds_the_blocks_values(method, scan, own, want) -> None:
    config = _config({"method": method, "solver_params": own}, **scan)
    kwargs = resolve_generator_kwargs(config, model_cls=ClassicalRecon)
    assert ClassicalRecon(**kwargs).params == want


@pytest.mark.parametrize(
    ("method", "scan", "own", "says"),
    [
        ("t1_vfa", {"FA": [3, 20], "TR": 15.0}, {"tr": 15.0}, "state it there"),
        ("t1_vfa", {"FA": [3, 20]}, {}, r"needs .*defaults\.TR"),
        ("t1_vfa", {"FA": [3, 20], "TR": [15.0, 20.0]}, {}, r"needs .*defaults\.TR"),
        ("b1_dam", {"FA": [60, 110]}, {}, r"\[60\.0, 120\.0\], got"),
        ("b1_dam", {"FA": [120, 60]}, {}, "got"),
        ("b1_afi", {"FA": [60, 60], "TR": 20.0}, {}, "two values"),
        ("b1_afi", {"FA": [60, 30], "TR": [20, 100]}, {}, "got"),
    ],
)
def test_planted_values_that_do_not_fit_the_method(method, scan, own, says) -> None:
    stated = scan_values(_config({}, **scan).data)
    with pytest.raises(ValueError, match=says):
        with_scan_parameters(solvers.solver_meta(method), own, stated)


@pytest.mark.parametrize(
    "planted",
    [{"TR": 0.0066}, {"TE": [0.01, 0.02]}, {"TI": [0.1, 3.0]}, {"FA": [0.05, 0.35]}],
)
def test_planted_seconds_and_radians(planted) -> None:
    with pytest.raises(ValueError, match="state it in"):
        scan_values(_config({}, **planted).data)


def test_values_that_are_arrays_only_are_not_handed_over() -> None:
    config = _config({"method": "t2_loglin"}, TE=[10.0, 20.0], TI=[50.0, 400.0])
    assert "scan_values" not in resolve_generator_kwargs(config, model_cls=ClassicalRecon)


def test_no_block_states_nothing_and_a_yaml_key_is_refused() -> None:
    assert scan_values(SimpleNamespace()) == {}
    assert scan_values(_config({}, TI=-1.0).data) == {"TI": [-1.0]}
    with pytest.raises(ValueError, match="framework-owned"):
        resolve_generator_kwargs(_config({"scan_values": {}}), model_cls=ClassicalRecon)
