"""Every Sim2Rank degradation of every source is reachable through ``sim2rank_degradation``.

The operations are enumerated from the upstream tables, so an operation added upstream that the
plane cannot run turns :func:`test_every_operation_is_reached` red. The q-map operations are the
named refusals.
"""

from __future__ import annotations

import logging
import pickle
from functools import partial
from typing import Any

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.config.schemas import severity_axes
from spectramr.core.metrics.meta_evaluation.simulator import DEGRADATION_LIBRARY
from spectramr.data.plane.draws import draw_scope
from spectramr.data.plane.project.sim2rank_degradation import Sim2RankDegradationTransform
from spectramr.infrastructure.physics.degradations.geometry import AcquisitionMode
from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
from spectramr.infrastructure.physics.degradations.registry_queries import is_phase_only
from spectramr.infrastructure.physics.degradations.spec import Requirement

# run_seed=0 draws what an unseeded stage drew.
_Sim2Rank = partial(Sim2RankDegradationTransform, run_seed=0)


def _upstream() -> dict[str, set[str]]:
    return {
        "physics_registry": set(DEGRADATION_REGISTRY),
        "twin_native": set(severity_axes.NATIVE_DEGRADATION_AXES),
        "core_library": set(DEGRADATION_LIBRARY),
    }


ALL_OPS = sorted((s, a) for s, axes in _upstream().items() for a in axes)


def _phantom(channels: int = 1, complex_: bool = False) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(48.0), torch.arange(48.0), indexing="ij")
    disc = (((yy - 24) ** 2 + (xx - 24) ** 2) < 225).float()
    img = 0.2 + disc + 0.1 * torch.sin(xx / 3.0) * disc
    img = img[None, :, :, None].expand(channels, -1, -1, -1).contiguous()
    return torch.polar(img, torch.full_like(img, 0.3)) if complex_ else img


def _case(source: str, axis: str) -> tuple[torch.Tensor, dict, dict]:
    """``(input, transform kwargs, extra subject images)`` matching what ``axis`` needs."""
    if source != "physics_registry":
        return _phantom(), {}, {}
    spec = DEGRADATION_REGISTRY[axis]
    if Requirement.MULTICOIL in spec.requires:
        return _phantom(channels=4, complex_=True), {}, {}
    if Requirement.QMAPS in spec.requires:
        t1 = 800.0 + 600.0 * _phantom()
        maps = {"t1_map": t1, "t2_map": t1 / 10.0, "pd_map": _phantom()}
        names = {"t1": "t1_map", "pd": "pd_map"}
        kwargs: dict = {"input_keys": {"qmaps": names}}
        if axis == "field_contrast":
            kwargs["input_keys"] = {"qmaps": {"t1": "t1_map", "t2": "t2_map"}}
        else:
            kwargs["axis_kwargs"] = {"ti_ms": 500.0}
        return _phantom(), kwargs, maps
    return _phantom(complex_=is_phase_only(axis)), {}, {}


def _subject(x: torch.Tensor, extra: dict) -> tio.Subject:
    images = {k: tio.ScalarImage(tensor=v.clone()) for k, v in extra.items()}
    return tio.Subject(input=tio.ScalarImage(tensor=x.clone()), file_id="f0", **images)


#: The plane serves no subject-image input, which these two registry operations read.
_NEEDS_QMAPS = {"field_contrast", "imperfect_inversion"}


def _documented_refusal(source: str, axis: str, exc: Exception) -> bool:
    """A q-map axis is refused by name; one without a slice kernel quotes the registry's reason."""
    if source != "physics_registry":
        return False
    if axis in _NEEDS_QMAPS:
        return "input_keys" in str(exc) and "not served on the plane" in str(exc)
    detail = DEGRADATION_REGISTRY[axis].unsupported_detail.get(AcquisitionMode.SLICE_2D)
    return bool(detail) and detail in str(exc)


def _unreached(source: str, axis: str) -> str | None:
    """``None`` when ``(source, axis)`` runs as the contract says or is a documented refusal."""
    x, kwargs, extra = _case(source, axis)

    def run(theta: float) -> torch.Tensor:
        t = _Sim2Rank(
            source=source, axis=axis, theta=theta, phase_encode_axis=-2, run_seed=3, **kwargs
        )
        with draw_scope("s2r", seed=0):
            return t(_subject(x, extra))["input"].data

    try:
        y, y_again, y0 = run(0.7), run(0.7), run(0.0)
    except Exception as exc:  # the reason is the finding
        return None if _documented_refusal(source, axis, exc) else f"raised {exc!r}"
    if y.shape != x.shape or y.dtype != x.dtype:
        return f"returned {tuple(y.shape)} {y.dtype} for {tuple(x.shape)} {x.dtype}"
    if not bool(torch.isfinite(torch.view_as_real(y) if y.is_complex() else y).all()):
        return "non-finite output"
    if not torch.equal(y, y_again):
        return "not reproducible at a fixed seed"
    if torch.equal(y, y0):
        return "theta=0.7 equals theta=0"
    return None




@pytest.mark.parametrize(("source", "axis"), ALL_OPS)
def test_every_operation_is_reached(source: str, axis: str) -> None:
    logging.disable(logging.WARNING)
    try:
        assert _unreached(source, axis) is None
    finally:
        logging.disable(logging.NOTSET)












@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"source": "physics"}, "unknown source"),
        ({"source": "core_library", "axis": "rician"}, "no operation .rician."),
        ({"source": "twin_native", "axis": "rician"}, "no operation .rician."),
        ({"source": "core_library", "axis": "motion", "axis_kwargs": {"x": 1}}, "takes no"),
        ({"source": "twin_native", "axis": "motion", "axis_kwargs": {"enable_b0": True}}, "owns"),
        ({"input_keys": {"t1": "k"}}, "not served on the plane"),
        ({"axis": "field_contrast", "input_keys": {"qmaps": {"t9": "k"}}}, "not served on the plane"),
    ],
)
def test_bad_source_knobs_raise(kwargs: dict, match: str) -> None:
    base: dict[str, Any] = {"axis": "rician", "theta": 0.5, "phase_encode_axis": -2}
    with pytest.raises(ValueError, match=match), draw_scope("s2r", seed=0):
        _Sim2Rank(**{**base, **kwargs})(_subject(_phantom(), {}))


def test_same_name_in_two_sources_is_two_operations() -> None:
    x = _phantom()
    with draw_scope("s2r", seed=0):
        outs = [
            _Sim2Rank(
                source=s, axis="motion", theta=0.7, phase_encode_axis=-2
            )(_subject(x, {}))["input"].data
            for s in ("twin_native", "core_library")
        ]
    assert not torch.equal(outs[0], outs[1])


def test_twin_kwargs_reach_the_twin() -> None:
    x = _phantom()

    def run(strength: float) -> torch.Tensor:
        t = _Sim2Rank(
            source="twin_native",
            axis="b1",
            theta=0.6,
            phase_encode_axis=-2,
            run_seed=4,
            axis_kwargs={"b1_strength": strength},
        )
        with draw_scope("s2r", seed=0):
            return t(_subject(x, {}))["input"].data

    assert (run(0.9) - x).abs().mean() > (run(0.01) - x).abs().mean()


def test_a_pickled_transform_reproduces() -> None:
    t = _Sim2Rank(
        source="twin_native", axis="motion", theta=0.6, phase_encode_axis=-2, run_seed=4
    )
    x = _phantom()
    with draw_scope("s2r", seed=0):
        first = t(_subject(x, {}))["input"].data
    clone = pickle.loads(pickle.dumps(t))
    with draw_scope("s2r", seed=0):
        assert torch.equal(clone(_subject(x, {}))["input"].data, first)
