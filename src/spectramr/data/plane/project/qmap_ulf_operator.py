"""``SimulateULFFromQMaps`` as a Rust stage (``transforms::project::qmap_ulf``); both validate the options through
``stage_common.stage_options``. The operator constants the owner leaves at their defaults (flip
angle, thermal scale, the EMI tones) are read from ``DifferentiableULFForwardOperator``'s signature.
The thermal normals and the tone phases are drawn per sample from Philox streams keyed as the
owner's generator, so they match in distribution only; given the owner's draws the render agrees
within the FFT tolerance."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.stage_common.stage_options import qmap_ulf_options
from spectramr.infrastructure.physics.ulf_forward_operator import (
    DifferentiableULFForwardOperator,
)

_OPTIONS = (
    "b0_source",
    "b0_target",
    "rho_map",
    "t1_map",
    "t2_map",
    "output_image",
    "render_target",
    "target_image",
    "beta",
    "gamma_t2",
    "tr",
    "te",
    "enable_noise",
    "enable_emi",
    "enable_gnl",
    "enable_maxwell",
    "run_seed",
)
_OPERATOR = inspect.signature(DifferentiableULFForwardOperator).parameters


@register_transform(
    "simulate_ulf_from_qmaps",
    randomness="per_sample_seeded",
    placement="declared",
    produces=("input", "target"),
    requires=("t1", "t2", "pd"),
)
class SimulateULFFromQMaps(NativeStage, Transform):
    _plane_stage = "SimulateULFFromQMaps"

    def __init__(
        self,
        b0_source: float,
        b0_target: float = 0.064,
        rho_map: str = "pd",
        t1_map: str = "t1",
        t2_map: str = "t2",
        output_image: str = "input",
        render_target: bool = True,
        target_image: str = "target",
        beta: float = 0.35,
        gamma_t2: float = 0.05,
        tr: float = 500.0,
        te: float = 14.0,
        enable_noise: bool = True,
        enable_emi: bool = True,
        enable_gnl: bool = False,
        enable_maxwell: bool = False,
        run_seed: int | None = None,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        copy: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(include=include, exclude=exclude, copy=copy, **kwargs)
        declared = qmap_ulf_options(
            b0_source, b0_target, rho_map, t1_map, t2_map, output_image, render_target,
            target_image, beta, gamma_t2, tr, te, enable_noise, enable_emi, enable_gnl,
            enable_maxwell, run_seed,
        )  # fmt: skip
        for name in _OPTIONS:
            setattr(self, name, declared[name])
        self._alpha = float(_OPERATOR["alpha"].default)
        self._thermal_scale = float(_OPERATOR["thermal_scale"].default)
        self._emi_frequencies = [float(f) for f in _OPERATOR["emi_frequencies"].default]
        self._emi_amplitudes = [float(a) for a in _OPERATOR["emi_amplitudes"].default]
        # The transform passes neither gz nor a slice offset, so the owner's Maxwell phase is 0.
        self._maxwell_is_zero = (
            _OPERATOR["gz"].default == 0.0 and _OPERATOR["slice_offset_m"].default == 0.0
        )

    def _plane_options(self) -> dict[str, object]:
        options = {name: getattr(self, name) for name in _OPTIONS}
        options.update(
            alpha=self._alpha,
            thermal_scale=self._thermal_scale,
            emi_frequencies=self._emi_frequencies,
            emi_amplitudes=self._emi_amplitudes,
            maxwell_is_zero=bool(self._maxwell_is_zero),
        )
        return options
