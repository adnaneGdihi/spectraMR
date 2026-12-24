r"""A classical reconstruction in the seat of a k-space backbone.

The cold-diffusion generator hands its backbone the rung's k-space, the rung mask and the
coil maps. This backbone has no weights: it solves a regularised SENSE problem on that
measurement with FISTA (:class:`~spectramr.infrastructure.physics.mbir.FISTAMBIRSolver`,
the one FISTA owner) and returns the multi-coil k-space of the solution,

.. math::

    \hat k = F S \hat x, \qquad
    \hat x = \arg\min_x \tfrac12\lVert M F S x - y\rVert_2^2 + \lambda R(x).

The method is chosen in the config: ``classical_regularization`` selects :math:`R`
(``none`` is SENSE least squares, ``wavelet`` is L1-wavelet compressed sensing,
``identity`` an L1 penalty on the image, ``tv`` the solver's total-variation step), and
:math:`\lambda`, the iteration count, the step and the wavelet are all declared there.
The coil maps arrive as the ``smaps`` keyword, the same tensor the generator's SENSE
projector reads.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.data.normalization.kspace_log import compress_kspace_log, decompress_kspace_log
from spectramr.infrastructure.physics.mbir import REGULARIZATIONS, FISTAMBIRSolver
from spectramr.infrastructure.physics.multicoil_ei_operator import MulticoilEIOperator
from spectramr.infrastructure.physics.wavelet_ops import WAVELET_FILTERS, OrthogonalWavelet2D
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

__all__ = [
    "CLASSICAL_KNOBS",
    "CLASSICAL_REGULARIZATIONS",
    "ClassicalSenseBackbone",
    "classical_knob_defects",
]

#: ``classical_regularization`` values: ``none`` (least squares) plus the solver's own set.
CLASSICAL_REGULARIZATIONS: tuple[str, ...] = ("none", *REGULARIZATIONS)
#: Every model_kwargs key this backbone reads. The first three are always required.
CLASSICAL_KNOBS: tuple[str, ...] = (
    "classical_regularization",
    "classical_lambda",
    "classical_num_iterations",
    "classical_step_size",
    "classical_wavelet",
    "classical_levels",
)
_WAVELET_KNOBS = ("classical_wavelet", "classical_levels")


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def classical_knob_defects(kw: Mapping[str, Any]) -> list[str]:
    """Why the declared ``classical_*`` knobs cannot build a solver; empty when they can.

    Nothing has a default: a misspelled key would otherwise solve at a value nobody chose.
    A knob the chosen method does not read is a defect too, so an arm never advertises a
    wavelet under ``tv`` or a penalty weight under ``none``.
    """
    defects: list[str] = []
    reg = kw.get("classical_regularization")
    if reg not in CLASSICAL_REGULARIZATIONS:
        return [
            f"classical_regularization must be one of {list(CLASSICAL_REGULARIZATIONS)}, "
            f"got {reg!r}."
        ]
    iterations = kw.get("classical_num_iterations")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        defects.append(f"classical_num_iterations must be a positive integer, got {iterations!r}.")
    lam = kw.get("classical_lambda")
    if reg == "none":
        if lam not in (None, 0, 0.0):
            defects.append(
                f"classical_lambda={lam!r} is not read under classical_regularization: none "
                "(least squares has no penalty). Remove it or choose a regulariser."
            )
    elif not _is_number(lam) or lam <= 0:
        defects.append(
            f"classical_regularization: {reg} needs classical_lambda > 0, got {lam!r}; "
            "for no penalty declare classical_regularization: none."
        )
    step = kw.get("classical_step_size")
    if step is not None and (not _is_number(step) or step <= 0):
        defects.append(
            f"classical_step_size must be null (exactly 1/L) or a positive number, got {step!r}."
        )
    declared_wavelet = [k for k in _WAVELET_KNOBS if kw.get(k) is not None]
    if reg == "wavelet":
        wavelet, levels = kw.get("classical_wavelet"), kw.get("classical_levels")
        if wavelet not in WAVELET_FILTERS:
            defects.append(
                f"classical_wavelet must be one of {sorted(WAVELET_FILTERS)}, got {wavelet!r}."
            )
        if isinstance(levels, bool) or not isinstance(levels, int) or levels < 1:
            defects.append(f"classical_levels must be a positive integer, got {levels!r}.")
    elif declared_wavelet:
        defects.append(
            f"{declared_wavelet} are read only under classical_regularization: wavelet "
            f"(got {reg!r}). Remove them."
        )
    return defects


def _interleaved(x: torch.Tensor) -> torch.Tensor:
    """Complex ``[B, C, H, W]`` -> real ``[B, 2C, H, W]``, real/imag interleaved."""
    return torch.view_as_real(x).movedim(-1, 2).flatten(1, 2)


def _complex(x: torch.Tensor) -> torch.Tensor:
    """Real/imag-interleaved ``[B, 2C, H, W]`` -> complex ``[B, C, H, W]``."""
    b, c, h, w = x.shape
    return torch.view_as_complex(x.reshape(b, c // 2, 2, h, w).movedim(2, -1).contiguous())


@register_model(
    name="classical_sense",
    training_mode="diffusion",
    spatial_dims=(2,),
    input_domain="kspace",
    output_domain="kspace",
    accepts_complex=False,
    expects_real_imag_interleaved=True,
)
class ClassicalSenseBackbone(nn.Module, IGenerator):
    """Regularised SENSE by FISTA on the rung measurement; returns multi-coil k-space.

    Args:
        out_channels: real channels of the predicted field (two per coil); the leading
            ``out_channels`` input channels are the measured field.
        kspace_log_scaled: whether that field is ``log1p``-compressed in magnitude. The
            solve is linear-domain physics, so a compressed field is expanded first and
            the prediction compressed again.
        knobs: the arm's ``classical_*`` model_kwargs (:data:`CLASSICAL_KNOBS`).

    Raises:
        ValueError: on any defect :func:`classical_knob_defects` reports.
    """

    #: No weights: the run is graded without training.
    parameter_free: ClassVar[bool] = True

    def __init__(
        self, out_channels: int, *, kspace_log_scaled: bool | None, knobs: Mapping[str, Any]
    ) -> None:
        super().__init__()
        if out_channels < 2 or out_channels % 2:
            raise ValueError(
                "backbone_type='classical_sense' predicts complex coils, real/imag "
                f"interleaved: out_channels must be even, got {out_channels}."
            )
        if kspace_log_scaled is None:
            raise ValueError(
                "backbone_type='classical_sense' solves in linear k-space and was not told "
                "whether its input is log1p-compressed; pass kspace_log_scaled."
            )
        defects = classical_knob_defects(knobs)
        if defects:
            raise ValueError("backbone_type='classical_sense': " + " ".join(defects))
        self.out_channels = int(out_channels)
        self.kspace_log_scaled = bool(kspace_log_scaled)
        reg = knobs["classical_regularization"]
        self.method = str(reg)
        # Least squares is the identity penalty at weight zero: the prox is then the identity.
        self.regularization = "identity" if reg == "none" else str(reg)
        self.lambda_reg = 0.0 if reg == "none" else float(knobs["classical_lambda"])
        self.num_iterations = int(knobs["classical_num_iterations"])
        step = knobs.get("classical_step_size")
        self.step_size = None if step is None else float(step)
        self.transform = (
            OrthogonalWavelet2D(knobs["classical_wavelet"], int(knobs["classical_levels"]))
            if reg == "wavelet"
            else None
        )

    @property
    def solver_record(self) -> dict[str, Any]:
        """What the run solved, stamped into provenance beside the parameter count."""
        record: dict[str, Any] = {
            "solver": "fista",
            "objective": "0.5*||M F S x - y||^2 + lambda*R(x)",
            "regularization": self.method,
            "lambda_reg": self.lambda_reg,
            "lambda_policy": "fixed",
            "num_iterations": self.num_iterations,
            "step_size": "1/L, L = max_r sum_c |S_c(r)|^2"
            if self.step_size is None
            else self.step_size,
        }
        if self.transform is not None:
            record["wavelet"] = self.transform.wavelet
            record["levels"] = self.transform.levels
        return record

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor | None = None,
        *,
        mask: torch.Tensor | None = None,
        smaps: torch.Tensor | None = None,
        **_: Any,
    ) -> torch.Tensor:
        """``x`` leads with the measured field ``[B, out_channels, H, W]``; returns the same shape."""
        if mask is None or smaps is None:
            missing = "mask" if mask is None else "smaps"
            raise ValueError(
                f"backbone_type='classical_sense' needs the rung mask and the coil maps; "
                f"no `{missing}` reached forward()."
            )
        field = x[:, : self.out_channels].float()
        if self.kspace_log_scaled:
            field = decompress_kspace_log(field, channel_dim=1)
        maps = smaps if torch.is_complex(smaps) else _complex(smaps.float())
        maps = maps.to(torch.complex64)
        support = (mask.real if torch.is_complex(mask) else mask).float()
        if support.shape[1] != 1:
            support = support.amax(dim=1, keepdim=True)
        where = "at the classical_sense backbone"
        with torch.autocast(device_type=x.device.type, enabled=False):
            measured = MulticoilEIOperator(maps, support, where=where)
            solver = FISTAMBIRSolver(
                measured,
                num_iterations=self.num_iterations,
                lambda_reg=self.lambda_reg,
                step_size=self.step_size,
                regularization=self.regularization,
                wavelet=self.transform,
                lipschitz=measured.lipschitz_bound(),
            )
            image = solver(
                adjoint_measurement=measured.adjoint(_complex(field).to(torch.complex64))
            )
            # F S x on every bin: the same operator with nothing masked.
            full = MulticoilEIOperator(maps, torch.ones_like(support), where=where)
            kspace = _interleaved(full.forward(image))
        if self.kspace_log_scaled:
            kspace = compress_kspace_log(kspace, channel_dim=1)
        return kspace.to(x.dtype)

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return (input_shape[0], self.out_channels, *input_shape[2:])

    @property
    def name(self) -> str:
        return "ClassicalSense"

    def get_parameter_count(self) -> int:
        return 0

    def generate(self, z: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Generation wrapper to satisfy IGenerator."""
        return self.forward(z, **kwargs)
