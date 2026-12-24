r"""Test-time objectives: what a scoring-time refinement of a model's tissue maps minimises.

A ``TestTimeObjective`` reads the measurement operands of one validation batch (``bind``), scores
a set of maps per sample (``__call__``) and renders the image those maps imply (``render``).
``register_tto_objective`` is the one registry; ``validation.scoring.test_time_optimization.objective``
is a ``Literal`` pinned to it by a test, and the DECLARE witness checks ``required_keys`` against
the keys the arm's model class declares.

``bloch_signal`` is Bloch-parametrised soft data consistency. With :math:`s(u)` the Bloch render of
:math:`u=\log(\rho, T_1, T_2)` at the sample's own protocol, :math:`\varphi_0` the phase of the
SENSE image of the fully acquired centre lines of :math:`y` (fixed; the aliased image of the
undersampled lines would bias the phase), :math:`A = M F C` and the closed-form complex gain
:math:`g=\langle A x, y\rangle/\lVert A x\rVert^2` of :math:`x = s e^{i\varphi_0}`,

.. math::  J_{data}(u) = \lVert M (g A x - y)\rVert^2 / \lVert M y\rVert^2 ,

evaluated by ``create_loss("masked_kspace_l2")`` on the residual. ``g`` absorbs the receiver gain and
the global phase, which the data cannot separate from the maps; it is held constant within a step
(at the optimal ``g`` this is the exact gradient). On single-contrast data this identifies the
rendered image, not :math:`(T_1, T_2)`.

Known approximation: the Bloch layer min-max normalises each render with detached statistics, so
the offset ``vmin`` is not modelled by the gain; background pixels sit near zero and it is small.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Protocol

import torch
import torch.nn as nn

from spectramr.infrastructure.physics.fft_ops import sense_adjoint, sense_forward
from spectramr.models.losses.registry import create_loss

__all__ = [
    "TTO_OBJECTIVES",
    "WEIGHT_OBJECTIVES",
    "BlochSignalObjective",
    "TestTimeObjective",
    "list_tto_objectives",
    "register_tto_objective",
]


class TestTimeObjective(Protocol):
    """What ``TestTimeRefinement`` needs from an objective."""

    __test__ = False  # not a pytest class

    name: ClassVar[str]
    #: Keys of the model's tissue-map dict this objective optimises.
    required_keys: ClassVar[tuple[str, ...]]
    #: Contrast names the objective cannot refine, with the reason, skipped and reported.
    excluded_contrasts: ClassVar[Mapping[str, str]]

    def bind(self, operands: Any, acquisition: Mapping[str, Any], active: torch.Tensor) -> None: ...
    def data_term(self, fields: Mapping[str, torch.Tensor]) -> torch.Tensor: ...
    def render(self, fields: Mapping[str, torch.Tensor]) -> torch.Tensor: ...


TTO_OBJECTIVES: dict[str, type] = {}
#: Weight-space objectives (``kind="weights"``): what a test-time-training strategy minimises.
WEIGHT_OBJECTIVES: dict[str, type] = {}


def _table(kind: str) -> dict[str, type]:
    """The dict of ``kind``, read from the module globals at call time so a test may swap one."""
    tables = {"tissue_map": TTO_OBJECTIVES, "weights": WEIGHT_OBJECTIVES}
    if kind not in tables:
        raise ValueError(f"tto objective kind {kind!r} is not one of {sorted(tables)}.")
    return tables[kind]


def register_tto_objective(name: str, *, kind: str = "tissue_map") -> Callable[[type], type]:
    """Register ``cls`` under ``name`` in the dict of its ``kind``; a duplicate name raises."""
    _table(kind)

    def decorate(cls: type) -> type:
        if name in TTO_OBJECTIVES or name in WEIGHT_OBJECTIVES:
            raise ValueError(f"tto objective {name!r} is already registered.")
        cls.name = name  # type: ignore[attr-defined]
        cls.kind = kind  # type: ignore[attr-defined]
        _table(kind)[name] = cls
        return cls

    return decorate


def list_tto_objectives(kind: str = "tissue_map") -> tuple[str, ...]:
    return tuple(_table(kind))


def _acs_mask(mask: torch.Tensor) -> torch.Tensor:
    """``[N, 1, H, W]``: the contiguous run of acquired lines around the centre, along the last axis.

    The autocalibration band is fully sampled, so its zero-filled SENSE image is alias-free
    (low resolution), unlike the aliased image of the undersampled lines.
    """
    lines = mask.amax(dim=(1, 2)) > 0  # [N, W]
    centre = lines.shape[-1] // 2
    right = torch.cumprod(lines[:, centre:].long(), dim=1)
    left = torch.cumprod(lines[:, :centre].flip(1).long(), dim=1).flip(1)
    run = torch.cat([left, right], dim=1).to(mask.dtype)
    return run[:, None, None, :].expand_as(mask)


@register_tto_objective("bloch_signal")
class BlochSignalObjective:
    """Bloch-signal soft data consistency (see the module docstring)."""

    required_keys: ClassVar[tuple[str, ...]] = ("rho", "t1", "t2")
    excluded_contrasts: ClassVar[Mapping[str, str]] = {
        "T1": "excluded_t1_map_hole: the T1w calibration maps have a hole, so y and C disagree"
    }

    def __init__(self, bloch: nn.Module) -> None:
        self._bloch = bloch
        self._loss = create_loss("masked_kspace_l2")
        self._bound: tuple[Any, ...] | None = None

    def bind(self, operands: Any, acquisition: Mapping[str, Any], active: torch.Tensor) -> None:
        """Read y, the mask, the maps and the SENSE phase once per batch; ``active`` is ``[N]`` bool."""
        mask = operands.mask * active.view(-1, 1, 1, 1).to(operands.mask.dtype)
        acs = _acs_mask(operands.mask) * active.view(-1, 1, 1, 1).to(operands.mask.dtype)
        if not bool(acs.any(dim=(1, 2, 3))[active].all()):
            raise ValueError(
                "bloch_signal takes its phase from the fully acquired centre lines of the "
                "mask, and a slice has none (the line at the centre is not acquired)."
            )
        phase = torch.angle(
            sense_adjoint(operands.y_kspace * acs, operands.coil_maps, acs, normalize=True)
        ).detach()
        y = operands.y_kspace * mask
        scale = y.abs().pow(2).sum(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-12)
        self._bound = (operands, mask, phase, y / scale, scale, dict(acquisition))

    def render(self, fields: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if self._bound is None:
            raise RuntimeError("bloch_signal.render before bind.")
        return self._bloch(tissue_params=dict(fields), metadata=self._bound[5])

    def data_term(self, fields: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """``sum_i J_data,i``: the normalised masked k-space residual of every active sample."""
        if self._bound is None:
            raise RuntimeError("bloch_signal.data_term before bind.")
        operands, mask, phase, y_unit, scale, _ = self._bound
        image = operands.crop(self.render(fields)).float()
        x = torch.polar(image, phase)
        ax = sense_forward(x, operands.coil_maps, mask)
        gain = ((ax.conj() * y_unit * scale).sum(dim=(1, 2, 3), keepdim=True)).detach() / (
            ax.abs().pow(2).sum(dim=(1, 2, 3), keepdim=True).detach().clamp_min(1e-12)
        )
        weights = mask.expand_as(ax).sum() * 2.0
        mean = self._loss(gain * ax / scale, y_unit, loss_mask=mask)
        return mean * weights.clamp_min(1.0)
