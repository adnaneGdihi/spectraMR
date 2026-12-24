"""The validation twin: a degradation-only digital twin applied to the loaded validation input.

``validation.gates.held_out_twin`` (VALIDATION_TWIN) serves strategies whose validation scores
the input the loader delivered. :class:`ValidationTwinAdapter` corrupts that input at each
declared level, keeping its dtype and layout, and the seam scores the substituted batch. The
input layout is read from one validation batch before training (the startup peek), so a twin
the data cannot carry is refused in seconds rather than at the first validation pass.

The corruption domain is the one the loader serves (``loader_serves_kspace``), not a knob.
An image is corrupted as it stands; k-space is corrupted on its acquired samples through
``measurement_corruption.corrupt_kspace``, which admits only additive measurement axes.
A magnitude image restricts the twin to the axes that act on a magnitude. Every k-space step
runs through ``fft2c``/``ifft2c``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.config.schemas.enums import TwinDomain
from spectramr.config.schemas.enums import TwinSeverityAxis as Axis
from spectramr.config.schemas.held_out import NOMINAL_TWIN_LEVEL
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.digital_twin.provider import TwinProvider, in_plane_size
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.measurement_corruption import (
    COMPLEX_LAYOUT,
    DOMAIN_CORRUPTERS,
    MAGNITUDE_AXES,
    MAGNITUDE_LAYOUT,
    acquired_support,
    from_complex,
    to_complex,
)
from spectramr.infrastructure.physics.severity_scaling import (
    scalable_axes,
    severity_bound_violation,
)
from spectramr.infrastructure.training.strategies.simulator_builder import ConfigTwinBuild
from spectramr.infrastructure.training.twin_domain import (
    kspace_twin_blocker,
    refuse_layout,
    twin_domain,
    twin_stages,
)
from spectramr.infrastructure.training.utils.held_out_severity import declared_validation_twin

__all__ = [
    "TwinFeed",
    "ValidationTwinAdapter",
    "agree_across_ranks",
    "build_validation_twin",
    "resolve_coil_mode",
    "validation_twin_blocker",
]

#: Base seed of the twin's draws, offset by the batch index; apart from the step's own
#: validation draws (``fixed_validation_draws``), so the two never share a stream.
TWIN_DRAW_SEED = 1 << 20
#: What a level's noise is referenced to and which samples it touches, per domain.
_REFERENCE = {
    TwinDomain.IMAGE: ("full", "image_rms"),
    TwinDomain.KSPACE: ("acquired", "acquired_kspace_rms"),
}


def validation_twin_blocker(config: Any) -> str | None:
    """Why the declared validation twin cannot corrupt this arm's loaded input, else None."""
    held = declared_validation_twin(config)
    if held is None:
        return None
    if twin_domain(config) is TwinDomain.KSPACE:
        why = kspace_twin_blocker(config, held.twin)
        if why is not None:
            return why
    elif str(config.model.input_type) == "kspace":
        return (
            "model.input_type is kspace but the loader serves an image: motion and B0 do not "
            "commute with sampling, so an image-domain twin cannot stand in for the acquisition"
        )
    top = max(held.levels)
    if top <= NOMINAL_TWIN_LEVEL:
        return None
    axes = scalable_axes(DigitalTwinSimulator, held.twin)
    return severity_bound_violation(DigitalTwinSimulator, held.twin, axes, top)


def resolve_coil_mode(x: torch.Tensor, coil_maps: torch.Tensor | None) -> str:
    """``single_channel``, ``coil_maps`` (several coils with maps) or ``channels_without_maps``."""
    if x.ndim < 2 or int(x.shape[1]) == 1:
        return "single_channel"
    return "coil_maps" if coil_maps is not None else "channels_without_maps"


@dataclass(frozen=True)
class TwinFeed:
    """What a validation-twin level needs from the seam for one batch."""

    #: The input the loader delivered, before the strategy unpacks it.
    raw_input: torch.Tensor
    batch_idx: int
    #: Runs the batch's validation step with the loaded input replaced.
    step_with_input: Callable[[torch.Tensor], Mapping[str, Any]]


class ValidationTwinAdapter:
    """Corrupt the loaded validation input with a degradation-only twin at a level.

    ``twins`` holds one twin per in-plane size, built on first sight.
    Level 1.0 is the nominal twin; a level ``s > 1`` scales every axis in ``axes`` by ``s``.
    """

    def __init__(
        self,
        twins: TwinProvider,
        axes: tuple[Axis, ...],
        *,
        layout: str,
        coil_mode: str,
        domain: TwinDomain = TwinDomain.IMAGE,
    ) -> None:
        self._twins = twins
        self.axes = axes
        self.layout = layout
        self.coil_mode = coil_mode
        self.domain = domain
        #: Mean acquired fraction of the peeked batch (k-space only); set by the peek.
        self.peek_acquired_fraction: float | None = None

    def corrupt(self, raw_input: torch.Tensor, level: float, *, batch_idx: int) -> torch.Tensor:
        """``raw_input`` through the twin at ``level``, in the dtype and layout it came in.

        The draws are pinned to ``batch_idx`` and leave the caller's RNG untouched, so every
        level of a batch sees one realisation, and every pass sees the same one.
        """
        if (self.layout == COMPLEX_LAYOUT) != torch.is_complex(raw_input):
            raise RuntimeError(
                f"validation twin: the startup peek read {self.layout} input, but this batch "
                f"is {raw_input.dtype}; the validation set mixes input layouts"
            )
        x = raw_input
        volume = x.ndim == 5
        if volume:  # the loader's (B, C, H, W, D): each slice is one 2-D sample
            b, c, h, w, d = x.shape
            x = x.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)
        x = to_complex(x, self.layout)
        twin = self._twins.for_size(in_plane_size(x))
        held = (
            nullcontext()
            if level == NOMINAL_TWIN_LEVEL
            else twin.at_severity(dict.fromkeys(self.axes, float(level)))
        )

        def apply(image: torch.Tensor) -> torch.Tensor:
            corrupted, _marker, _clean = twin(
                image, degradation_only=True, seed=TWIN_DRAW_SEED + int(batch_idx)
            )
            return corrupted

        with held:
            corrupted = from_complex(DOMAIN_CORRUPTERS[self.domain](x, apply), self.layout)
        if volume:
            corrupted = corrupted.reshape(b, d, *corrupted.shape[1:]).permute(0, 2, 3, 4, 1)
        return corrupted.to(raw_input.dtype)

    def provenance(self) -> dict[str, Any]:
        support, noise_reference = _REFERENCE[self.domain]
        return {
            "domain": str(self.domain),
            "layout": self.layout,
            "coil_mode": self.coil_mode,
            "axes": [str(a) for a in self.axes],
            "support": support,
            "noise_reference": noise_reference,
            "peek_acquired_fraction": self.peek_acquired_fraction,
        }


def build_validation_twin(
    strategy: Any,
    config: Any,
    device: torch.device,
    raw_input: torch.Tensor,
    coil_maps: torch.Tensor | None,
) -> ValidationTwinAdapter | None:
    """Check the declared twin against one loaded validation batch and build its adapter.

    Called once before training (the startup peek) on the batch as loaded, before the
    validation preprocessing interleaves complex channels or pads. The twin is built for
    that batch's size and run once at the highest level, so a twin that cannot carry the
    batch fails here. Raises on an input the twin cannot carry; returns None when no
    validation twin is declared.
    """
    held = declared_validation_twin(config)
    if held is None:
        return None
    name = type(strategy).__name__
    if getattr(strategy, "validation_reads_context_measurement", False):
        raise ConfigurationError(
            f"validation twin: {name} reads its measurement from the batch context, so a "
            "corrupted input tensor would be ignored"
        )
    measures_loaded = getattr(type(strategy), "dc_measures_loaded_input", False)
    if getattr(strategy, "dc_layer", None) is not None and not measures_loaded:
        raise ConfigurationError(
            f"validation twin: {name}'s generator carries a data-consistency layer, which "
            "re-imposes the batch's uncorrupted measurement on the corrupted input"
        )
    domain = twin_domain(config)
    layout = refuse_layout(config, domain, raw_input)
    coil_mode = resolve_coil_mode(raw_input, coil_maps)
    stages = twin_stages(held.twin)
    if layout == MAGNITUDE_LAYOUT:
        phase_borne = [s for s in stages if s not in {str(a) for a in MAGNITUDE_AXES}]
        if phase_borne:
            raise ConfigurationError(
                f"validation twin: the loaded input is a magnitude image, and {phase_borne} "
                "act through phase; enable only "
                f"{sorted(str(a) for a in MAGNITUDE_AXES)} for this arm"
            )
    if "b1" in stages and coil_mode == "channels_without_maps":
        raise ConfigurationError(
            f"validation twin: the loaded input has {int(raw_input.shape[1])} channels and "
            "no coil maps, so the channels may be contrasts rather than coils; disable b1 "
            "or load coil maps"
        )
    dt = held.twin
    adapter = ValidationTwinAdapter(
        TwinProvider(ConfigTwinBuild(dt, config, device)),
        scalable_axes(DigitalTwinSimulator, dt),
        layout=layout,
        coil_mode=coil_mode,
        domain=domain,
    )
    if domain is TwinDomain.KSPACE:
        _support, fraction = acquired_support(to_complex(raw_input, layout))
        adapter.peek_acquired_fraction = float(fraction.mean())  # once, at the peek
    adapter.corrupt(raw_input, max(held.levels), batch_idx=0)
    return adapter


def agree_across_ranks(error: BaseException | None, adapter: Any) -> None:
    """Raise on every rank when any rank's peek refused, or when ranks read different layouts.

    Each rank peeks its own validation shard, so a refusal or an input layout can differ by
    rank; deciding collectively keeps every rank on the same side of the next collective.
    """
    import torch.distributed as dist

    local = (
        None if error is None else f"{type(error).__name__}: {error}",
        None if adapter is None else adapter.layout,
    )
    verdicts: list[Any] = [local]
    if dist.is_available() and dist.is_initialized():
        from spectramr.core.parallel_groups import dp_group, dp_world_size

        verdicts = [None] * dp_world_size()
        dist.all_gather_object(verdicts, local, group=dp_group())
    refused = [f"rank {r}: {why}" for r, (why, _mode) in enumerate(verdicts) if why]
    if refused:
        raise ConfigurationError(
            "validation twin refused at the startup peek: " + "; ".join(refused)
        ) from error
    layouts = sorted({layout for _why, layout in verdicts})
    if len(layouts) > 1:
        raise ConfigurationError(
            f"validation twin: the ranks' validation shards load different input layouts {layouts}"
        )
