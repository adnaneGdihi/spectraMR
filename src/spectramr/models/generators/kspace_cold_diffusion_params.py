"""The typed ``model_kwargs`` of ``KSpaceColdDiffusionGenerator``.

One model, split by concern across the ``kspace_cold_diffusion_params_*`` modules. The constructor
validates its ``**kwargs`` through it on entry, so a declared value of the wrong type is refused
at build. The fields are what the constructor reads or drops for every backbone; a
backbone's own knobs ride as extras.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import ConfigDict

from spectramr.models.generators.kspace_cold_diffusion_params_network import (
    BridgeFields,
    NetworkFields,
)
from spectramr.models.generators.kspace_cold_diffusion_params_physics import (
    AccelerationFields,
    DCFields,
    GeometryFields,
)
from spectramr.models.generators.kspace_cold_diffusion_params_reverse import (
    OutputFields,
    ReverseFields,
    SamplerFields,
)

__all__ = ["KSpaceColdDiffusionParams", "validate_generator_kwargs"]


class KSpaceColdDiffusionParams(
    ReverseFields,
    SamplerFields,
    OutputFields,
    GeometryFields,
    DCFields,
    AccelerationFields,
    NetworkFields,
    BridgeFields,
):
    """Every generator-owned ``model_kwargs`` key, typed; extras are the active backbone's."""

    model_config = ConfigDict(extra="allow", frozen=True, protected_namespaces=())


def validate_generator_kwargs(kwargs: Mapping[str, Any]) -> None:
    """Refuse a generator-owned key declared with a value of the wrong type."""
    KSpaceColdDiffusionParams.model_validate(dict(kwargs))
