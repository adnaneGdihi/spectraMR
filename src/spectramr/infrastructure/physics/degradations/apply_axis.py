"""The one owner of applying a registry axis from a master seed: seed derivation and domain."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from spectramr.infrastructure.physics.degradations import registry
from spectramr.infrastructure.physics.degradations.domain_match import match_input_domain

if TYPE_CHECKING:
    from spectramr.infrastructure.physics.degradations.geometry import AcquisitionGeometry
    from spectramr.infrastructure.physics.scanner_profile import ScannerProfile

__all__ = ["MASTER_SEED_BOUND", "apply_registry_axis", "fresh_master_seed"]

MASTER_SEED_BOUND = 2**31 - 1


def fresh_master_seed() -> int:
    """A master seed from the global RNG, drawn on CPU so a CUDA caller never syncs."""
    return int(torch.randint(0, MASTER_SEED_BOUND, (1,), device="cpu").item())


def apply_registry_axis(
    axis: str,
    x: torch.Tensor,
    theta: float,
    master_seed: int,
    *,
    geometry: AcquisitionGeometry | None = None,
    profile: ScannerProfile | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """``axis`` at ``theta`` on ``x``, seeded ``derive_axis_seed(master_seed, axis)``.

    The output is in the domain of ``x`` (:func:`match_input_domain`), so a real magnitude
    stays real and a complex input keeps its phase.
    """
    # Called through the module so a test spy on ``registry.apply_degradation`` sees it.
    out = registry.apply_degradation(
        axis,
        x,
        theta=theta,
        seed=registry.derive_axis_seed(int(master_seed), axis),
        geometry=geometry,
        profile=profile,
        **kwargs,
    )
    return match_input_domain(axis, x, out)
