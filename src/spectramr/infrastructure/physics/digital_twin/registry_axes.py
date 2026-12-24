"""Stage 5 of the twin: the registry degradations applied after the native stages."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.degradations.geometry import AcquisitionGeometry


def _apply_registry_axes(
    self,
    corrupted_image: torch.Tensor,
    cf: float,
    seed: int | None,
    geometry: AcquisitionGeometry | None,
) -> torch.Tensor:
    """Stage 5: the registry operators, with the per-call geometry or the profile."""
    # 5. Registry degradations — the physics operators in
    # DEGRADATION_REGISTRY that this pipeline has no native branch for.
    # Applied to the unfolded input, at 5-D with its geometry for a volume. Severity
    # is the same diffusion-coupled factor every native axis uses, so a registry
    # axis ramps with cf exactly like a native one.
    if self._registry_degradations:
        from spectramr.infrastructure.physics.degradations.apply_axis import (
            apply_registry_axis,
            fresh_master_seed,
        )

        # forward(seed=S) uses S as the master seed, so each axis draws derive_axis_seed(S, axis);
        # a spectramr_io chain seeded S matches it in distribution, not bitwise. No seed: fresh, on CPU.
        master = int(seed) if seed is not None else fresh_master_seed()
        for axis in self._registry_degradations:
            corrupted_image = apply_registry_axis(
                axis,
                corrupted_image,
                self._get_effective_cf(axis, cf),
                master,
                geometry=geometry,
                profile=self.scanner_profile,
                **(self._local[axis].degrader_kwargs() if axis in self._local else {}),
            )
    return corrupted_image
