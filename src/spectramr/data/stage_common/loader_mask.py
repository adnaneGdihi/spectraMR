"""The loader Cartesian mask's pattern vocabulary and constants, shared by ``PhysicsInformedMasking``
on the plane and its torchio twin."""

from __future__ import annotations

from spectramr.infrastructure.physics.sampling_registry import SamplingPatternRegistry

#: SLE parameter of ``undersampling.sampling_pattern: sle_kappa`` (Hausdorff dimension 1.25).
SLE_KAPPA = 2.0

#: ``undersampling.sampling_pattern`` names this loader mask can draw its outer
#: lines from (canonical, after :class:`SamplingPatternRegistry` aliasing). Unset
#: keeps the uniform-random draw every existing arm was trained on.
LOADER_SAMPLING_PATTERNS: tuple[str, ...] = (
    "random_cartesian",
    "variable_density_1d",
    "sle_kappa",
    "equispaced",
)


#: What each loader pattern draws, as the snapshot provenance states it.
_PATTERN_RECORD: dict[str, str] = {
    "random_cartesian": "uniform_random_outer_lines",
    "variable_density_1d": "variable_density_1d_outer_lines",
    "sle_kappa": "acs_lines_plus_mirrored_multishot_sle_kappa_points",
    "equispaced": "every_rth_line_from_line_0_inside_the_acquired_window",
}


def _resolve_loader_pattern(name: str | None) -> str:
    """Canonical loader pattern for ``undersampling.sampling_pattern``; raises on the rest."""
    if name is None:
        return "random_cartesian"
    # sle_kappa is a MaskType, not an accelerator, so the alias registry does not know it.
    key = str(name).strip().lower()
    pattern = key if key in LOADER_SAMPLING_PATTERNS else SamplingPatternRegistry.resolve(key)
    if pattern not in LOADER_SAMPLING_PATTERNS:
        raise ValueError(
            f"undersampling.sampling_pattern={name!r} resolves to {pattern!r}, which the "
            f"loader Cartesian mask cannot draw. Accepted: {', '.join(LOADER_SAMPLING_PATTERNS)} "
            "(or their aliases)."
        )
    return pattern


#: Decay exponent of the 1-D variable-density line PDF, ``(1 - |k|/k_max)^p``.
VD_DENSITY_POWER = 2.0
