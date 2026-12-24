"""The configuration half of the M4Raw repetition dataset: every option check, store, draw and
refusal, and the anatomy groups, with no k-space read. The twin dataset and the plane shell both
build on it."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from spectramr.data.m4raw.coil_map_recipe import DEFAULT_RECIPE
from spectramr.data.m4raw.constants import _FEDERATED_SOURCE_CONTRAST
from spectramr.data.m4raw.group_counts import M4RawGroupCounts
from spectramr.data.m4raw.grouping import M4RawGrouping
from spectramr.data.m4raw.options import M4RawOptions
from spectramr.data.m4raw.options_nex import M4RawNexOptions
from spectramr.data.m4raw.refusals import M4RawRefusals

_CORE = (
    "normalize_kspace",
    "kspace_percentile",
    "transform",
    "use_repetitions",
    "coil_processing_mode",
    "num_virtual_coils",
    "single_contrast",
    "source_layout",
    "stacked_combine",
    "source_contrast",
    "target_contrasts",
    "log_scaling",
    "target_mode",
    "r2r_covariance_source",
    "r2r_whitening",
    "n2n_pairing",
    "coil_maps_root",
    "coil_maps_missing",
    "noise_fit_support_policy",
    "noise_covariance_root",
    "noise_covariance_missing",
    "publish_noise_covariance",
    "coil_maps_recipe",
    "coil_maps_acs_size",
    "phase_encode_axis",
)
_NEX = (
    "use_repetitions",
    "coil_processing_mode",
    "single_contrast",
    "target_mode",
    "nex_target_exclude_input",
    "nex_fallback",
    "nex_registration",
    "nex_shift_root",
    "nex_shifts_missing",
    "slice_level_records",
    "emit_alternate_input",
    "emit_heldout_repetitions",
    "n2n_pairing",
    "input_repetition",
    "phase_encode_axis",
    "pair_seed",
    "emit_target_alt",
    "substitute_unreadable_groups",
)


class M4RawConfiguration(
    M4RawOptions, M4RawNexOptions, M4RawGrouping, M4RawRefusals, M4RawGroupCounts
):
    """The validated options, stores, draws and ``_groups`` of an M4Raw repetition split."""

    def __init__(
        self,
        h5_files: list[Path],
        # Default False: the dataset itself does not normalize (the transform
        # does), so defaulting to True would advertise a morph it never performs.
        normalize_kspace: bool = False,
        kspace_percentile: float = 0.99,
        transform: Callable | None = None,
        use_repetitions: bool = True,
        coil_processing_mode: str = "rss",
        num_virtual_coils: int = 4,
        single_contrast: bool = False,
        source_layout: str = "stacked",
        stacked_combine: str = "joint",
        source_contrast: str = _FEDERATED_SOURCE_CONTRAST,
        target_contrasts: Sequence[str] | None = None,
        log_scaling: bool = False,
        target_mode: str = "complex_mean",
        r2r_covariance_source: str = "committed",
        nex_target_exclude_input: bool = False,
        nex_fallback: str = "error",
        nex_registration: str = "none",
        nex_shift_root: str | Path | None = None,
        nex_shifts_missing: str = "raise",
        slice_level_records: bool = False,
        r2r_whitening: str = "committed",
        emit_alternate_input: bool = False,
        emit_heldout_repetitions: bool = False,
        n2n_pairing: str | None = None,
        coil_maps_root: str | Path | None = None,
        coil_maps_missing: str = "raise",
        noise_fit_support_policy: str = "band",
        noise_covariance_root: str | Path | None = None,
        noise_covariance_missing: str = "raise",
        publish_noise_covariance: bool = False,
        coil_maps_recipe: str = DEFAULT_RECIPE,
        coil_maps_acs_size: int | None = None,
        input_repetition: str = "first",
        phase_encode_axis: int | None = None,
        pair_seed: int | None = None,
        emit_target_alt: bool = False,
        substitute_unreadable_groups: bool = False,
    ) -> None:
        """Validate every option and build the groups, raising what the split cannot serve."""
        args = {k: v for k, v in locals().items() if k not in ("self", "h5_files")}
        self._configure_core(**{k: args[k] for k in _CORE})
        self._configure_nex(**{k: args[k] for k in _NEX})
        self._configure_groups(h5_files, single_contrast)
