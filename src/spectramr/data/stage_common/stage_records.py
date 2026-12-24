"""The ``applied_record`` of each plane stage and its torchio twin: what the stage did, stated for
the snapshot provenance from the declaration. Each function is bound as the method on both classes,
so the two records cannot drift."""

from __future__ import annotations

from spectramr.core.seed_streams import SeedStream
from spectramr.data.plane_spec.coil_keys import MEASURED_KSPACE_KEY
from spectramr.data.stage_common.loader_mask import _PATTERN_RECORD, SLE_KAPPA, VD_DENSITY_POWER
from spectramr.data.stage_common.stage_keys import (
    AUGMENTATION_RANDOMNESS,
    COIL_KEEP_KEY,
    COIL_MAPS_KEY,
    ESPIRIT_MASKED_KEY,
    FULL_COIL_REFERENCE_KEY,
    KSPACE_DEFINITION,
    MAPS_ESTIMATED_FROM_KEY,
    MAPS_INCLUDE_RECORD_KEY,
    MEASUREMENT_GRID_KEY,
    UNWHITENER_KEY,
)
from spectramr.infrastructure.physics.line_axis import line_axis_for
from spectramr.infrastructure.physics.m4raw_noise_sampler import M4RawNoiseSampler
from spectramr.infrastructure.physics.snr import SNR_CONVENTION


def acquired_measurement_record(self) -> dict[str, str]:
    """What the acquired measurement did, for the snapshot provenance."""
    return {
        "mask_source": "acquired_pe_support of the file's multi-coil k-space (before combine)",
        "lines_along": "phase_encode",
        "phase_encode_axis": str(self.phase_encode_axis),
        "retrospective_undersampling": "none (the file is the measurement)",
        "target": "not ground truth: an acquired input has none",
        "chain": "VAL",
    }


def coil_dropout_record(self) -> dict[str, str]:
    """The declared draw; with loader workers this main-process copy never runs."""
    return {
        "probability": f"{self.drop_probability:g}",
        "min_coils": str(self.min_coils),
        "draw": "per sample: kept count uniform in [min_coils, C-1], coils uniform",
        "dropped_coils": "zeroed in every coil key; maps unit coil-RSS; Sigma rows/cols zero",
        "publishes": COIL_KEEP_KEY,
    }


def coil_subset_record(self) -> dict[str, str]:
    """The declared subset, the same in every worker and on every pass."""
    return {
        "keep": ",".join(str(i) for i in self.kept_coils),
        "dropped_coils": "zeroed in every coil key; maps unit coil-RSS; Sigma rows/cols zero",
        "publishes": COIL_KEEP_KEY
        + (f", {FULL_COIL_REFERENCE_KEY}" if self.reference == "full" else ""),
        "reference": self.reference,
    }


def coil_whitening_record(self) -> dict[str, str]:
    """What this transform does, read by the snapshot provenance.

    Stated from the declaration, because with loader workers this main-process copy
    never runs; the per-subject observation travels as ``coil_whitening_record``.
    The last in-process apply's coil count and condition are added when there was one.
    """
    record = {
        "factor": "zca",
        "source": self.source,
        "whitens": "every coil key outside NON_COIL_KEYS; maps renormalised to unit RSS",
        "noise_covariance": "identity after",
        "publishes": UNWHITENER_KEY,
    }
    if self._committed is not None:
        record["coils"] = str(self._committed.coils)
        record["condition"] = f"{self._committed.condition:.4g}"
    return {**record, **self._record}


def espirit_record(self) -> dict[str, str]:
    """The declared calibration source, read by the snapshot provenance.

    Stated from the declaration, because with loader workers this
    main-process copy never runs; the per-subject observation travels under
    ``espirit_calibration_source`` and ``espirit_acs_sampled_fraction``.
    """
    if self.keys and self.keys[0] == ESPIRIT_MASKED_KEY:
        masked = "always"
    elif ESPIRIT_MASKED_KEY in self.keys:
        before = " and ".join(self.keys[: self.keys.index(ESPIRIT_MASKED_KEY)])
        masked = f"only when {before} {'is' if len(self.keys) == 2 else 'are'} absent"
    else:
        masked = "never"
    return {
        "calibration_keys": ", ".join(self.keys),
        "calibration_window": f"centre {self.acs_size}x{self.acs_size}",
        "calibrates_from_loader_masked_input": masked,
        "map_cache_mb": f"{self.cache_max_mb:g}",
        "loader_chain": str(self.loader_chain),
    } | ({"map_cache_dir": self.cache_dir} if getattr(self, "cache_dir", None) else {})


def kept_measurement_record(self) -> dict[str, str]:
    """What the validation batch keeps, for the snapshot provenance."""
    return {
        "keys": f"{MEASURED_KSPACE_KEY}, mask, {COIL_MAPS_KEY}, {MEASUREMENT_GRID_KEY}",
        "relation": "measured_kspace = mask * fft2c(sensitivity_complex * x) on measurement_grid",
        "maps_source": "data.coil_maps_root (validation dataset only)",
        "maps_repetitions": (
            "one map file per repetition group (<patient>_<contrast>); input_repetition "
            "maps come from the group's first repetition, so other repetitions carry its "
            f"maps; per record: {MAPS_ESTIMATED_FROM_KEY}, {MAPS_INCLUDE_RECORD_KEY}"
        ),
        "chain": "VAL",
    }


def physics_sync_record(self) -> dict[str, str]:
    """What ``kspace`` means after this transform, read by the snapshot provenance."""
    return {
        "kspace_definition": KSPACE_DEFINITION,
        "source_key": self.source_key,
        "kspace_key": self.kspace_key,
    }


#: Record entries a pattern states differently from the random line mask.
_PATTERN_OVERRIDES: dict[str, dict[str, str]] = {
    "equispaced": {
        "acceleration_applies_to": "acquired_lines (the ACS block is added on top)",
        "mask_seed": "none (no draw)",
        "realised_acceleration_counts": "acquired lines / sampled lines",
    },
}


def masking_record(self) -> dict[str, str]:
    """What the mask does beyond the arguments, read by the snapshot provenance.

    ``undersampling.acceleration_type`` and ``undersampling_pattern`` are not
    read on this path, so the applied pattern is stated here instead (#2508);
    ``undersampling.sampling_pattern`` is.
    """
    if self.phase_encode_axis is None:
        lines_along = "undeclared (data.acquisition.phase_encode_axis is not set)"
    else:
        phase = line_axis_for("phase", self.phase_encode_axis)
        lines_along = "phase_encode" if self.line_axis == phase else "readout"
    record = {
        "pattern": _PATTERN_RECORD[self._pattern],
        "acceleration_applies_to": "non_acs_lines",
        "masks": "measured_kspace where the item serves it, else kspace_raw, else kspace",
        "mask_seed": f"{self._line_mask_seed} + n_lines",
        "line_axis": self.line_axis,
        "line_axis_plane_dim": "-2" if self.line_axis == "y" else "-1",
        "lines_along": lines_along,
    }
    if self._pattern == "variable_density_1d":
        record["density_power"] = str(VD_DENSITY_POWER)
    if self._pattern == "sle_kappa":
        record["acceleration_applies_to"] = "non_acs_samples (same count as the line mask)"
        record["sle_kappa"] = str(SLE_KAPPA)
        record["sle_shots"] = (
            ", ".join(f"{w}x{h}: {n}" for (w, h), n in sorted(self._sle_shots.items()))
            or "not built yet"
        )
    return record | _PATTERN_OVERRIDES.get(self._pattern, {})


def seed_record(run_seed: int | None) -> dict[str, object]:
    """The seed-plan stream a degradation transform draws from, and that stream's root."""
    return {"seed_stream": SeedStream.DATA_SAMPLE.value, "run_seed": run_seed}


def digital_twin_record(self) -> dict[str, object]:
    """The scanner profile the twin simulates and the declared PE axis, for provenance.

    The profile is stamped by name and the hash of its full ``to_meta()``: the snapshot
    record caps a dict at 16 keys, which would cut a profile's fields silently.
    """
    profile = getattr(self.simulator, "scanner_profile", None)
    return {
        "scanner_profile": None if profile is None else profile.name,
        "scanner_profile_sha256": None if profile is None else profile.meta_sha256(),
        "pe_axis": self.pe_axis,
        "pe_axis_source": self.pe_axis_source,
        "snr_convention": SNR_CONVENTION,
        **seed_record(self.run_seed),
    }


def sim2rank_record(self) -> dict[str, object]:
    theta, seed = self.last_draw if self.last_draw is not None else (None, None)
    return {
        "source": self.source,
        "axis": self.axis,
        "theta_declared": list(self.theta),
        "theta_applied": theta,
        "master_seed_applied": seed,
        **seed_record(self.run_seed),
        "pe_axis": self.pe_axis,
        "phase_encode_axis": self.phase_encode_axis,
        "axis_kwargs": repr(sorted(self.axis_kwargs.items())),
        "input_keys": repr(sorted(self.input_keys.items())),
    }


def operator_consistent_record(self) -> dict[str, object]:
    """Declaration stamped into snapshot provenance."""
    return {
        "groups": [g.value for g in self.groups],
        "sigma": self.sigma,
        "max_shift": self.max_shift,
        "pe_axis": self.pe_axis,
        "kspace_keys": list(self.kspace_keys),
        "source_key": self.source_key,
        "noise_covariance": "committed_m4raw"
        if type(self.noise_sampler) is M4RawNoiseSampler
        else "custom",
        "randomness": AUGMENTATION_RANDOMNESS,
        "run_seed": self.run_seed,
    }
