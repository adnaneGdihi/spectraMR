"""Characterisation: what ``data`` refuses, and with which message, per ``raise`` site.

Every ``raise`` under ``config/schemas/data`` has one planted input in ``CASES``; the golden
pins ``ValidationError.errors()`` (loc, type, msg), so a split that drops, reorders or
rewords a refusal turns a case red. ``test_every_raise_site_is_exercised`` traces the corpus
and fails on a ``raise`` no case reaches, so a new refusal needs a new case.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.fixtures.golden_io import GOLDEN_ROOT, REGEN_HINT, golden_json, pin_environment

GOLDEN = GOLDEN_ROOT / "data_schema" / "data_error_corpus.json"
FACADE = "spectramr.config.schemas.data"
# Raise sites no case reaches, keyed "<qualified function>#<k-th raise in it>", with the reason.
EXEMPT: dict[str, str] = {}

_D = "DataConfigSchema"
_M4 = {"dataset_type": "m4raw"}
_R2R = {"target_mode": "r2r", "val_target_mode": "phase_aligned_mean"}
_SINGLE = {"pairing": {"single_contrast": True}}
_TWO_CONTRASTS = {
    "item": "session", "patients": ["brain/healthy"], "protocol_of": {"brain": ["t1w", "pdw"]},
    "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}, "pdw": {"tr_ms": 4000, "te_ms": 15}},
}  # fmt: skip
_FLOW_SCAN = {
    "item": "phase_contrast", "patients": ["heart/healthy"], "phase_contrast": {},
    "protocols": {"pc": {"family": "phase_contrast", "tr_ms": 20, "te_ms": 6, "flip_deg": 20}},
    "protocol_of": {"heart": ["pc"]}, "scanners": {"a": {"snr0": {"heart": 6}}},
}  # fmt: skip
_HEART_GRE = {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 15}
_GATED_HEART = {"patients": ["heart/healthy"], "protocol_of": {"heart": ["g"]}, "scanners": {"a": {"snr0": {"heart": 6}}}}
_CSF_SCAN = _FLOW_SCAN | {"patients": ["brain/healthy"], "protocol_of": {"brain": ["pc"]}, "scanners": {"a": {"snr0": {"brain": 6}}}}
_NECK = {"part": "carotid_left.internal", "parent": "carotid_left.common"}
_SAC = {"part": "aorta", "at_mm": 148, "direction": [0, -1, 0], "dome_mm": [30, 30], "neck_mm": [16, 16]}


def _net_scan(anatomy: str, physics: dict, **block) -> dict:
    """A slab of ``anatomy`` fine enough for its net."""
    slab = {"partitions": 8, "slice_mm": 1.0}
    return _FLOW_SCAN | {
        "patients": [f"{anatomy}/healthy"], "protocol_of": {anatomy: ["pc"]}, "matrix": 128,
        "fov_mm": {anatomy: 160.0}, "scanners": {"a": {"snr0": {anatomy: 6}}},
        "phase_contrast": {"volume": slab, "vessel_physics": physics, **block},
    }  # fmt: skip


_LONG = {"volume": {"partitions": 64, "slice_mm": 2.5}}
_THORAX = {"patients": ["thorax/healthy"], "protocol_of": {"thorax": ["pc"]}, "scanners": {"a": {"snr0": {"thorax": 6}}}}


def _chest(great: dict, physics: dict | None = None, **block) -> dict:
    """A slab of a thorax that holds its arch."""
    chosen = {"branching": True, "great_vessels": great} | (physics or {})
    slab = {"volume": {"partitions": 88, "slice_mm": 3.0}}
    return _net_scan("thorax", chosen, **slab | block) | {"fov_mm": {"thorax": 400.0}}


_CINE_P = {"family": "balanced_ssfp", "tr_ms": 4.0, "flip_deg": 45, "dwell_us": 4.0, "pulse_ms": 0.6}
_CINE_S = {"snr0": {"heart": 20.0}, "acceleration": 1.0}
_CINE = {
    "item": "cine", "matrix": 112, "fov_mm": {"heart": 380.0}, "field_t": 1.5,
    "patients": ["heart/healthy"], "cine": {}, "protocols": {"c": _CINE_P},
    "protocol_of": {"heart": ["c"]}, "scanners": {"a": _CINE_S},
    "physiology": {"heartbeat": True, "levels": 6}, "heart_function": {"heart/healthy": {}},
}  # fmt: skip
_HEART = {
    "patients": ["heart/healthy"], "protocol_of": {"heart": ["p"]}, "scanners": {"a": {"snr0": {"heart": 6}}},
    "protocols": {"p": {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 15}},
}  # fmt: skip
_BODY = {
    "patients": ["connected_body/healthy"], "connected_body": {}, "protocol_of": {"connected_body": ["p"]},
    "protocols": _HEART["protocols"], "scanners": {"a": {"snr0": {"connected_body": 6}}},
}  # fmt: skip
_ILL = {"patients": ["connected_body/diseased"]}
_GRE = {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 15, "ideal_spoiling": True}
_DWI = {"tr_ms": 4000, "te_ms": 90, "b_value": 1000}
_FLOW_SLAB = {
    "item": "volume", "patients": ["abdomen/healthy"], "volume": {}, "blood_flow": {},
    "protocols": {"g": _GRE}, "protocol_of": {"abdomen": ["g"]},
    "scanners": {"a": {"snr0": {"abdomen": 6}}},
}  # fmt: skip
_HEAD = {
    "patients": ["brain/labelled"], "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"brain": ["t1w"]},
    "labelled": {"pattern": "/x/{subject}.nii", "names": {0: "background", 1: "white_matter"}, "slice_mm": 5.0, "train": ["a"], "probe": ["b"], "heldout": ["c"]},
}  # fmt: skip
_T1W = {"pattern": "/x/{subject}.nii", "train": ["a"], "probe": ["b"], "heldout": ["c"]}
_SPOKES = {"family": "radial", "tr_ms": 10, "te_ms": 4, "flip_deg": 15}
_OFF = {"patients": ["brain/healthy"], "protocols": {"g": _SPOKES}, "protocol_of": {"brain": ["g"]}}


def _one_scanner(scanner, **twin):
    return {"patients": ["brain/healthy"], "scanners": {"s": {"snr0": {"brain": 9.0}} | scanner}} | twin


def _slab(protocol=None, anatomy="brain", imaging="closed_form", scanner=None, **twin):
    """A slab with every kind of ``errors.line_terms``."""
    gre = {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4.6, "flip_deg": 15}
    row = protocol if "family" in (protocol or {}) else gre | (protocol or {})
    terms = {"eddy_cross": [["x", "y", 0.05, 5.0]], "field_drift": {"hz_per_s": 1.0}}
    preset = {"snr0": {anatomy: 9}, "errors": {"line_terms": terms}} | (scanner or {})
    return {
        "item": "volume", "volume": {"imaging": imaging}, "patients": [f"{anatomy}/healthy"],
        "protocols": {"g": row}, "protocol_of": {anatomy: ["g"]}, "scanners": {"a": preset},
    } | twin  # fmt: skip


def _heard(receive, scanner=None, item="scan", protocols=None, protocol_of=None, **protocol):
    """A spin echo of a slice with ``scanners.a.receive``."""
    row = {"tr_ms": 500, "te_ms": 15} | protocol
    preset = {"snr0": {"brain": 9}, "receive": receive} | (scanner or {})
    return {
        "item": item, "patients": ["brain/healthy"], "protocols": protocols or {"g": row},
        "protocol_of": protocol_of or {"brain": ["g"]}, "scanners": {"a": preset},
    }  # fmt: skip


def _pulse(ti_ms=None, family="spin_echo", **pulse):
    row = {"family": family, "tr_ms": 500, "te_ms": 15, "fat_suppression": pulse or {"flip_deg": 90}}
    return row | ({"ti_ms": ti_ms} if ti_ms else {})


_COURSE = {
    "item": "course", "course": {}, "patients": ["brain/tumour"],
    "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}, "t2w": {"tr_ms": 4000, "te_ms": 90}},
    "protocol_of": {"brain": ["t1w", "t2w"]},
}  # fmt: skip
_BOLD = {
    "item": "series", "corrects": ["noise"], "patients": ["brain/healthy"], "functional": {},
    "protocols": {"b": {"family": "echo_planar", "tr_ms": 2000, "te_ms": 35, "flip_deg": 77}},
    "protocol_of": {"brain": ["b"]}, "scanners": {"a": {"snr0": {"brain": 10}, "acceleration": 1.0}},
}  # fmt: skip
_CROSS = {"pairing": {"single_contrast": False}}
_WH = {"coils": {"whitening": {"enabled": True}}}
_TMP = "/tmp/x"
_N2N = {"n2n_pairing": "random_pair", "target_mode": "rep_pair", "nex_target_exclude_input": True}
_TWIN = "ScannerTwinConfigSchema"
_REAL = {"dataset_type": "m4raw", "loader": {"batch_size": 2}, "domain": {"target_channels": 8}}
_PAIR_TWIN = {
    "matrix": 32, "patients": ["brain/healthy"], "protocol_of": {"brain": ["a"]},
    "protocols": {"a": {"tr_ms": 2000, "te_ms": 100}, "b": {"tr_ms": 4000, "te_ms": 80}},
    "target_scan": {"field_t": 3.0, "protocol_for": {"a": "b"}},
}  # fmt: skip
_PAIRS = {
    "dataset_type": "nifti_paired", "loader": {"batch_size": 2},
    "processing": {"normalization_type": "percentile", "normalization_kwargs": {"clamp": False}, "transforms": [{"name": "canonical_orientation"}]},
    "pairing": {"contrasts": ["T1w"], "bidirectional_mode": "ulf_to_hf"},
}
_TRACER = {
    "item": "tracer", "matrix": 32, "patients": ["brain/healthy"], "protocol_of": {"brain": ["p"]},
    "protocols": {"p": {"family": "echo_planar", "tr_ms": 1500, "te_ms": 40, "flip_deg": 60}},
    "tracer": {"agent": {"kind": "bolus"}},
}  # fmt: skip
_NEW_INPUT = {"protocol": "hyperfine_rc8_axial", "share": 0.5, "contrast_fit": {"T1w": "T1w"}}


def _pairs(real=None, **step):
    # The grid of _PAIR_TWIN, so that only the simulated input is refused.
    twin = _PAIR_TWIN | {"matrix": 64, "fov_mm": {"brain": 128.0}}
    grid = {
        "resample": {"enabled": True, "strategy": "isotropic", "target_spacing": [2, 2, 5]},
        "crop_or_pad": {"enabled": True, "target_shape": [64, 64, 20]},
        "sampling": {"patch_size": [64, 64, 1], "enable_slice_2d": True},
    }
    mixed = {"real_share": 0.5, "real": {**_PAIRS, **grid, **(real or {})}, "simulated_input": {**_NEW_INPUT, **step}}
    return {"dataset_type": "scanner_twin", "loader": {"batch_size": 2}, "domain": {"output": "image"}, "scanner_twin": twin, "mixed": mixed}


_MIX = {
    "dataset_type": "scanner_twin", "loader": {"batch_size": 2},
    "domain": {"output": "kspace", "target_channels": 8},
}  # fmt: skip
_T1 = {"contrast": "T1", "protocol": "t1w"}
_SESSIONS = {
    "manifest": _TMP, "contrasts": [_T1, {"contrast": "T2", "protocol": "t2w"}],
    "coil_maps_root": _TMP, "coil_maps_contrast": "T1", "coil_maps_recipe": "input_repetition",
    "acceleration": 2.0, "center_fraction": 0.1, "line_pattern": "equispaced",
    "registration": "none",
}  # fmt: skip
_SIM = {
    "item": "session", "patients": ["brain/healthy"],
    "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}, "t2w": {"tr_ms": 4000, "te_ms": 90}},
    "protocol_of": {"brain": ["t1w", "t2w"]},
}  # fmt: skip
_SMIX = {
    "dataset_type": "scanner_twin", "loader": {"batch_size": 2},
    "scanner_twin": {**_SIM, "phase_encode_axis": -1},
}  # fmt: skip
_MAPS = {
    "pattern": "{volunteer}_{map}.nii",
    "field_t": 3.0,
    "train": ["a"],
    "probe": ["b"],
    "heldout": ["c"],
    "slices": [3, 9],
}
_SERIES = {"item": "series", "matrix": 64, "patients": ["brain/healthy"], "protocols": {"b": {"family": "echo_planar", "tr_ms": 2000, "te_ms": 35, "flip_deg": 77}}, "protocol_of": {"brain": ["b"]}, "scanners": {"s": {"snr0": {"brain": 9.0}, "acceleration": 1.0}}, "corrects": ["noise"], "functional": {"volumes": 32}}
_PAIR = {"scan": {"kind": "magnetisation_transfer", "offset_hz": 2000.0}, "train": {"b1_ut": 5.0, "pulse_ms": 10.0}, "solutes": [], "target": "mt_ratio"}
_OFFSETS = _PAIR | {"scan": {"kind": "cest", "offsets_ppm": [300.0, -3.5, 3.5]}, "target": "asymmetry"}
_SATURATION = {"item": "saturation", "matrix": 32, "patients": ["brain/healthy"], "protocols": {"p": {"family": "gradient_echo", "tr_ms": 40, "te_ms": 8, "flip_deg": 8}}, "protocol_of": {"brain": ["p"]}, "scanners": {"s": {"snr0": {"brain": 9.0}, "acceleration": 1.0}}, "corrects": ["noise", "b0", "b1"], "saturation": _PAIR}
_SODIUM = {"item": "quantity", "matrix": 32, "patients": ["brain/healthy"], "protocols": {"p": {"family": "gradient_echo", "tr_ms": 40, "te_ms": 5, "flip_deg": 70}}, "protocol_of": {"brain": ["p"]}, "scanners": {"s": {"snr0": {"brain": 9.0}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}}, "corrects": ["noise"], "quantity": {"scan": {"kind": "sodium"}, "target": "sodium_mm"}}
_RODENT = {"matrix": 32, "field_t": 9.4, "patients": ["mouse_brain/healthy"], "protocols": {"p": {"tr_ms": 2000, "te_ms": 15}}, "protocol_of": {"mouse_brain": ["p"]}, "rodent": {"size_cv": 0.1}}
_HEATED = {"kind": "thermometry", "image_times_s": [0, 9], "drift_hz": 2.0, "source": {"kind": "focus", "tissues": ["white_matter"], "peak_w_ml": 4.0, "on_s": [0, 9]}}
_SPECTRA = {"kind": "spectra", "readout": {"kind": "press"}, "metabolites": ["NAA"]}
_PRESS = {"protocols": {"p": {"family": "spin_echo", "tr_ms": 1500, "te_ms": 35, "dwell_us": 500.0}}}
_SESSION = {
    "item": "session",
    "patients": ["brain/healthy"],
    "protocols": {
        "before": {"tr_ms": 500, "te_ms": 15},
        "after": {"tr_ms": 500, "te_ms": 15, "contrast_minutes": 5},
    },
    "protocol_of": {"brain": ["before", "after"]},
}
_LAYOUT = {
    "layout": "cambridge_mrf",
    "root": "maps",
    "scanners": ["3T_SiteA"],
    "repeat": 1,
    "field_t": 3.0,
    "train": ["Sub1"],
    "probe": ["Sub2"],
    "heldout": ["Sub3"],
    "slices": [3, 9],
}

_SOURCE = {"manifest": "m.json", "contrasts": {"T1": {"family": "spin_echo", "tr_ms": 500, "te_ms": 18}}}
_SCAN = {"object": "frozen", "field_t": 3.0, "slices": [3, 9], "sources": {"brain": _SOURCE}}
_TWO = _SOURCE | {"contrasts": _SOURCE["contrasts"] | {"T2": _SOURCE["contrasts"]["T1"]}}
_CLUSTER = {"source": "clustering", "contrast": "T1", "order": ["csf", "cortical_grey", "white_matter"]}
_LABELS = _SCAN | {"object": "labels", "labels": _CLUSTER}
_SCANNED = {"patients": ["brain/scan"], "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"brain": ["t1w"]}}

# fmt: off
CASES: list[tuple[str, str, dict]] = [
    ("panel_empty", "ReferenceTissuePanelConfig", {"tissues": []}),
    ("contrast_bloch_no_panel", "MultiContrastConfigSchema", {"bloch_grounded": True}),
    ("contrast_bloch_no_params", "MultiContrastConfigSchema", {"bloch_grounded": True, "reference_panel": {"tissues": ["gm"]}}),
    ("source_unknown_variant", "DatasetSourceSchema", {"variant": "bogus"}),
    ("output_identity_without_dicom", "ModeOutputSchema", {"format": "h5", "dicom_identity": "source"}),
    ("output_dicom_temporal", "ModeOutputSchema", {"format": "dicom", "temporal": {"enabled": True}}),
    ("scan_import_no_volume", "ScanImportConfigSchema", {"volumes": []}),
    ("sampler_label_no_name", "ModeSamplerSchema", {"type": "label"}),
    ("sampler_weighted_no_map", "ModeSamplerSchema", {"type": "weighted"}),
    ("modes_val_not_full", "DataModesSchema", {"val": {"sampler": {"type": "uniform"}}}),
    ("modes_input_sampling_off_infer", "DataModesSchema", {"train": {"input_sampling": "acquired"}}),
    ("resample_reference_enabled", "ResampleConfigSchema", {"enabled": True, "strategy": "reference"}),
    ("resample_isotropic_no_spacing", "ResampleConfigSchema", {"enabled": True, "strategy": "isotropic"}),
    ("croppad_no_shape", "CropOrPadConfigSchema", {"enabled": True}),
    ("croppad_not_center", "CropOrPadConfigSchema", {"enabled": True, "target_shape": [8, 8, 1], "crop_strategy": "corner"}),
    ("quant_no_maps", "QuantitativeConfigSchema", {"enabled": True, "target_maps": []}),
    ("quant_no_source", "QuantitativeConfigSchema", {"enabled": True, "target_maps": ["t1"]}),
    ("quant_geometry_without_chi", "QuantitativeConfigSchema", {"enabled": True, "target_maps": ["t1"], "input_source": "contrasts", "voxel_size_mm": [1, 1, 1]}),
    ("quant_chi_no_geometry", "QuantitativeConfigSchema", {"enabled": True, "target_maps": ["chi"], "input_source": "contrasts"}),
    ("quant_chi_not_alone", "QuantitativeConfigSchema", {"enabled": True, "target_maps": ["chi", "t1"], "input_source": "contrasts", "voxel_size_mm": [1, 1, 1], "field_direction": [0, 0, 1]}),
    ("quant_chi_from_maps", "QuantitativeConfigSchema", {"enabled": True, "target_maps": ["chi"], "input_source": "maps", "voxel_size_mm": [1, 1, 1], "field_direction": [0, 0, 1]}),
    ("quant_chi_flat_voxel", "QuantitativeConfigSchema", {"enabled": True, "target_maps": ["chi"], "input_source": "contrasts", "voxel_size_mm": [1, 0, 1], "field_direction": [0, 0, 1]}),
    ("quant_chi_long_direction", "QuantitativeConfigSchema", {"enabled": True, "target_maps": ["chi"], "input_source": "contrasts", "voxel_size_mm": [1, 1, 1], "field_direction": [0, 1, 1]}),
    ("quant_input_map_repeated", "QuantitativeConfigSchema", {"enabled": True, "input_source": "contrasts", "target_maps": ["t1"], "input_maps": ["b1", "b1"]}),
    ("quant_input_map_is_target", "QuantitativeConfigSchema", {"enabled": True, "input_source": "contrasts", "target_maps": ["t1"], "input_maps": ["t1"]}),
    ("quant_input_map_with_chi", "QuantitativeConfigSchema", {"enabled": True, "input_source": "contrasts", "target_maps": ["chi"], "input_maps": ["b1"], "voxel_size_mm": [1, 1, 1], "field_direction": [0, 0, 1]}),
    ("quant_input_map_disabled", "QuantitativeConfigSchema", {"input_maps": ["b1"]}),
    ("quant_input_holds_of_maps", "QuantitativeConfigSchema", {"enabled": True, "input_source": "maps", "target_maps": ["t1"], "input_holds": "signed"}),
    ("quant_input_holds_unknown", "QuantitativeConfigSchema", {"input_holds": "real"}),
    ("solver_items_score_repeated", "SolverItemsConfigSchema", {"score": ["t1", "t1"]}),
    ("solver_items_up_to_unscored", "SolverItemsConfigSchema", {"score": ["t1"], "up_to": {"chi": "constant"}}),
    ("phase_flux_disabled", "PhaseContrastConfigSchema", {"flux_conservation": True}),
    ("out_multichannel_empty", "MultiChannelOutputSchema", {"enabled": True, "channels": []}),
    ("domain_too_few", "MultiDomainConfigSchema", {"enabled": True}),
    ("domain_duplicate_names", "MultiDomainConfigSchema", {"enabled": True, "domains": [{"name": "a"}, {"name": "a"}]}),
    ("domain_labelled_needs_two", "MultiDomainConfigSchema", {"enabled": True, "balancing": "domain_labelled", "domains": [{"name": "a"}, {"name": "b"}, {"name": "c"}]}),
    ("latent_no_checkpoint", "LatentDiffusionConfigSchema", {"enabled": True}),
    ("temporal_no_target_source", "TemporalConfigSchema", {"enabled": True}),
    ("temporal_sibling_no_suffix", "TemporalConfigSchema", {"enabled": True, "target_source": "sibling"}),
    ("temporal_self_with_suffix", "TemporalConfigSchema", {"enabled": True, "target_source": "self", "target_suffix": "_gt"}),
    ("temporal_overlap_too_big", "TemporalConfigSchema", {"enabled": True, "target_source": "self", "temporal_overlap": 8, "frames_per_window": 4}),
    ("bart_no_dim_map", "BartConfigSchema", {"enabled": True}),
    ("bart_unknown_role", "BartConfigSchema", {"enabled": True, "bart_dim_map": {"nope": 1}}),
    ("bart_dim_out_of_range", "BartConfigSchema", {"enabled": True, "bart_dim_map": {"coil": 16}}),
    ("bart_dim_repeated", "BartConfigSchema", {"enabled": True, "bart_dim_map": {"coil": 1, "readout": 1}}),
    ("bart_noncartesian_no_trajectory", "BartConfigSchema", {"enabled": True, "bart_dim_map": {"coil": 1}, "sampling": "radial"}),
    ("bart_b0_no_echo", "BartConfigSchema", {"enabled": True, "bart_dim_map": {"coil": 1}, "b0_from_echo": True}),
    ("bart_b0_no_delta_te", "BartConfigSchema", {"enabled": True, "bart_dim_map": {"coil": 1, "echo": 2}, "b0_from_echo": True}),
    ("bart_b1_no_flip", "BartConfigSchema", {"enabled": True, "bart_dim_map": {"coil": 1}, "b1_from_dam": True}),
    ("bart_b1_no_nominal", "BartConfigSchema", {"enabled": True, "bart_dim_map": {"coil": 1, "flip": 2}, "b1_from_dam": True}),
    ("bids_no_contrasts", "BidsPairedConfigSchema", {"enabled": True, "contrasts": []}),
    ("bids_same_dir", "BidsPairedConfigSchema", {"enabled": True, "low_field_dir": "a", "high_field_dir": "a"}),
    ("png_same_dir", "PngPairedConfigSchema", {"enabled": True, "lr_dir": "a", "hr_dir": "a"}),
    ("fieldref_no_map", "FieldRefConfigSchema", {"enabled": True}),
    ("ismrmrd_im_size_len", "IsmrmrdConfigSchema", {"enabled": True, "im_size": [1, 2, 3]}),
    ("ismrmrd_trajectory_no_glob", "IsmrmrdConfigSchema", {"enabled": True, "emit_paired_trajectory": True}),
    ("ismrmrd_include_repeated", "IsmrmrdConfigSchema", {"enabled": True, "include": ["noise", "noise"]}),
    ("ismrmrd_include_disabled", "IsmrmrdConfigSchema", {"enabled": False, "include": ["noise"]}),
    ("oracle_no_b0", "OracleBssfpConfigSchema", {"enabled": True}),
    ("caching_disk_not_implemented", "CachingPolicy", {"strategy": "disk"}),
    ("caching_budget_needs_ram", "CachingPolicy", {"ram_budget_mb": 64}),
    ("prefetch_fn_float", "validate_prefetch_factor", {"value": 1.5}),
    ("prefetch_fn_zero", "validate_prefetch_factor", {"value": 0}),
    ("loader_prefetch_factor_zero", "DataLoaderConfigSchema", {"prefetch_factor": 0}),
    ("domain_graph_type_not_graph_output", "DataDomainConfigSchema", {"graph_type": "grid_8"}),
    ("domain_graph_output_no_image_artifact", "DataDomainConfigSchema", {"output": "graph"}),
    ("device_prefetch_not_int", "DataLoaderConfigSchema", {"device_prefetch": True}),
    ("device_prefetch_negative", "DataLoaderConfigSchema", {"device_prefetch": -1}),
    ("sampling_kspace_truncation_zero", "DataSamplingConfigSchema", {"kspace_truncation": [0, 8]}),
    ("sampling_patch_size_one_dim", "DataSamplingConfigSchema.validate_patch_size", {"value": [8]}),
    ("pairing_disjoint_paired", "DataPairingConfigSchema", {"disjoint_subjects": True}),
    ("source_test_equals_index", "DataSourceConfigSchema", {"test_index_path": "a.json", "index_path": "a.json"}),
    ("source_calibration_equals_test", "DataSourceConfigSchema", {"calibration_index_path": "a.json", "test_index_path": "a.json"}),
    ("processing_rescale_range", "DataProcessingConfigSchema", {"rescale_range": [0.0, 1.0]}),
    ("staging_relative_root", "DataStagingConfigSchema", {"root": "relative/dir"}),
    ("coils_eval_keep_empty", "CoilsConfigSchema", {"eval_keep": []}),
    ("coils_eval_keep_duplicate", "CoilsConfigSchema", {"eval_keep": [0, 0]}),
    ("coils_min_coils_without_dropout", "CoilsConfigSchema", {"dropout": {"min_coils": 2}}),
    ("coils_reference_without_eval_keep", "CoilsConfigSchema", {"eval_keep_reference": "subset"}),
    ("coils_subset_on_combined", "CoilsConfigSchema", {"eval_keep": [0], "processing_mode": "rss"}),
    ("coils_keep_measurement_acquired_declared", "CoilsConfigSchema", {"keep_measurement": "acquired"}),
    ("root_target_composition", _D, {"val_target_mode": "all_other_reps"}),
    ("root_r2r_cov_source_off_mode", _D, {"r2r_covariance_source": "self_calibrated"}),
    ("root_r2r_alpha_off_mode", _D, {"r2r_alpha": 1.0}),
    ("root_nullspace_angle_off_mode", _D, {"r2r_split_angle_deg": 45.0}),
    ("root_nullspace_whitening_off_mode", _D, {"r2r_whitening": "identity"}),
    ("root_r2r_without_val_target", _D, {"target_mode": "r2r"}),
    ("root_nex_fallback_unread", _D, {"nex_fallback": "skip"}),
    ("root_r2r_needs_raw_coils", _D, {**_R2R, "coils": {"processing_mode": "rss"}}),
    ("root_r2r_log_scaling", _D, {**_R2R, "processing": {"enable_log_scaling": True}}),
    ("root_slice_records_off_m4raw", _D, {"slice_level_records": True}),
    ("root_nex_shift_root_no_registration", _D, {"nex_shift_root": _TMP}),
    ("root_nex_shifts_missing_no_root", _D, {"nex_shifts_missing": "raise"}),
    ("root_keep_measurement_needs", _D, {"coils": {"keep_measurement": "validation"}}),
    ("root_coil_maps_missing_no_root", _D, {"coil_maps_missing": "raise"}),
    ("root_coil_maps_recipe_no_root", _D, {"coil_maps_recipe": "input_repetition"}),
    ("root_cross_knob_off_route", _D, {"pairing": {"cross_contrast_source": "T1"}}),
    ("root_cross_targets_contain_source", _D, {**_M4, "pairing": {"single_contrast": False, "cross_contrast_source": "T1", "cross_contrast_targets": ["T1"]}}),
    ("root_source_layout_off_route", _D, {"pairing": {"source_layout": "separate"}}),
    ("root_stacked_combine_off_route", _D, {"pairing": {"stacked_combine": "per_contrast"}}),
    ("root_coil_maps_root_off_route", _D, {"coil_maps_root": _TMP}),
    ("root_coil_maps_root_needs_none", _D, {**_M4, "pairing": {"single_contrast": True}, "coil_maps_root": _TMP, "coils": {"processing_mode": "rss"}}),
    ("root_noise_policy_unfitted", _D, {"noise_fit_support_policy": "band"}),
    ("root_noise_root_unfitted", _D, {"noise_covariance_root": _TMP}),
    ("root_noise_missing_no_root", _D, {"noise_covariance_missing": "raise"}),
    ("root_whitening_log_scaling", _D, {**_WH, "processing": {"enable_log_scaling": True}}),
    ("root_whitening_on_combined", _D, {"coils": {"whitening": {"enabled": True}, "processing_mode": "rss"}}),
    ("root_whitening_committed_off_m4raw", _D, {"coils": {"whitening": {"enabled": True, "source": "committed"}}}),
    ("root_whitening_with_n2n", _D, {**_M4, **_WH, **_N2N}),
    ("root_whitening_scan_no_root", _D, {**_M4, "coils": {"whitening": {"enabled": True, "source": "scan"}}}),
    ("root_whitening_scan_not_raise", _D, {**_M4, "coils": {"whitening": {"enabled": True, "source": "scan"}}, "noise_covariance_root": _TMP, "noise_covariance_missing": "fit"}),
    ("root_subset_with_n2n", _D, {**_M4, **_N2N, "coils": {"eval_keep": [0]}}),
    ("root_emit_alternate_off_m4raw", _D, {"emit_alternate_input": True}),
    ("root_emit_alternate_no_averaging", _D, {**_M4, "emit_alternate_input": True, "target_mode": "same_repetition"}),
    ("root_emit_alternate_one_repetition", _D, {**_M4, "emit_alternate_input": True, "use_repetitions": False}),
    ("root_emit_heldout_one_repetition", _D, {**_M4, "emit_heldout_repetitions": True, "use_repetitions": False}),
    ("root_emit_heldout_off_m4raw", _D, {"emit_heldout_repetitions": True}),
    ("root_emit_heldout_combined_coils", _D, {**_M4, "emit_heldout_repetitions": True, "coils": {"processing_mode": "rss"}}),
    ("root_triplet_wrong_target", _D, {"dataset_type": "m4raw_triplet"}),
    ("root_m4raw_svd", _D, {**_M4, "coils": {"processing_mode": "svd"}}),
    ("root_n2n_off_m4raw", _D, {"n2n_pairing": "random_pair"}),
    ("root_n2n_wrong_target", _D, {**_M4, **_SINGLE, "n2n_pairing": "random_pair"}),
    ("root_n2n_one_repetition", _D, {**_M4, **_N2N, "use_repetitions": False}),
    ("root_n2n_cross_contrast", _D, {**_M4, **_N2N, **_CROSS}),
    ("root_n2n_one_vs_rest_needs_exclusion", _D, {**_M4, **_SINGLE, "n2n_pairing": "one_vs_rest_mean", "target_mode": "phase_aligned_mean"}),
    ("root_acquisition_axes_typo", _D, {"acquisition_axes": ["echoes"]}),
    ("root_unknown_dataset_type", _D, {"dataset_type": "not_a_dataset"}),
    ("root_test_split_no_route", _D, {"enable_test_split": True}),
    ("root_split_subjects_empty", _D, {"split": {"type": "subjects"}}),
    ("root_split_val_test_overlap", _D, {"split": {"type": "subjects", "val_subjects": ["a"], "test_subjects": ["a"]}}),
    ("root_split_val_wrong_type", _D, {"split": {"type": "random", "val_subjects": ["a"]}}),
    ("root_split_test_wrong_type", _D, {"split": {"type": "random", "test_subjects": ["a"]}}),
    ("root_split_loso_subject_neither", _D, {"split": {"type": "loso_subject"}}),
    ("root_split_loso_no_site", _D, {"split": {"type": "loso"}}),
    ("root_split_manifest_no_path", _D, {"split": {"type": "manifest"}}),
    ("root_contrast_aware_missing", _D, {"dataset_type": "contrast_aware_paired"}),
    ("root_resolve_mode_unset", "resolve_mode", {"mode": "train"}),
    ("order_before_beats_after", _D, {"r2r_alpha": 1.0, "slice_level_records": True}),
    ("order_after_in_definition_order", _D, {"slice_level_records": True, "emit_alternate_input": True}),
    ("order_two_before_validators", _D, {"r2r_alpha": 1.0, "nex_fallback": "skip"}),
    ("order_field_before_model", _D, {"dataset_type": "nope", "slice_level_records": True}),
    ("groups_repeated_axis", "DataGroupsConfigSchema", {"required_axes": ["site", "site"]}),
    ("groups_unread_constant", "DataGroupsConfigSchema", {"required_axes": ["vendor"], "constants": {"site": "leiden"}}),
    ("groups_field_not_a_number_type", "DataGroupsConfigSchema", {"required_axes": ["field"], "constants": {"field": True}}),
    ("groups_field_unparseable", "DataGroupsConfigSchema", {"required_axes": ["field"], "constants": {"field": "3T"}}),
    ("groups_field_not_positive", "DataGroupsConfigSchema", {"required_axes": ["field"], "constants": {"field": -1.5}}),
    ("groups_label_empty", "DataGroupsConfigSchema", {"required_axes": ["vendor"], "constants": {"vendor": ""}}),
    ("group_balanced_without_axes", _D, {"sampling": {"group_balanced": True}}),
    ("group_balanced_with_meta_learning", _D, {"sampling": {"group_balanced": True}, "groups": {"required_axes": ["site"]}, "meta_learning": {"enabled": True}}),
    ("split_site_pattern_not_a_regex", "DataSplitConfigSchema", {"site_file_name_pattern": "(?P<site>"}),
    ("split_site_pattern_no_site_group", "DataSplitConfigSchema", {"site_file_name_pattern": r"(\w+)_sub"}),
    ("root_split_site_pattern_inert", _D, {"split": {"site_file_name_pattern": "(?P<site>.+)", "train_sites": ["a"]}}),
    ("twin_b1_range_reversed", "ScannerTwinPresetSchema", {"snr0": {"brain": 12}, "b1_range": [1.1, 0.9]}),
    ("twin_snr_not_positive", "ScannerTwinPresetSchema", {"snr0": {"brain": 0}}),
    ("twin_family_missing_timing", "ScannerTwinProtocolSchema", {"family": "inversion_recovery", "tr_ms": 5000, "te_ms": 20}),
    ("twin_family_unread_option", "ScannerTwinProtocolSchema", {"tr_ms": 500, "te_ms": 15, "flip_deg": 30}),
    ("twin_file_with_timing", "ScannerTwinProtocolSchema", {"file": "a.seq", "family": "echo_planar", "te_ms": 15, "dwell_us": 5}),
    ("twin_coil_unread_option", "ScannerTwinCoilSchema", {"kind": "loop_ring", "turns": 3}),
    ("twin_eddy_time_not_positive", "ScannerTwinErrorsSchema", {"eddy": [[0.01, 0]]}),
    ("twin_draw_range_reversed", "ScannerTwinErrorScalesSchema", {"delay": [2, 1]}),
    ("twin_draw_nothing_to_draw", "ScannerTwinErrorsSchema", {"draw": {"scales": {"brain": {}}}}),
    ("twin_nonlinearity_all_zero", "ScannerTwinErrorsSchema", {"gradient_nonlinearity": {"x": {"z3": 0.0}}}),
    ("twin_draw_scales_unset_error", "ScannerTwinErrorsSchema", {"eddy": [[0.01, 5]], "draw": {"scales": {"brain": {"motion": [0, 2]}}}}),
    ("twin_artefact_severity", "ScannerTwinPresetSchema", {"snr0": {"brain": 12}, "artefacts": {"emi": 2.0}}),
    ("twin_receive_uniform_seeded_coils", "ScannerTwinPresetSchema", {"snr0": {"brain": 12}, "target_receive": "uniform"}),
    ("twin_solenoid_along_b0", "ScannerTwinPresetSchema", {"snr0": {"brain": 12}, "coils": {"kind": "solenoid"}}),
    ("twin_dielectric_across_the_bore", "ScannerTwinPresetSchema", {"snr0": {"brain": 12}, "b0_axis": "x", "coils": {"kind": "dielectric"}}),
    ("twin_coupling_singular", "ScannerTwinCoilSchema", {"coil_coupling": [[[0, 0]]]}),
    ("twin_digitiser_gain_of_nothing", "DigitiserSchema", {"coil_gain": [[0, 0]]}),
    ("twin_digitiser_clock_without_carrier", "DigitiserSchema", {"clock_jitter_ps": 1.0}),
    ("twin_coil_table_sizes", _TWIN, {"scanners": {"a": {"snr0": {"brain": 12}, "digitiser": {"coil_gain": [[1, 0]]}}}}),
    ("twin_snr_exponent_unread", _TWIN, {"scanners": {"a": {"snr0": {"brain": 12}, "snr_exponent": 1.5}}}),
    ("draw_field_reversed", "FieldDrawSchema", {"low": 3, "high": 1}),
    ("draw_scanner_nothing", "ScannerDrawSchema", {}),
    ("draw_scanner_reversed", "ScannerDrawSchema", {"b0_hz_max": [2, 1]}),
    ("draw_scanner_floor", "ScannerDrawSchema", {"acceleration": [0.5, 2]}),
    ("draw_scanner_top", "ScannerDrawSchema", {"b1_shading": [0.1, 0.6]}),
    ("draw_scanner_repeat", "ScannerDrawSchema", {"line_pattern": ["random", "random"]}),
    ("draw_scanner_bits", "ScannerDrawSchema", {"digitiser_bits": [1, 16]}),
    ("draw_vary_nothing", "CoilVarySchema", {}),
    ("draw_vary_reversed", "CoilVarySchema", {"radius_mm": [2, 1]}),
    ("draw_protocol_nothing", "ProtocolDrawSchema", {}),
    ("draw_protocol_reversed", "ProtocolDrawSchema", {"te_ms": [30, 10]}),
    ("draw_protocol_flip", "ProtocolDrawSchema", {"flip_deg": [10, 200]}),
    ("draw_protocol_averages", "ProtocolDrawSchema", {"averages": [1, 64]}),
    ("draw_patient_nothing", "PatientDrawSchema", {}),
    ("draw_patient_slice", "PatientDrawSchema", {"slice_z_mm": [5, -5]}),
    ("draw_patient_severity", "PatientDrawSchema", {"severity": [0.5, 2]}),
    ("draw_patient_hours", "PatientDrawSchema", {"hours": [1, 12]}),
    ("draw_nominal_outside", "ScannerTwinProtocolSchema", {"tr_ms": 500, "te_ms": 15, "draw": {"te_ms": [20, 30]}}),
    ("draw_of_a_file", "ScannerTwinProtocolSchema", {"file": "a.seq", "draw": {"te_ms": [10, 30]}}),
    ("draw_unread_timing", "ScannerTwinProtocolSchema", {"tr_ms": 500, "te_ms": 15, "draw": {"flip_deg": [10, 30]}}),
    ("draw_without_nominal", "ScannerTwinProtocolSchema", {"family": "fast_spin_echo", "tr_ms": 3000, "te_ms": 80, "echo_train": 8, "echo_spacing_ms": 10, "draw": {"ti_ms": [100, 200]}}),
    ("draw_patient_of_a_scan", _TWIN, _SCANNED | {"scan": _SCAN, "patients_draw": {"severity": [0.5, 1]}}),
    ("draw_field_of_scanned", _TWIN, _SCANNED | {"scan": _SCAN, "scanners": {"a": {"snr0": {"brain": 12}, "draw": {"field_t": {"low": 1, "high": 3}}}}}),
    ("draw_harmonics_without", "ScannerTwinPresetSchema", {"snr0": {"brain": 12}, "draw": {"b0_harmonics_factor": [0.5, 2]}}),
    ("draw_bits_without_digitiser", "ScannerTwinPresetSchema", {"snr0": {"brain": 12}, "draw": {"digitiser_bits": [12, 16]}}),
    ("draw_offset_unseen", "ScannerTwinPresetSchema", {"snr0": {"brain": 12}, "draw": {"offset_mm": [0, 10]}}),
    ("draw_vary_without_redraw", "ScannerTwinCoilSchema", {"kind": "loop_ring", "vary": {"turn_deg": [0, 10]}}),
    ("draw_redraw_of_nothing", "ScannerTwinCoilSchema", {"kind": "loop_ring", "redraw": "item"}),
    ("draw_redraw_of_a_sphere", "ScannerTwinCoilSchema", {"kind": "dielectric", "redraw": "item", "dielectric": {"body": "sphere", "head_radius_mm": 90, "array_radius_mm": 130, "loop_radius_mm": 40}}),
    ("draw_vary_unread", "ScannerTwinCoilSchema", {"kind": "solenoid", "redraw": "item", "vary": {"turn_deg": [0, 10]}}),
    ("twin_tissue_cv_wide", _TWIN, {"patients": ["brain/healthy"], "tissue_cv": 0.6}),
    ("twin_head_height_wide", _TWIN, {"patients": ["brain/healthy"], "head_height_cv": 0.2}),
    ("twin_head_height_of_a_knee", _TWIN, {"patients": ["knee/healthy"], "head_height_cv": 0.05}),
    ("twin_head_height_of_a_scan", _TWIN, _SCANNED | {"scan": _SCAN, "head_height_cv": 0.05}),
    ("twin_head_height_unseen", _TWIN, {"patients": ["brain/healthy"], "head_height_cv": 0.05}),
    ("twin_structure_empty", _TWIN, {"patients": ["brain/healthy"], "patient_options": {}}),
    ("twin_structure_of_a_scan", _TWIN, _SCANNED | {"scan": _SCAN, "patient_options": {"details": ["gyri"]}}),
    ("twin_sex_without_age", _TWIN, {"patients": ["brain/healthy"], "patient_options": {"sex": "male"}}),
    ("twin_age_descends", _TWIN, {"patients": ["brain/healthy"], "patient_options": {"age_years": [60, 40]}}),
    ("twin_age_of_a_knee", _TWIN, {"patients": ["knee/healthy"], "patient_options": {"age_years": [40, 60]}}),
    ("twin_interaction_of_one", _TWIN, {"patients": ["brain/tumour"], "patient_options": {"interaction": "combined"}}),
    ("twin_structure_below_the_slices", _TWIN, {"patients": ["brain/healthy"], "patient_options": {"details": ["hippocampus"]}}),
    ("twin_ageing_without_age", _TWIN, {"patients": ["brain/healthy"], "patient_options": {"ageing_per_decade": 0.1}}),
    ("twin_ageing_of_a_heart", _TWIN, _HEART | {"patient_options": {"age_years": [40, 60], "ageing_per_decade": 0.1}}),
    ("twin_heart_sized_twice", _TWIN, _HEART | {"patient_options": {"age_years": [40, 60]}, "heart_function": {"heart": {"ejection_fraction": 0.6}}}),
    ("twin_lungs_without_heart", _TWIN, {"patients": ["brain/healthy"], "patient_options": {"lungs": {}}}),
    ("twin_agent_of_a_healthy_brain", _TWIN, {"patient_options": {"contrast_agent": True}, "patients": ["brain/healthy"]}),
    ("twin_agent_in_a_course", _TWIN, _COURSE | {"patient_options": {"contrast_agent": True}}),
    ("twin_agent_twice", _TWIN, {"patient_options": {"contrast_agent": True}, "patients": ["brain/tumour"], "protocols": {"t1": {"family": "spin_echo", "tr_ms": 500, "te_ms": 15, "contrast_minutes": 5}}, "protocol_of": {"brain": ["t1"]}}),
    ("twin_organ_perfusion_of_a_brain", _TWIN, {"patients": ["brain/healthy"], "patient_options": {"organ_perfusion": True}}),
    ("twin_organ_perfusion_unread", _TWIN, _HEART | {"patients": ["prostate/healthy"], "protocol_of": {"prostate": ["p"]}, "scanners": {"a": {"snr0": {"prostate": 6}}}, "patient_options": {"organ_perfusion": True}}),
    ("twin_lungs_without_breath", _TWIN, _HEART | {"patient_options": {"lungs": {}}}),
    ("twin_lungs_too_deep", _TWIN, _HEART | {"physiology": {"breathing": True}, "patient_options": {"lungs": {"rest_ml": 400}}}),
    ("twin_magnetic_of_a_knee", _TWIN, {"patients": ["knee/healthy"], "protocol_of": {"knee": ["t1w"]}, "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "magnetic_tissue": {}}),
    ("twin_magnetic_of_nothing", _TWIN, {"magnetic_tissue": {"field": False}}),
    ("twin_bleeds_of_nothing", _TWIN, {"magnetic_tissue": {"bleeds": {"brain": {}}}}),
    ("twin_bleeds_of_no_class", _TWIN, {"magnetic_tissue": {"bleeds": {"brain/haemorrhage": {"microbleeds": {"count": [1, 2]}}}}}),
    ("twin_bleed_ages_backwards", _TWIN, {"magnetic_tissue": {"bleeds": {"brain": {"haematoma": {"age_days": [3, 2]}}}}}),
    ("twin_iron_that_nothing_sees", _TWIN, {"patients": ["brain/healthy"], "magnetic_tissue": {"iron": {}, "field": False}, "r2_prime": "off"}),
    ("twin_body_without_class", _TWIN, {"connected_body": {}}),
    ("twin_body_of_a_disease", _TWIN, _BODY | {"patients": ["connected_body/tumour"]}),
    ("twin_body_healthy_with_parts", _TWIN, _BODY | {"connected_body": {"parts": ["brain/tumour"]}}),
    ("twin_body_with_a_knee", _TWIN, _BODY | _ILL | {"connected_body": {"parts": ["knee/cartilage_damage"]}}),
    ("twin_body_with_a_heart_and_a_thorax", _TWIN, _BODY | _ILL | {"connected_body": {"parts": ["heart/infarct/chronic", "thorax/pneumonia"]}}),
    ("twin_body_part_twice", _TWIN, _BODY | _ILL | {"connected_body": {"parts": ["brain/tumour", "brain/stroke/acute"]}}),
    ("twin_body_healthy_part", _TWIN, _BODY | _ILL | {"connected_body": {"parts": ["brain/healthy"]}}),
    ("twin_body_susceptibility", _TWIN, _BODY | {"susceptibility": True}),
    ("twin_body_interaction", _TWIN, _BODY | _ILL | {"connected_body": {"parts": ["brain/tumour+multiple_sclerosis"]}, "patient_options": {"interaction": "combined"}}),
    ("twin_body_of_the_other_sex", _TWIN, _BODY | {"patient_options": {"age_years": [30, 60], "sex": "female"}}),
    ("twin_several_diseases_scan", _TWIN, _SCANNED | {"scan": _SCAN, "tissue_cv": 0.1}),
    ("twin_disease_without_name", _TWIN, {"patients": ["brain/tumour+"]}),
    ("twin_diseases_with_generators", _TWIN, {"patients": ["brain/stroke/acute+tumour"], "generators": {"brain/stroke": [{"name": "analytic"}]}}),
    ("draw_unequal_pair", _TWIN, {"patients": ["brain/healthy"], "protocols": {"t2w": {"tr_ms": 4000, "te_ms": 90, "draw": {"te_ms": [80, 100]}}, "dwi": {"tr_ms": 4000, "te_ms": 90, "b_value": 1000}}, "protocol_of": {"brain": ["t2w", "dwi"]}}),
    ("draw_patient_with_susceptibility", _TWIN, {"susceptibility": True, "patients_draw": {"severity": [0.5, 1]}}),
    ("draw_patient_all_healthy", _TWIN, {"patients": ["brain/healthy"], "patients_draw": {"severity": [0.5, 1]}}),
    ("draw_patient_lesion_of_the_healthy", _TWIN, {"patients": ["brain/healthy"], "patients_draw": {"through_lesion": True}}),
    ("twin_disease_off_the_slice", _TWIN, _HEART | {"patients": ["abdomen/gallstones"], "protocol_of": {"abdomen": ["p"]}, "scanners": {"a": {"snr0": {"abdomen": 6}}}}),
    ("draw_patient_hours_unread", _TWIN, {"patients": ["brain/tumour"], "patients_draw": {"hours": [1, 3]}}),
    ("draw_patient_territory_unread", _TWIN, {"patients": ["brain/tumour"], "patients_draw": {"territory": ["MCA"]}}),
    ("twin_growth_days_reversed", "FisherKppGenerator", {"name": "fisher_kpp", "days": [480, 180]}),
    ("twin_growth_never_visible", "FisherKppGenerator", {"name": "fisher_kpp", "days": [180, 480], "visible_density": 0.5}),
    ("twin_kan_two_sources", "KanGenerator", {"name": "kan", "checkpoint": "a.pt", "coefficient_std": 0.1}),
    ("twin_kan_short_coefficients", "KanGenerator", {"name": "kan", "reaction_coefficients": [1.0]}),
    ("twin_learned_without_checkpoint", "LearnedGenerator", {"name": "learned"}),
    ("twin_course_without_course", _TWIN, {"item": "course"}),
    ("twin_course_of_a_healthy_patient", _TWIN, {**_TWO_CONTRASTS, "item": "course", "course": {}}),
    ("twin_course_days_reversed", "ScannerTwinCourseSchema", {"now_days": [90, 30]}),
    ("twin_stack_without_neighbors", _TWIN, {"item": "stack"}),
    ("twin_volume_without_block", _TWIN, {"item": "volume"}),
    ("twin_volume_odd_partitions", "ScannerTwinVolumeSchema", {"partitions": 7}),
    ("twin_volume_spin_echo", _TWIN, {"item": "volume", "volume": {}, "patients": ["brain/healthy"], "protocols": {"a": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"brain": ["a"]}}),
    ("twin_volume_closed_family", _TWIN, {"item": "volume", "patients": ["brain/healthy"], "protocol_of": {"brain": ["a"]}, "volume": {}, "protocols": {"a": {"family": "mprage", "tr_ms": 2000, "ti_ms": 900, "te_ms": 4, "flip_deg": 8}}}),
    ("twin_volume_closed_min_amplitude", _TWIN, {"item": "volume", "volume": {}, "patients": ["brain/healthy"], "protocols": {"a": {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 9, "min_amplitude": 0.01}}, "protocol_of": {"brain": ["a"]}}),
    ("twin_volume_imaging_unknown", "ScannerTwinVolumeSchema", {"imaging": "fft"}),
    ("twin_motion_through_plane_on_scan", _TWIN, {"patients": ["brain/healthy"], "scanners": {"s": {"snr0": {"brain": 9.0}, "errors": {"motion": {"kind": "step", "translation_mm": 1.0, "through_plane": True}}}}}),
    ("twin_motion_through_plane_with_profile", "ScannerTwinErrorsSchema", {"slice_profile": "bloch", "motion": {"kind": "step", "translation_mm": 1.0, "through_plane": True}}),
    ("twin_view_order_unknown", "ScannerTwinProtocolSchema", {"family": "fast_spin_echo", "tr_ms": 4000, "te_ms": 16, "echo_train": 4, "echo_spacing_ms": 8, "view_order": "spiral"}),
    ("twin_view_order_unread", "ScannerTwinProtocolSchema", {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 9, "view_order": "linear"}),
    ("twin_view_order_on_scan", _TWIN, {"patients": ["brain/healthy"], "protocols": {"a": {"family": "fast_spin_echo", "tr_ms": 4000, "te_ms": 16, "echo_train": 4, "echo_spacing_ms": 8, "view_order": "linear"}}, "protocol_of": {"brain": ["a"]}}),
    ("twin_fse_train_angles", "ScannerTwinProtocolSchema", {"family": "fast_spin_echo", "tr_ms": 4000, "te_ms": 16, "echo_train": 4, "echo_spacing_ms": 8, "refocus_deg": [150, 150]}),
    ("twin_nonselective_on_scan", _TWIN, {"patients": ["brain/healthy"], "protocols": {"a": {"family": "fast_spin_echo", "tr_ms": 4000, "te_ms": 16, "echo_train": 4, "echo_spacing_ms": 8, "selective": False}}, "protocol_of": {"brain": ["a"]}}),
    ("twin_volume_fse_bent_closed", _TWIN, {"item": "volume", "volume": {}, "patients": ["brain/healthy"], "protocols": {"a": {"family": "fast_spin_echo", "tr_ms": 4000, "te_ms": 16, "echo_train": 4, "echo_spacing_ms": 8}}, "protocol_of": {"brain": ["a"]}, "scanners": {"s": {"snr0": {"brain": 9.0}, "errors": {"gradient_nonlinearity": {"z": {"z3": 1.0}}}}}}),
    ("twin_pulse_design_unread", "DesignSchema", {"cutoff": 0.1}),
    ("twin_pulse_design_adiabatic", "DesignSchema", {"design": "adiabatic"}),
    ("twin_pulses_of_a_file", _TWIN, _one_scanner({}, protocols={"a": {"file": "a.seq", "pulses": {"excitation": {}}}}, protocol_of={"brain": ["a"]})),
    ("twin_pulses_beside", _TWIN, _OFF | {"protocols": {"g": _SPOKES | {"pulses": {"slice_offset_mm": 9.0}}}}),
    ("twin_fat_lines_moving", _TWIN, {"patients": ["abdomen/healthy"], "protocol_of": {"abdomen": ["t1w"]}, "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "scanners": {"s": {"snr0": {"abdomen": 9.0}}}, "physiology": {"heartbeat": False}, "fat_spectrum": True}),
    ("twin_geometry_close", "GeometryCheckSchema", {"spacing_mm": 20}),
    ("twin_geometry_too_wide", _TWIN, _one_scanner({}, geometry_check={"spacing_mm": 95}, protocols={"t1w": {"tr_ms": 500, "te_ms": 15}}, protocol_of={"brain": ["t1w"]})),
    ("twin_geometry_too_coarse", _TWIN, _one_scanner({}, geometry_check={}, matrix=32, protocols={"t1w": {"tr_ms": 500, "te_ms": 15}}, protocol_of={"brain": ["t1w"]})),
    ("twin_limits_nothing", "SequenceLimitsSchema", {}),
    ("twin_limits_unread", "SequenceLimitsSchema", {"b1_ut": 20, "reach_m": 0.5}),
    ("twin_limits_hardware_axes", "SequenceLimitsSchema", {"pns_percent": 80, "hardware": {"x": {"tau_ms": [0.2, 0.03, 3], "weights": [0.4, 0.1, 0.5], "stim_limit_t_m_s": 30, "g_scale": 0.3}}}),
    ("twin_family_unserved", _TWIN, _one_scanner({}, protocols={"a": {"family": "vessel_encoded_labelling"}}, protocol_of={"brain": ["a"]})),
    ("twin_image_of_one", _TWIN, _one_scanner({}, protocols={"a": {"family": "gradient_echo", "tr_ms": 100, "te_ms": 8, "flip_deg": 20, "image": 1}}, protocol_of={"brain": ["a"]})),
    ("twin_sequence_of_a_file", _TWIN, _one_scanner({}, protocols={"a": {"file": "a.seq", "sequence": {"acceleration": 2}}}, protocol_of={"brain": ["a"]})),
    ("twin_sequence_elsewhere", _TWIN, _one_scanner({}, protocols={"a": {"family": "gradient_echo", "tr_ms": 100, "te_ms": 8, "flip_deg": 20, "sequence": {"partitions": 8}}}, protocol_of={"brain": ["a"]})),
    ("twin_sequence_unknown", _TWIN, _one_scanner({}, protocols={"a": {"family": "gradient_echo", "tr_ms": 100, "te_ms": 8, "flip_deg": 20, "sequence": {"bends": 8}}}, protocol_of={"brain": ["a"]})),
    ("twin_sequence_twice", _TWIN, _one_scanner({}, protocols={"a": {"family": "steam", "tr_ms": 900, "te_ms": 50, "sequence": {"te_ms": 9}}}, protocol_of={"brain": ["a"]})),
    ("twin_sequence_of_the_protocol", _TWIN, _one_scanner({}, protocols={"a": {"family": "gradient_echo", "tr_ms": 100, "te_ms": 8, "flip_deg": 20, "sequence": {"dummies": 8}}}, protocol_of={"brain": ["a"]})),
    ("twin_sequence_and_preset", _TWIN, _one_scanner({"acceleration": 2.0}, protocols={"a": {"family": "gradient_echo", "tr_ms": 100, "te_ms": 8, "flip_deg": 20, "sequence": {"acceleration": 2}}}, protocol_of={"brain": ["a"]})),
    ("twin_family_without_pulses", _TWIN, _one_scanner({}, protocols={"a": {"family": "ultrashort_echo", "tr_ms": 9, "flip_deg": 9}}, protocol_of={"brain": ["a"]})),
    ("twin_label_without_asl", _TWIN, _one_scanner({}, protocols={"a": {"family": "pseudo_continuous_labelling", "te_ms": 40, "pulses": {}}}, protocol_of={"brain": ["a"]})),
    ("twin_steam_with_ivim", _TWIN, _one_scanner({}, protocols={"a": {"family": "steam", "tr_ms": 900, "te_ms": 50}}, protocol_of={"brain": ["a"]}, ivim={})),
    ("twin_beats_of_its_own", _TWIN, _one_scanner({}, patients=["heart/healthy"], protocols={"a": {"family": "molli", "tr_ms": 6}}, protocol_of={"heart": ["a"]}, physiology={})),
    ("twin_multislice_of_a_slice", _TWIN, _one_scanner({}, protocols={"a": {"family": "multislice_gradient_echo", "tr_ms": 200, "te_ms": 8, "flip_deg": 20, "pulses": {}}}, protocol_of={"brain": ["a"]})),
    ("twin_caipi_between_bands", _TWIN, {"item": "volume", "patients": ["brain/healthy"], "protocol_of": {"brain": ["a"]}, "volume": {"imaging": "engine"}, "protocols": {"a": {"family": "multislice_gradient_echo", "tr_ms": 200, "te_ms": 8, "flip_deg": 20, "pulses": {}, "sequence": {"bands": 2, "caipi_shift": 3}}}}),
    ("twin_magnet_along_the_bore", _TWIN, _one_scanner({"magnet": {}})),
    ("twin_magnet_spread", _TWIN, _one_scanner({"b0_axis": "x", "magnet": {"strength_spread": 0.5}})),
    ("twin_magnet_coefficient", _TWIN, _slab(scanner={"b0_axis": "x", "magnet": {}, "errors": {"line_terms": {"warming": {"c_per_s": 1, "ppm_per_c": -300}}}})),
    ("twin_sphere_without_array", _TWIN, _one_scanner({"coils": {"kind": "dielectric", "dielectric": {"body": "sphere"}}})),
    ("twin_loop_of_a_cylinder", _TWIN, _one_scanner({"coils": {"kind": "dielectric", "dielectric": {"loop_radius_mm": 40}}})),
    ("twin_snr_unset", _TWIN, _one_scanner({"snr0": {}})),
    ("twin_snr_twice", _TWIN, _one_scanner({"snr_preset": "halbach_47mt_head"})),
    ("twin_receive_empty", "ReceiveSchema", {}),
    ("twin_interference_empty", "InterferenceSchema", {}),
    ("twin_echo_empty", "EchoErrorSchema", {}),
    ("twin_receive_coils", _TWIN, _heard({"interference": {"spikes": {"per_second": 1, "strength": 1, "coils": [[1, 0]]}}})),
    ("twin_receive_tone_outside", _TWIN, _heard({"interference": {"lines": [{"frequency_hz": 9e4, "strength": 1}]}})),
    ("twin_receive_echo_along_z", _TWIN, _heard({"echo": {"shift": [0, 0, 1]}})),
    ("twin_receive_echo_moving", _TWIN, _heard({"echo": {"shift": [1, 0, 0]}}) | {"patients": ["abdomen/healthy"], "protocol_of": {"abdomen": ["g"]}, "scanners": {"a": {"snr0": {"abdomen": 9}, "receive": {"echo": {"shift": [1, 0, 0]}}}}, "physiology": {"heartbeat": False}}),
    ("twin_receive_band_two_scans", _TWIN, _heard({"band": {"filter_hz": 1e4}}, target_averages=2)),
    ("twin_receive_draw_of_nothing", _TWIN, _one_scanner({"draw": {"coil_q": [20, 60]}})),
    ("twin_session_drift_nothing", _TWIN, _heard(None, scanner={"session_drift": {"minutes_apart": 5}}, item="session", protocols={"g": {"tr_ms": 500, "te_ms": 15}, "h": {"tr_ms": 900, "te_ms": 60}}, protocol_of={"brain": ["g", "h"]})),
    ("twin_drift_of_a_slice_played", _TWIN, _heard(None, scanner={"concomitant": True, "errors": {"line_terms": {"field_drift": {"hz_per_s": 1}}}})),
    ("twin_drift_of_a_slice_averaged", _TWIN, _heard(None, scanner={"errors": {"line_terms": {"field_drift": {"hz_per_s": 1}}}}, averages=2)),
    ("twin_prescan_nothing", _TWIN, _one_scanner({"prescan": {}})),
    ("twin_prescan_gain", _TWIN, _one_scanner({"prescan": {"gain_error": 0.1}})),
    ("twin_prescan_limit", _TWIN, _one_scanner({"prescan": {"max_shim_hz": 9.0, "shim_order": 0}})),
    ("twin_prescan_two_shims", _TWIN, _one_scanner({"prescan": {"max_shim_hz": 9.0, "shim_order": 1}}, susceptibility=True)),
    ("twin_solver_without_file", _TWIN, _one_scanner({"coils": {"kind": "solver"}})),
    ("twin_solver_across_the_bore", _TWIN, _one_scanner({"b0_axis": "x", "coils": {"kind": "solver", "solver": {"file": "a.npz"}}})),
    ("twin_solver_drawn_field", _TWIN, _one_scanner({"draw": {"field_t": {"low": 2.9, "high": 3.1}}, "coils": {"kind": "solver", "solver": {"file": "a.npz"}}})),
    ("twin_line_terms_empty", "LineTermsSchema", {}),
    ("twin_line_terms_two_drifts", "LineTermsSchema", {"field_drift": {"hz_per_s": 1}, "warming": {"c_per_s": 1}}),
    ("twin_line_terms_time", "LineTermsSchema", {"eddy_b0": [["x", 1.0, 0.0]]}),
    ("twin_line_terms_one_axis", "LineTermsSchema", {"eddy_cross": [["x", "x", 0.1, 5.0]]}),
    ("twin_drift_time", "FieldDriftSchema", {"settling": [[1.0, 0.0]]}),
    ("twin_drift_nothing", "WarmingSchema", {}),
    ("twin_line_terms_engine", _TWIN, _slab(imaging="engine")),
    ("twin_line_terms_family", _TWIN, _slab({"family": "fast_spin_echo", "tr_ms": 4000, "te_ms": 16, "echo_train": 4, "echo_spacing_ms": 8})),
    ("twin_line_terms_averages", _TWIN, _slab({"averages": 2})),
    ("twin_line_terms_blood", _TWIN, _slab(anatomy="abdomen", blood_flow={})),
    ("twin_line_terms_concomitant", _TWIN, _slab(scanner={"concomitant": True})),
    ("twin_wire_coil_above_its_field", _TWIN, {"patients": ["brain/healthy"], "scanners": {"s": {"snr0": {"brain": 9.0}, "field_t": 3.0, "coils": {"kind": "loop_ring"}}}}),
    ("twin_dielectric_below_its_field", _TWIN, {"patients": ["brain/healthy"], "scanners": {"s": {"snr0": {"brain": 9.0}, "field_t": 0.5, "coils": {"kind": "dielectric"}}}}),
    ("twin_dielectric_above_its_field", _TWIN, {"patients": ["brain/healthy"], "scanners": {"s": {"snr0": {"brain": 9.0}, "field_t": 14.0, "coils": {"kind": "dielectric"}}}}),
    ("twin_wire_coil_range_crosses", _TWIN, {"patients": ["brain/healthy"], "scanners": {"s": {"snr0": {"brain": 9.0}, "field_t": 1.0, "b0_axis": "x", "coils": {"kind": "solenoid"}, "draw": {"field_t": {"low": 0.5, "high": 3.0}}}}}),
    ("twin_high_field_kind_unread", _TWIN, {"patients": ["brain/healthy"], "scanners": {"s": {"snr0": {"brain": 9.0}, "field_t": 1.0, "coils": {"kind": "loop_ring", "high_field_kind": "seeded"}}}}),
    ("twin_ideal_spoiling_unread", "ScannerTwinProtocolSchema", {"family": "balanced_ssfp", "tr_ms": 5, "flip_deg": 30, "ideal_spoiling": True}),
    ("twin_growth_grid_without_growth", _TWIN, {"growth_grid_mm": 1.0}),
    ("twin_generator_unknown", _TWIN, {"generators": {"brain/tumour": {"name": "neural"}}}),
    ("twin_generator_no_class", _TWIN, {"generators": {"brain/glioma": {"name": "analytic"}}}),
    ("twin_generator_no_site", _TWIN, {"generators": {"knee/cartilage_damage": {"name": "fisher_kpp"}}}),
    ("twin_generator_course_learned", _TWIN, {"item": "course", "course": {}, "patients": ["brain/tumour"], "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}, "pdw": {"tr_ms": 4000, "te_ms": 15}}, "protocol_of": {"brain": ["t1w", "pdw"]}, "growth_grid_mm": 2.0, "generators": {"brain/tumour": {"name": "learned", "checkpoint": "a.pt"}}}),
    ("twin_generator_listed_twice", _TWIN, {"generators": {"brain/tumour": [{"name": "analytic"}, {"name": "analytic"}]}}),
    ("twin_generator_learned_body", _TWIN, {"protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"prostate": ["t1w"]}, "patients": ["prostate/cancer"], "matrix": 128, "generators": {"prostate/cancer": {"name": "learned", "checkpoint": "a.pt"}}, "growth_grid_mm": 2.0}),
    ("twin_generator_learned_volume", _TWIN, {"item": "volume", "volume": {}, "patients": ["brain/tumour"], "protocols": {"t1w": {"family": "gradient_echo", "tr_ms": 30, "te_ms": 5, "flip_deg": 20}}, "protocol_of": {"brain": ["t1w"]}, "generators": {"brain/tumour": {"name": "learned", "checkpoint": "a.pt"}}, "growth_grid_mm": 2.0}),
    ("twin_generator_learned_grid", _TWIN, {"generators": {"brain/tumour": {"name": "learned", "checkpoint": "a.pt"}}}),
    ("twin_measured_volunteer_twice", "MeasuredPatientsSchema", _MAPS | {"probe": ["a"]}),
    ("twin_measured_pattern_no_map", "MeasuredPatientsSchema", _MAPS | {"pattern": "{volunteer}.nii"}),
    ("twin_measured_slices_reversed", "MeasuredPatientsSchema", _MAPS | {"slices": [9, 3]}),
    ("twin_measured_more_layers_than_slices", "MeasuredPatientsSchema", _MAPS | {"layers": 8}),
    ("twin_measured_no_source", "MeasuredPatientsSchema", _MAPS | {"pattern": None}),
    ("twin_measured_pattern_and_layout", "MeasuredPatientsSchema", _MAPS | {"layout": "cambridge_mrf"}),
    ("twin_measured_layout_unknown", "MeasuredPatientsSchema", _LAYOUT | {"layout": "ixi"}),
    ("twin_measured_layout_of_pattern", "MeasuredPatientsSchema", _MAPS | {"repeat": 1}),
    ("twin_measured_layout_incomplete", "MeasuredPatientsSchema", _LAYOUT | {"root": None}),
    ("twin_measured_layout_person_unknown", "MeasuredPatientsSchema", _LAYOUT | {"train": ["Sub1_rep2"]}),
    ("twin_measured_layout_no_adc", "MeasuredPatientsSchema", _LAYOUT | {"adc": True}),
    ("twin_measured_scanner_mislabelled", "MeasuredPatientsSchema", _LAYOUT | {"scanners": ["3T_SiteB"]}),
    ("twin_measured_scanner_unknown", "MeasuredPatientsSchema", _LAYOUT | {"scanners": ["7T"]}),
    ("twin_measured_scanner_other_field", "MeasuredPatientsSchema", _LAYOUT | {"scanners": ["1_5T_SiteA"]}),
    ("twin_measured_scanner_twice", "MeasuredPatientsSchema", _LAYOUT | {"scanners": ["3T_SiteA", "3T_SiteA"]}),
    ("twin_measured_repeat_unknown", "MeasuredPatientsSchema", _LAYOUT | {"repeat": 3}),
    ("twin_protocol_matrix_too_fine", _TWIN, {"protocols": {"t1w": {"tr_ms": 500, "te_ms": 15, "matrix": 256}}}),
    ("twin_min_amplitude_unread", _TWIN, {"protocols": {"t1w": {"tr_ms": 500, "te_ms": 15, "min_amplitude": 0.01}}}),
    ("twin_held_out_declared", _TWIN, {"held_out_as_validation": True}),
    ("twin_heldout_scanner_unknown", _TWIN, {"heldout_scanners": ["halbach"]}),
    ("twin_heldout_scanner_repeated", _TWIN, {"heldout_scanners": ["nominal", "nominal"]}),
    ("twin_heldout_scanner_all", _TWIN, {"heldout_scanners": ["nominal"]}),
    ("twin_averages_none", _TWIN, {"protocols": {"t1w": {"tr_ms": 500, "te_ms": 15, "averages": 0}}}),
    ("twin_averages_too_many", _TWIN, {"protocols": {"t1w": {"tr_ms": 500, "te_ms": 15, "averages": 33}}}),
    ("twin_averages_of_a_course", _TWIN, {"item": "course", "course": {}, "patients": ["brain/healthy"], "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15, "averages": 2}, "pdw": {"tr_ms": 4000, "te_ms": 15}}, "protocol_of": {"brain": ["t1w", "pdw"]}}),
    ("twin_scanner_fat_of_no_protocol", _TWIN, {"scanners": {"a": {"snr0": {"brain": 9, "knee": 9}, "fat_suppression": {"flair": 1.0}}}}),
    ("twin_scanner_fat_over_one", _TWIN, {"scanners": {"a": {"snr0": {"brain": 9, "knee": 9}, "fat_suppression": 1.5}}}),
    ("twin_radial_with_shifted_echo", _TWIN, {**_OFF, "protocols": {"g": {**_SPOKES, "echo_shift": 1.0}}}),
    ("twin_radial_of_a_volume", _TWIN, {**_OFF, "item": "volume", "volume": {}}),
    ("twin_radial_full_spokes_nonselective", _TWIN, {**_OFF, "protocols": {"g": {**_SPOKES, "selective": False}}}),
    ("twin_radial_part_of_a_step", _TWIN, {**_OFF, "scanners": {"a": {"snr0": {"brain": 9}, "acceleration": 2.5}}}),
    ("twin_spiral_no_interleave_left", _TWIN, {**_OFF, "protocols": {"g": {**_SPOKES, "family": "spiral", "interleaves": 3}}, "scanners": {"a": {"snr0": {"brain": 9}, "acceleration": 4.0}}}),
    ("twin_radial_artefacts", _TWIN, {**_OFF, "scanners": {"a": {"snr0": {"brain": 9}, "acceleration": 4.0, "artefacts": {"spike": 0.1}}}}),
    ("twin_radial_target_undersampled", _TWIN, {**_OFF, "protocols": {"g": {**_SPOKES, "spokes": 100}}}),
    ("twin_spiral_without_interleaves", _TWIN, {**_OFF, "protocols": {"g": {**_SPOKES, "family": "spiral"}}}),
    ("twin_head_without_its_block", _TWIN, {"patients": ["brain/head"]}),
    ("twin_head_that_breathes", _TWIN, {"patients": ["brain/head"], "protocol_of": {"brain": ["t1w"]}, "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "head": _T1W, "physiology": {}}),
    ("twin_head_depths_backwards", "HeadPatientsSchema", _T1W | {"below_top_mm": [60, 30]}),
    ("twin_head_fluid_brighter_than_grey", "HeadPatientsSchema", _T1W | {"fluid": 0.8}),
    ("twin_head_value_of_no_tissue", "HeadPatientsSchema", _T1W | {"values": {"bone": {"t1_ms": 400}}}),
    ("twin_course_values_of_no_treatment", _TWIN, {**_COURSE, "course": {"treatments": ["none", "surgery"], "treatment_values": {"chemotherapy": {"cycles": 3}}}}),
    ("twin_course_drug_beyond_the_cycle", _TWIN, {**_COURSE, "course": {"treatment_values": {"chemotherapy": {"on_days": 40}}}}),
    ("twin_published_unread", _TWIN, {"published_values": ["permeability"]}),
    ("twin_published_at_another_field", _TWIN, {"published_values": ["tissue"], "field_t": 1.5}),
    ("twin_published_in_a_scan", _TWIN, _SCANNED | {"scan": _SCAN, "published_values": ["tissue"]}),
    ("twin_brain_t1_without_a_brain", _TWIN, {"published_values": ["brain_t1"], "patients": ["knee/healthy"], "protocol_of": {"knee": ["t1w"]}, "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "scanners": {"a": {"snr0": {"knee": 9}}}}),
    ("twin_permeability_without_leakage", "ScannerTwinBolusSchema", {"kind": "bolus", "permeability": {"tumour_rim": (0.1, 0.2, 0.05)}}),
    ("twin_implant_of_no_class", _TWIN, {"implants": {"heart": {"kind": "screw", "at_mm": [0, 0, 0]}}}),
    ("twin_implant_of_no_kind", _TWIN, {"implants": {"brain": {"kind": "tooth", "at_mm": [0, 0, 0]}}}),
    ("twin_implant_in_a_measured_person", _TWIN, _SCANNED | {"scan": _LABELS, "implants": {"brain": {"kind": "screw", "at_mm": [0, 0, 0]}}}),
    ("twin_implant_in_a_cut_body", _TWIN, {"patients": ["connected_body/healthy"], "connected_body": {}, "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"connected_body": ["t1w"]}, "scanners": {"a": {"snr0": {"connected_body": 9}}}, "implants": {"connected_body": {"kind": "screw", "at_mm": [0, 0, 0]}}}),
    ("twin_implant_beside_dephasing", _TWIN, {"susceptibility": True, "susceptibility_dephasing": True, "implants": {"brain": {"kind": "screw", "at_mm": [0, 0, 0]}}}),
    ("twin_implant_in_a_series", _TWIN, {**_COURSE, "implants": {"brain": {"kind": "screw", "at_mm": [0, 0, 0]}}}),
    ("twin_labelled_without_its_class", _TWIN, {"labelled": {"pattern": "/x/{subject}.nii", "names": {0: "background", 1: "white_matter"}, "slice_mm": 5.0, "train": ["a"], "probe": ["b"], "heldout": ["c"]}}),
    ("twin_labelled_without_its_block", _TWIN, _HEAD | {"labelled": None}),
    ("twin_labelled_in_two_sets", _TWIN, _HEAD | {"labelled": {"pattern": "/x/{subject}.nii", "names": {0: "background", 1: "white_matter"}, "slice_mm": 5.0, "train": ["a"], "probe": ["b"], "heldout": ["c"]} | {"probe": ["a"]}}),
    ("twin_labelled_without_subject", _TWIN, _HEAD | {"labelled": {"pattern": "/x/{subject}.nii", "names": {0: "background", 1: "white_matter"}, "slice_mm": 5.0, "train": ["a"], "probe": ["b"], "heldout": ["c"]} | {"pattern": "/x.nii"}}),
    ("twin_labelled_that_breathes", _TWIN, _HEAD | {"physiology": {}}),
    ("twin_labelled_with_iron", _TWIN, _HEAD | {"magnetic_tissue": {"iron": {"putamen": [1, 2]}}}),
    ("twin_labelled_field_drawn", _TWIN, _HEAD | {"scanners": {"a": {"snr0": {"brain": 12}, "draw": {"field_t": {"low": 1, "high": 3}}}}}),
    ("twin_labelled_slab_of_other_slices", _TWIN, _HEAD | {"item": "volume", "volume": {"partitions": 4, "slice_mm": 3.0}, "protocols": {"t1w": _GRE}}),
    ("twin_labelled_heights_backwards", _TWIN, _HEAD | {"labelled": _HEAD["labelled"] | {"slice_z_mm": [5, -5]}}),
    ("twin_labelled_values_of_no_label", _TWIN, _HEAD | {"labelled": _HEAD["labelled"] | {"values": {"csf": {"t1_ms": 4000}}}}),
    ("twin_labelled_heart", _TWIN, _HEAD | {"patients": ["heart/labelled"], "protocol_of": {"heart": ["t1w"]}}),
    ("twin_labelled_that_moves_with_its_field", _TWIN, _HEAD | {"susceptibility": True, "patient_field": "tissue"}),
    ("twin_fibres_unread", _TWIN, {"patients": ["brain/healthy"], "protocols": {"g": _GRE}, "protocol_of": {"brain": ["g"]}, "fibres": {}}),
    ("twin_fibres_beside_a_tensor", _TWIN, {"diffusion_tensor": True, "fibres": {}}),
    ("twin_fibres_of_an_abdomen", _TWIN, {"patients": ["abdomen/healthy"], "protocols": {"d": _DWI}, "protocol_of": {"abdomen": ["d"]}, "fibres": {}}),
    ("twin_fibres_in_a_scan", _TWIN, _SCANNED | {"scan": _LABELS, "protocols": {"d": _DWI}, "protocol_of": {"brain": ["d"]}, "fibres": {}}),
    ("twin_fibres_without_pulses", _TWIN, {"patients": ["brain/healthy"], "protocols": {"d": _DWI}, "protocol_of": {"brain": ["d"]}, "fibres": {"axon_radius_um": 3.0}}),
    ("twin_fibres_pulses_too_long", _TWIN, {"patients": ["brain/healthy"], "protocols": {"d": _DWI}, "protocol_of": {"brain": ["d"]}, "fibres": {"axon_radius_um": 3.0, "pulses_ms": [40, 80]}}),
    ("twin_course_twice", _TWIN, {**_COURSE, "patients": ["brain/stroke/acute+stroke/chronic"]}),
    ("twin_course_of_a_dementia_and_a_tumour", _TWIN, {**_COURSE, "patients": ["brain/dementia/temporal+tumour"]}),
    ("twin_course_of_a_disease_nobody_has", _TWIN, {**_COURSE, "course": {"diseases": {"stroke": {}}}}),
    ("twin_course_bleeds_after_the_treatment", _TWIN, {**_COURSE, "course": {"diseases": {"tumour": {"bleeding": {"day": [0, 90]}}}}}),
    ("twin_course_bleeds_backwards", _TWIN, {**_COURSE, "course": {"diseases": {"tumour": {"bleeding": {"day": [9, 0]}}}}}),
    ("twin_course_treated_after_the_scan", _TWIN, {**_COURSE, "course": {"treatment_start_days": 60}}),
    ("twin_growth_core_below_the_rim", _TWIN, {**_COURSE, "generators": {"brain/tumour": {"name": "heterogeneous", "fields": {"rim": 0.95}}}}),
    ("twin_schedule_beyond_the_run", _TWIN, {**_BOLD, "functional": {"volumes": 16, "paradigm": {"kind": "schedule", "conditions": [{"onsets_s": [40], "durations_s": 1}]}}}),
    ("twin_schedule_durations_short", _TWIN, {**_BOLD, "functional": {"paradigm": {"kind": "schedule", "conditions": [{"onsets_s": [4, 9], "durations_s": [1]}]}}}),
    ("twin_hrf_of_rest", _TWIN, {**_BOLD, "functional": {"paradigm": {"kind": "rest"}, "hrf": {"response_delay_s": 5}}}),
    ("twin_hrf_cut_short", _TWIN, {**_BOLD, "functional": {"hrf": {"length_s": 5}}}),
    ("twin_inserted_class_unknown", _TWIN, {"inserted_lesions": {"heart/healthy": {"kind": "ms_lesion", "radius_mm": [2, 5]}}}),
    ("twin_inserted_in_the_wrong_anatomy", _TWIN, {"inserted_lesions": {"knee/healthy": {"kind": "ms_lesion", "radius_mm": [2, 5]}}}),
    ("twin_inserted_kind_unknown", _TWIN, {"inserted_lesions": {"brain/healthy": {"kind": "cyst", "radius_mm": [2, 5]}}}),
    ("twin_inserted_in_the_wrong_tissue", _TWIN, {"inserted_lesions": {"brain/healthy": {"kind": "ms_lesion", "radius_mm": [2, 5], "tissues": ["csf"]}}}),
    ("twin_inserted_radius_reversed", _TWIN, {"inserted_lesions": {"brain/healthy": {"kind": "ms_lesion", "radius_mm": [5, 2]}}}),
    ("twin_inserted_in_a_series", _TWIN, {**_BOLD, "inserted_lesions": {"brain/healthy": {"kind": "ms_lesion", "radius_mm": [2, 5]}}}),
    ("twin_knee_adc_without_a_knee", _TWIN, {**_BOLD, "knee_adc": True}),
    ("twin_dielectric_values_of_seeded_coils", _TWIN, {"scanners": {"a": {"snr0": {"brain": 9, "knee": 9}, "coils": {"dielectric": {"eps_r": 50}}}}}),
    ("twin_dielectric_array_inside_the_head", _TWIN, {"field_t": 7.0, "scanners": {"a": {"snr0": {"brain": 9, "knee": 9}, "coils": {"kind": "dielectric", "dielectric": {"array_radius_mm": 100}}}}}),
    ("twin_recon_of_rows", _TWIN, {"protocols": {"t1w": {"tr_ms": 500, "te_ms": 15, "recon": "least_squares"}}, "protocol_of": {"brain": ["t1w"], "knee": ["t1w"]}}),
    ("twin_inserted_in_a_scan_without_labels", _TWIN, _SCANNED | {"scan": _SCAN, "inserted_lesions": {"brain/scan": {"kind": "ms_lesion", "radius_mm": [2, 5]}}}),
    ("twin_r2_prime_of_a_knee", _TWIN, {"r2_prime": {}}),
    ("twin_r2_prime_unread", _TWIN, {"patients": ["brain/healthy"], "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"brain": ["t1w"]}, "r2_prime": {}}),
    ("twin_r2_prime_of_a_tissue_unknown", _TWIN, {**_OFF, "protocols": {"g": _SPOKES}, "r2_prime": {"fat": 1}}),
    ("twin_r2_prime_negative", _TWIN, {**_OFF, "protocols": {"g": _SPOKES}, "r2_prime": {"csf": -1}}),
    ("twin_r2_prime_published_below_the_fields", _TWIN, {**_OFF, "protocols": {"g": _SPOKES}, "field_t": 0.1, "r2_prime": "published"}),
    ("twin_r2_prime_of_one_signal_per_cell", _TWIN, {"scan_sum": "separable", "r2_prime": "assumed"}),
    ("twin_r2_prime_of_a_frozen_image", _TWIN, _SCANNED | {"scan": _SCAN, "r2_prime": "assumed"}),
    ("twin_r2_prime_of_a_course", _TWIN, {**_COURSE, "r2_prime": "published"}),
    ("twin_shim_without_gas", _TWIN, {"susceptibility_shim": 1}),
    ("twin_patient_field_without_gas", _TWIN, {"patient_field": "tissue"}),
    ("twin_patient_field_of_a_course", _TWIN, {**_COURSE, "patient_field": "tissue"}),
    ("twin_fat_pulse_of_water", _TWIN, {"protocols": {"t1w": _pulse(offset_ppm=0)}}),
    ("twin_fat_pulse_too_often", _TWIN, {"protocols": {"t1w": _pulse(every_ms=12)}}),
    ("twin_fat_pulse_without_room", _TWIN, {**_OFF, "protocols": {"g": _pulse() | {"tr_ms": 30}}}),
    ("twin_fat_pulse_that_inverts", _TWIN, {**_OFF, "protocols": {"g": _pulse(ti_ms=100, family="inversion_recovery")}}),
    ("twin_fat_pulse_under_motion", _TWIN, {**_OFF, "protocols": {"g": _pulse()}, "scanners": {"a": {"snr0": {"brain": 9}, "errors": {"motion": {"kind": "step", "translation_mm": 2, "rotation_deg": 2}}}}}),
    ("twin_fat_pulse_of_a_moving_run", _TWIN, {**_BOLD, "functional": {"nuisance": "published"}, "protocols": {"b": {**_BOLD["protocols"]["b"], "fat_suppression": {"every_ms": 70}}}}),
    ("scan_fit_limits_unread", "ScannedPatientsSchema", _SCAN | {"fit_limits": {"max_misfit": 4}}),
    ("mixed_off_the_twin_route", _D, {"dataset_type": "m4raw", "mixed": {"real_share": 0.5, "real": _REAL}}),
    ("mixed_images", _D, {**_MIX, "domain": {"output": "image"}, "mixed": {"real_share": 0.5, "real": _REAL}}),
    ("mixed_share_of_all", _D, {**_MIX, "mixed": {"real_share": 1.0, "real": _REAL}}),
    ("mixed_real_unknown_key", _D, {**_MIX, "mixed": {"real_share": 0.5, "real": {**_REAL, "batchsize": 2}}}),
    ("mixed_real_route", _D, {**_MIX, "mixed": {"real_share": 0.5, "real": {**_REAL, "dataset_type": "kspace"}}}),
    ("mixed_pairs_without_target_scan", _D, {**_MIX, "mixed": {"real_share": 0.5, "real": {**_REAL, "dataset_type": "nifti_paired"}}}),
    ("mixed_pairs_of_another_view", _D, {**_MIX, "domain": {"output": "image"}, "scanner_twin": _PAIR_TWIN, "mixed": {"real_share": 0.5, "real": {**_REAL, "dataset_type": "nifti_paired"}}}),
    ("mixed_simulated_input_of_kspace", _D, {**_MIX, "mixed": {"real_share": 0.5, "real": _REAL, "simulated_input": _NEW_INPUT}}),
    ("mixed_simulated_input_reversed", _D, _pairs({"pairing": {"contrasts": ["T1w"], "bidirectional_mode": "hf_to_ulf"}})),
    ("mixed_simulated_input_contrasts", _D, _pairs(contrast_fit={"T2w": "T2w"})),
    ("mixed_simulated_input_range", _D, _pairs(noise_scale=[1.0, 0.5])),
    ("mixed_simulated_input_of_sessions", _D, {**_SMIX, "mixed": {"real_share": 0.5, "real_sessions": _SESSIONS, "simulated_input": _NEW_INPUT}}),
    ("mixed_real_test_split", _D, {**_MIX, "mixed": {"real_share": 0.5, "real": {**_REAL, "enable_test_split": True, "source": {"test_index_path": _TMP}}}}),
    ("mixed_batch_sizes", _D, {**_MIX, "mixed": {"real_share": 0.5, "real": {**_REAL, "loader": {"batch_size": 4}}}}),
    ("sessions_and_scans", _D, {**_SMIX, "mixed": {"real_share": 0.5, "real": _REAL, "real_sessions": _SESSIONS}}),
    ("sessions_contrast_twice", _D, {**_SMIX, "mixed": {"real_share": 0.5, "real_sessions": {**_SESSIONS, "contrasts": [_T1, _T1]}}}),
    ("sessions_coil_contrast_unknown", _D, {**_SMIX, "mixed": {"real_share": 0.5, "real_sessions": {**_SESSIONS, "coil_maps_contrast": "PD"}}}),
    ("sessions_off_the_twin_route", _D, {"dataset_type": "m4raw", "mixed": {"real_share": 0.5, "real_sessions": _SESSIONS}}),
    ("sessions_kspace", _D, {**_SMIX, "domain": {"output": "kspace", "target_channels": 8}, "mixed": {"real_share": 0.5, "real_sessions": _SESSIONS}}),
    ("sessions_with_groups", _D, {**_SMIX, "groups": {"required_axes": ["site"]}, "mixed": {"real_share": 0.5, "real_sessions": _SESSIONS}}),
    ("sessions_row_lines", _D, {**_SMIX, "scanner_twin": _SIM, "mixed": {"real_share": 0.5, "real_sessions": _SESSIONS}}),
    ("sessions_target_protocol", _D, {**_SMIX, "scanner_twin": {**_SIM, "phase_encode_axis": -1, "target_protocol": "t2w"}, "mixed": {"real_share": 0.5, "real_sessions": _SESSIONS}}),
    ("sessions_other_protocols", _D, {**_SMIX, "mixed": {"real_share": 0.5, "real_sessions": {**_SESSIONS, "contrasts": [_T1, {"contrast": "T2", "protocol": "pdw"}]}}}),
    ("sessions_validate_real_without_people", _D, {**_SMIX, "mixed": {"real_share": 0.5, "validate_real": True, "real_sessions": _SESSIONS}}),
    ("sessions_all_reps_maps", _D, {**_SMIX, "mixed": {"real_share": 0.5, "real_sessions": {**_SESSIONS, "coil_maps_recipe": "all_reps_mean"}}}),
    ("session_files_validate_real", _D, {**_SMIX, "mixed": {"real_share": 0.5, "validate_real": True, "session_files": {"folder": _TMP}}}),
    ("session_files_slice_mm", _D, {**_SMIX, "mixed": {"real_share": 0.5, "session_files": {"folder": _TMP, "contrasts": [{**_T1, "slice_mm": 5.0}]}}}),
    ("session_files_contrast_twice", _D, {**_SMIX, "mixed": {"real_share": 0.5, "session_files": {"folder": _TMP, "contrasts": [_T1, _T1]}}}),
    ("session_files_other_protocol", _D, {**_SMIX, "mixed": {"real_share": 0.5, "session_files": {"folder": _TMP, "contrasts": [{"contrast": "SWI", "protocol": "swi"}]}}}),
    ("twin_scan_sum_unknown", _TWIN, {"scan_sum": "direct"}),
    ("twin_line_axis_unknown", _TWIN, {"phase_encode_axis": 0}),
    ("twin_line_axis_of_a_stack", _TWIN, {"item": "stack", "slices": 1, "phase_encode_axis": -1, "patients": ["brain/healthy"], "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}, "pdw": {"tr_ms": 4000, "te_ms": 15}}, "protocol_of": {"brain": ["t1w", "pdw"]}}),
    ("twin_line_axis_with_tensor", _TWIN, {"phase_encode_axis": -1, "diffusion_tensor": True, "patients": ["brain/healthy"], "protocols": {"dwi": {"tr_ms": 4000, "te_ms": 90, "b_value": 1000}}, "protocol_of": {"brain": ["dwi"]}}),
    ("twin_line_pattern_unknown", _TWIN, {"scanners": {"a": {"snr0": {"brain": 9, "knee": 9}, "line_pattern": "poisson"}}}),
    ("twin_line_pattern_part_of_a_step", _TWIN, {"scanners": {"a": {"snr0": {"brain": 9, "knee": 9}, "line_pattern": "equispaced", "acceleration": 2.5}}}),
    ("twin_head_offset_along_z", _TWIN, {"scanners": {"a": {"snr0": {"brain": 9, "knee": 9}, "head_offset_mm": {"z": [0, 5]}}}}),
    ("twin_head_offset_of_a_knee", _TWIN, {"scanners": {"a": {"snr0": {"brain": 9, "knee": 9}, "head_offset_mm": {"y": [0, 5]}}}}),
    ("twin_maps_unknown", _TWIN, {"scanners": {"a": {"snr0": {"brain": 9, "knee": 9}, "coils": {"maps": "birdcage"}}}}),
    ("twin_espirit_exact_phase", _TWIN, {"scanners": {"a": {"snr0": {"brain": 9, "knee": 9}, "coils": {"maps": "espirit"}}}}),
    ("twin_map_phase_unknown", _TWIN, {"scanners": {"a": {"snr0": {"brain": 9, "knee": 9}, "coils": {"map_phase": "second_coil"}}}}),
    ("twin_play_sum_unknown", _TWIN, {"play_sum": "pixels"}),
    ("twin_contrast_count_reversed", "ScannerTwinContrastSetsSchema", {"count": [3, 2]}),
    ("twin_contrast_required_twice", "ScannerTwinContrastSetsSchema", {"count": [2, 2], "required": ["t1w", "t1w"]}),
    ("twin_contrast_required_unknown", _TWIN, _TWO_CONTRASTS | {"contrast_sets": {"count": [1, 2], "required": ["t2w"]}}),
    ("twin_contrast_count_above_inputs", _TWIN, _TWO_CONTRASTS | {"contrast_sets": {"count": [1, 3]}}),
    ("twin_contrast_of_a_labelling_pair", _TWIN, _TWO_CONTRASTS | {"contrast_sets": {"count": [1, 2]}, "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15, "asl": "control"}, "pdw": {"tr_ms": 500, "te_ms": 15, "asl": "label"}}}),
    ("twin_matrix_odd", _TWIN, {"matrix": 65}),
    ("twin_patients_repeated", _TWIN, {"patients": ["brain/healthy", "brain/healthy"]}),
    ("twin_measured_undeclared", _TWIN, {"patients": ["brain/measured"]}),
    ("twin_measured_other_field", _TWIN, {"patients": ["brain/measured"], "measured": _MAPS | {"field_t": 1.5}}),
    ("twin_session_two_anatomies", _TWIN, {"item": "session"}),
    ("twin_protocol_unknown", _TWIN, {"protocol_of": {"brain": ["t1w", "nope"]}}),
    ("twin_protocol_unused", _TWIN, {"protocol_of": {"brain": ["t1w"]}}),
    ("twin_patient_malformed", _TWIN, {"patients": ["elbow/healthy"]}),
    ("twin_anatomy_without_entry", _TWIN, {"fov_mm": {"brain": 224}}),
    ("twin_physiology_moves_nothing", _TWIN, {"physiology": {"breathing": False, "heartbeat": False}}),
    ("twin_filling_at_rest", _TWIN, {"patients": ["heart/healthy"], "protocol_of": {"heart": ["g"]}, "protocols": {"g": {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 15, "ecg_gated": True}}, "scanners": {"a": {"snr0": {"heart": 6}}}, "physiology": {"filling": "early_and_atrial"}}),
    ("twin_target_gate_ungated", _TWIN, {"patients": ["heart/healthy"], "protocol_of": {"heart": ["g"]}, "protocols": {"g": {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 15, "ecg_gated": False}}, "scanners": {"a": {"snr0": {"heart": 6}}}, "physiology": {"target_phase": "gate"}}),
    ("twin_target_gate_missed", _TWIN, {"patients": ["heart/healthy"], "protocol_of": {"heart": ["g"]}, "protocols": {"g": {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 15, "ecg_gated": True}}, "scanners": {"a": {"snr0": {"heart": 6}}}, "physiology": {"target_phase": "gate", "missed_triggers": 0.1}}),
    ("twin_target_gate_item", _TWIN, {"patients": ["heart/healthy"], "protocol_of": {"heart": ["g", "h"]}, "protocols": {"g": {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 15, "ecg_gated": True}, "h": {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 5, "ecg_gated": True}}, "scanners": {"a": {"snr0": {"heart": 6}}}, "item": "session", "physiology": {"target_phase": "gate"}}),
    ("twin_filling_still", _TWIN, {"patients": ["heart/healthy"], "protocol_of": {"heart": ["g"]}, "protocols": {"g": {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 15, "ecg_gated": False}}, "scanners": {"a": {"snr0": {"heart": 6}}}, "physiology": {"heartbeat": False, "filling": "one_wave"}}),
    ("twin_physiology_still_anatomy", _TWIN, {"physiology": {}}),
    ("twin_gate_without_heartbeat", _TWIN, {"protocols": {"t1w": {"tr_ms": 500, "te_ms": 15, "ecg_gated": True}}, "protocol_of": {"brain": ["t1w"], "knee": ["t1w"]}}),
    ("twin_shots_without_gate", _TWIN, {"protocols": {"t1w": {"tr_ms": 500, "te_ms": 15, "shots_per_beat": 4}}}),
    ("twin_gas_of_measured", _TWIN, {"patients": ["brain/measured"], "measured": _MAPS, "susceptibility": True}),
    ("twin_flow_nothing_on", _TWIN, {"blood_flow": {"inflow": False, "velocity_phase": False}}),
    ("twin_flow_no_direction", _TWIN, {"blood_flow": {"direction": [0, 0, 0]}}),
    ("twin_flow_without_blood", _TWIN, {"blood_flow": {}}),
    ("twin_dephasing_without_gas", _TWIN, {"susceptibility_dephasing": True}),
    ("twin_flow_of_measured", _TWIN, {"patients": ["brain/measured", "heart/healthy"], "measured": _MAPS, "blood_flow": {}, "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"brain": ["t1w"], "heart": ["t1w"]}}),
    ("scan_source_two", "ScanSourceSchema", _SOURCE | {"root": "d", "profile": "p"}),
    ("scan_source_no_profile", "ScanSourceSchema", {"root": "d", "contrasts": _SOURCE["contrasts"]}),
    ("scan_labels_missing", "ScanLabelsSchema", {"source": "files", "contrast": "T1"}),
    ("scan_labels_unread", "ScanLabelsSchema", _CLUSTER | {"pattern": "x"}),
    ("scan_labels_order", "ScanLabelsSchema", _CLUSTER | {"order": ["csf"]}),
    ("scan_keys_of_object", "ScannedPatientsSchema", _SCAN | {"fit_noise_fraction": 0.02}),
    ("scan_values_unread", "ScannedPatientsSchema", _SCAN | {"tissue_values": {"csf": {"t1_ms": 1, "t2_ms": 1}}}),
    ("scan_shares", "ScannedPatientsSchema", _SCAN | {"probe_fraction": 0.6, "heldout_fraction": 0.5}),
    ("scan_slices", "ScannedPatientsSchema", _SCAN | {"slices": [9, 3]}),
    ("scan_frozen_two", "ScannedPatientsSchema", _SCAN | {"sources": {"brain": _TWO}}),
    ("scan_fit_one", "ScannedPatientsSchema", _SCAN | {"object": "fit", "fit_noise_fraction": 0.02, "fit_max_undetermined": 0.5}),
    ("scan_labels_contrast", "ScannedPatientsSchema", _LABELS | {"labels": _CLUSTER | {"contrast": "T2"}}),
    ("scan_cluster_knee", "ScannedPatientsSchema", _LABELS | {"sources": {"knee": _SOURCE}}),
    ("twin_scan_stage", _TWIN, {"patients": ["brain/scan/x"], "scan": _SCAN}),
    ("twin_scan_undeclared", _TWIN, {"patients": ["brain/scan"]}),
    ("twin_scan_and_measured", _TWIN, {"patients": ["brain/scan", "brain/measured"], "scan": _SCAN, "measured": _MAPS, "protocols": _SCANNED["protocols"], "protocol_of": _SCANNED["protocol_of"]}),
    ("twin_scan_field", _TWIN, _SCANNED | {"field_t": 1.5, "scan": _SCAN}),
    ("twin_ivim_unweighted", _TWIN, {"ivim": {}, "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"brain": ["t1w"], "knee": ["t1w"]}}),
    ("twin_spin_nothing", "ScannerTwinSpinPhysicsSchema", {}),
    ("twin_spin_beside", _TWIN, {"spin_physics": {"blood_history": {}}}),
    ("twin_spin_motion", _TWIN, {"spin_physics": {"follow_motion": True}}),
    ("twin_spin_turn", _TWIN, {"patients": ["brain/healthy"], "spin_physics": {"follow_motion": True}, "scanners": {"a": {"snr0": {"brain": 9}, "errors": {"motion": {"kind": "drift", "rotation_deg": 5.0}}}}}),
    ("twin_spin_library", _TWIN, {"spin_physics": {"pools": {"kind": "fibres", "axon_radius_um": 3.0}}}),
    ("twin_tracer_knee", _TWIN, _TRACER | {"patients": ["knee/healthy"], "protocol_of": {"knee": ["p"]}}),
    ("twin_tracer_map", _TWIN, _TRACER | {"tracer": {"agent": {"kind": "labelled_blood"}, "target": "cbv"}}),
    ("twin_tracer_motion", _TWIN, _TRACER | {"scanners": {"a": {"snr0": {"brain": 9}, "errors": {"motion": {"kind": "drift"}}}}}),
    ("twin_tracer_short", _TWIN, _TRACER | {"tracer": {"agent": {"kind": "bolus", "images": 3}}}),
    ("twin_tracer_label", _TWIN, _TRACER | {"tracer": {"agent": {"kind": "labelled_blood"}}}),
    ("twin_tracer_library", _TWIN, _TRACER | {"tracer": {"agent": {"kind": "bolus", "cbf": {"no_tissue": 3}}}}),
    ("twin_trace_without_tensor", _TWIN, {"protocols": {"d": {"tr_ms": 4000, "te_ms": 90, "b_value": 800, "b_axis": "trace"}}, "protocol_of": {"brain": ["d"]}, "patients": ["brain/healthy"]}),
    ("twin_asl_without_label", _TWIN, {"item": "session", "patients": ["brain/healthy"], "protocols": {"c": {"tr_ms": 4000, "te_ms": 20, "asl": "control"}, "t": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"brain": ["c", "t"]}}),
    ("twin_target_on_scan", _TWIN, _SESSION | {"item": "scan", "target_protocol": "after"}),
    ("twin_target_scan_of_a_knee", _TWIN, _PAIR_TWIN | {"patients": ["knee/healthy"], "protocol_of": {"knee": ["a"]}}),
    ("twin_target_scan_unnamed", _TWIN, _PAIR_TWIN | {"protocol_of": {"brain": ["a", "b"]}}),
    ("twin_target_scan_unplayed", _TWIN, _PAIR_TWIN | {"target_scan": {"field_t": 3.0, "protocol_for": {"a": "b", "c": "b"}}}),
    ("twin_target_scan_unknown", _TWIN, _PAIR_TWIN | {"protocols": {"a": {"tr_ms": 2000, "te_ms": 100}}}),
    ("twin_target_scan_averages", _TWIN, _PAIR_TWIN | {"protocols": {"a": {"tr_ms": 2000, "te_ms": 100, "target_averages": 4}, "b": {"tr_ms": 4000, "te_ms": 80}}}),
    ("twin_target_unknown", _TWIN, _SESSION | {"target_protocol": "later"}),
    ("twin_target_of_labelling_pair", _TWIN, _SESSION | {"target_protocol": "l", "protocols": {"c": {"tr_ms": 4000, "te_ms": 20, "asl": "control"}, "l": {"tr_ms": 4000, "te_ms": 20, "asl": "label"}}, "protocol_of": {"brain": ["c", "l"]}}),
    ("twin_asl_pair_differs", _TWIN, {"item": "session", "patients": ["brain/healthy"], "protocols": {"c": {"tr_ms": 4000, "te_ms": 20, "asl": "control"}, "l": {"tr_ms": 3000, "te_ms": 20, "asl": "label"}}, "protocol_of": {"brain": ["c", "l"]}}),
    ("twin_slab_vessels_of_a_slice", _TWIN, _FLOW_SLAB | {"item": "scan", "volume": None, "protocols": {"g": {**_GRE, "ideal_spoiling": False}}, "blood_flow": {"vessels": {}}}),
    ("twin_slab_one_velocity", _TWIN, _FLOW_SLAB | {"blood_flow": {"systolic_cm_s": 50}}),
    ("twin_slab_no_vessels", _TWIN, _FLOW_SLAB | {"patients": ["knee/healthy"], "protocol_of": {"knee": ["g"]}, "scanners": {"a": {"snr0": {"knee": 6}}}}),
    ("twin_slab_jet_peak", _TWIN, _FLOW_SLAB | {"blood_flow": {"vessels": {"jet": {"vessel": "aorta", "peak_cm_s": [200, 300]}}}}),
    ("twin_slab_with_motion", _TWIN, _FLOW_SLAB | {"patients": ["heart/healthy"], "protocol_of": {"heart": ["g"]}, "scanners": {"a": {"snr0": {"heart": 6}}}, "physiology": {}}),
    ("twin_slab_stenosis_outside", _TWIN, _FLOW_SLAB | {"blood_flow": {"vessels": {"jet": {"vessel": "aorta", "centre_mm": 500}}}}),
    ("twin_velocity_slab_stenosis_outside", _TWIN, _FLOW_SCAN | {"phase_contrast": {"volume": {}, "jet": {"vessel": "aorta", "centre_mm": -500}}}),
    ("twin_velocity_slab_stride", _TWIN, _FLOW_SCAN | {"phase_contrast": {"volume": {"readout_stride": 500}}}),
    ("twin_velocity_slab_equispaced", _TWIN, _FLOW_SCAN | {"phase_contrast": {"volume": {}}, "scanners": {"a": {"snr0": {"heart": 6}, "line_pattern": "equispaced"}}}),
    ("twin_velocity_jet_place_in_a_slice", _TWIN, _FLOW_SCAN | {"phase_contrast": {"jet": {"vessel": "aorta", "length_mm": 20}}}),
    ("twin_velocity_paths_of_a_heart", _TWIN, _FLOW_SCAN | {"phase_contrast": {"cerebral_vessels": "path"}}),
    ("twin_velocity_path_with_a_peak", _TWIN, _FLOW_SCAN | {"patients": ["brain/healthy"], "protocol_of": {"brain": ["pc"]}, "scanners": {"a": {"snr0": {"brain": 6}}}, "phase_contrast": {"cerebral_vessels": "path", "jet": {"vessel": "middle_cerebral_left", "peak_cm_s": [100, 200]}}}),
    ("twin_csf_of_a_heart", _TWIN, _FLOW_SCAN | {"phase_contrast": {"csf": {}, "heart_phases": 4}}),
    ("twin_csf_over_the_mean_beat", _TWIN, _CSF_SCAN | {"phase_contrast": {"csf": {}}}),
    ("twin_csf_slab_at_a_height", _TWIN, _CSF_SCAN | {"phase_contrast": {"heart_phases": 4, "volume": {}, "csf": {"slice_z_mm": 9}}}),
    ("twin_csf_slab_with_speeds", _TWIN, _CSF_SCAN | {"phase_contrast": {"heart_phases": 4, "volume": {}, "speed_scale": [0.8, 1.2], "csf": {}}}),
    ("twin_csf_aqueduct_elsewhere", _TWIN, _CSF_SCAN | {"phase_contrast": {"heart_phases": 4, "csf": {"aqueduct_mm": [1.9, 1.9]}}}),
    ("twin_csf_aqueduct_too_thin", _TWIN, _CSF_SCAN | {"phase_contrast": {"heart_phases": 4, "csf": {"aqueduct_mm": [0.5, 1.9], "slice_z_mm": -20}}}),
    ("twin_csf_aqueduct_of_nothing", _TWIN, _CSF_SCAN | {"phase_contrast": {"csf": {"aqueduct_mm": [0, 1.9]}}}),
    ("twin_csf_unordered", _TWIN, _CSF_SCAN | {"phase_contrast": {"csf": {"net_ml_min": [0, -1]}}}),
    ("twin_csf_breath_too_long", _TWIN, _CSF_SCAN | {"phase_contrast": {"csf": {"breath": {"phase": [0, 2]}}}}),
    ("twin_velocity_family_of_a_scan", _TWIN, _FLOW_SCAN | {"item": "scan", "phase_contrast": None}),
    ("twin_velocity_of_a_knee", _TWIN, _FLOW_SCAN | {"patients": ["knee/healthy"], "protocol_of": {"knee": ["pc"]}, "scanners": {"a": {"snr0": {"knee": 6}}}}),
    ("twin_velocity_off_centre", _TWIN, _FLOW_SCAN | {"scanners": {"a": {"snr0": {"heart": 6}, "offset_mm": 5}}}),
    ("twin_velocity_vessel_unknown", _TWIN, _FLOW_SCAN | {"phase_contrast": {"speeds": {"carotid": {"systolic_cm_s": [80, 90], "diastolic_cm_s": [20, 30]}}}}),
    ("twin_velocity_jet_elsewhere", _TWIN, _FLOW_SCAN | {"phase_contrast": {"jet": {"vessel": "vena_cava"}}}),
    ("twin_velocity_jet_closed", "ScannerTwinJetSchema", {"vessel": "aorta", "narrowing": [0.5, 0.95]}),
    ("twin_vessels_turbulence_without_a_stenosis", _TWIN, _FLOW_SCAN | {"phase_contrast": {"volume": {}, "vessel_physics": {"turbulence": True}}}),
    ("twin_vessels_walls_of_one_phase", _TWIN, _FLOW_SCAN | {"phase_contrast": {"volume": {}, "vessel_physics": {"walls": True}}}),
    ("twin_vessels_walls_of_nothing", _TWIN, _FLOW_SCAN | {"phase_contrast": {"volume": {}, "vessel_physics": {"walls": {}}}}),
    ("twin_vessels_walls_too_soft", _TWIN, _FLOW_SCAN | {"phase_contrast": {"volume": {}, "vessel_physics": {"walls": {"aorta": 0.5}}}}),
    ("twin_vessels_walls_of_another", _TWIN, _FLOW_SCAN | {"phase_contrast": {"volume": {}, "heart_phases": 4, "vessel_physics": {"walls": {"renal_left": 0.1}}}}),
    ("twin_disease_without_a_net", _TWIN, _net_scan("abdomen", {"aneurysm": _SAC})),
    ("twin_disease_plaque_without_a_jet", _TWIN, _net_scan("neck", {"branching": True, "plaque": {}})),
    ("twin_disease_of_no_part", _TWIN, _net_scan("abdomen", {"branching": True, "aneurysm": _SAC | {"part": "carotid"}})),
    ("twin_disease_sac_unplaced", _TWIN, _net_scan("abdomen", {"branching": True, "aneurysm": {"part": "aorta"}})),
    ("twin_disease_sac_off_its_part", _TWIN, _net_scan("abdomen", {"branching": True, "aneurysm": _SAC | {"at_mm": 5000}})),
    ("twin_disease_sac_neck_too_thin", _TWIN, _net_scan("abdomen", {"branching": True, "aneurysm": _SAC | {"neck_mm": [0.5, 16]}})),
    ("twin_disease_sac_half_placed", _TWIN, _net_scan("abdomen", {"branching": True, "aneurysm": {"part": "aorta", "at_mm": 9}})),
    ("twin_disease_sac_unordered", _TWIN, _net_scan("abdomen", {"branching": True, "aneurysm": _SAC | {"dome_mm": [30, 20]}})),
    ("twin_disease_sac_wider_neck", _TWIN, _net_scan("abdomen", {"branching": True, "aneurysm": _SAC | {"neck_mm": [16, 40]}})),
    ("twin_disease_sac_neck_alone", _TWIN, _net_scan("brain", {"branching": True, "aneurysm": {"part": "basilar", "neck_mm": [3, 4]}})),
    ("twin_disease_sac_no_vortex", _TWIN, _net_scan("abdomen", {"branching": True, "aneurysm": _SAC | {"vortex": 0}})),
    ("twin_disease_plaque_too_much", _TWIN, _net_scan("neck", {"branching": True, "plaque": {"lipid": 0.8, "calcium": 0.4}})),
    ("twin_disease_separation_elsewhere", _TWIN, _net_scan("neck", {"branching": True, "separation": _NECK | {"parent": "carotid_right.common"}})),
    ("twin_disease_swirl_of_a_net", _TWIN, _net_scan("neck", {"branching": True, "swirl": {"vessel": "carotid_left", "share": 0.3}})),
    ("twin_disease_swirl_of_nothing", _TWIN, _net_scan("abdomen", {"swirl": {"vessel": "aorta", "share": 0}})),
    ("twin_vessels_neck_without_a_net", _TWIN, _net_scan("neck", {"walls": True}, heart_phases=4)),
    ("twin_vessels_fork_of_an_abdomen", _TWIN, _net_scan("abdomen", {"branching": True, "fork_mm": [0, 5]})),
    ("twin_vessels_fork_unordered", _TWIN, _net_scan("neck", {"branching": True, "fork_mm": [5, 0]})),
    ("twin_flow_field_beside_a_jet", _TWIN, _FLOW_SCAN | {"phase_contrast": {"flow_field": {"file": "a.npz"}, "jet": {"vessel": "aorta"}}}),
    ("twin_flow_field_format", _TWIN, _FLOW_SCAN | {"phase_contrast": {"flow_field": {"file": "a.mat"}}}),
    ("twin_flow_field_mirrored", _TWIN, _FLOW_SCAN | {"phase_contrast": {"flow_field": {"file": "a.npz", "rotation": [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]}}}),
    ("twin_vessels_no_net_of_a_heart", _TWIN, _FLOW_SCAN | {"phase_contrast": {"volume": {}, "vessel_physics": {"branching": True}}}),
    ("twin_vessels_sex_without_a_net", _TWIN, _FLOW_SCAN | {"phase_contrast": {"volume": {}, "vessel_physics": {"sex": "female"}}}),
    ("twin_vessels_net_too_coarse", _TWIN, _FLOW_SLAB | {"blood_flow": {"vessels": {"vessel_physics": {"branching": True}}}}),
    ("twin_great_vessels_order", "GreatVesselsSchema", {"output_l_min": [6.0, 5.0]}),
    ("twin_great_vessels_age", "GreatVesselsSchema", {"age_years": [10.0, 20.0]}),
    ("twin_great_vessels_helix", "GreatVesselsSchema", {"helix": 0.0}),
    ("twin_great_vessels_severity", "AortaDiseaseSchema", {"name": "coarctation", "severity": [0.5, 1.5]}),
    ("twin_great_vessels_of_a_slice", _TWIN, _FLOW_SCAN | _THORAX),
    ("twin_great_vessels_without_a_net", _TWIN, _net_scan("abdomen", {"great_vessels": {}})),
    ("twin_great_vessels_of_an_abdomen", _TWIN, _net_scan("abdomen", {"branching": True, "great_vessels": {}})),
    ("twin_great_vessels_arch_of_an_abdomen", _TWIN, _net_scan("abdomen", {"branching": True, "great_vessels": {"helix": 0.2, "disease": {"name": "abdominal_aneurysm"}}}, **_LONG)),
    ("twin_great_vessels_wave_of_one_phase", _TWIN, _chest({"pulse_wave": True})),
    ("twin_great_vessels_helix_of_lungs", _TWIN, _chest({"tree": "pulmonary_arteries", "helix": 0.2})),
    ("twin_great_vessels_disease_of_another", _TWIN, _chest({"disease": {"name": "abdominal_aneurysm"}})),
    ("twin_great_vessels_disease_of_lungs", _TWIN, _chest({"tree": "pulmonary_arteries", "disease": {"name": "coarctation"}})),
    ("twin_great_vessels_disease_and_sac", _TWIN, _chest({"disease": {"name": "coarctation"}}, {"aneurysm": {"part": "aorta"}})),
    ("twin_great_vessels_disease_and_jet", _TWIN, _chest({"disease": {"name": "coarctation"}}, jet={"vessel": "aorta"})),
    ("twin_great_vessels_valve_laminar", _TWIN, _chest({"disease": {"name": "valve_stenosis"}}, profile="laminar")),
    ("twin_great_vessels_aneurysm_outside", _TWIN, _net_scan("abdomen", {"branching": True, "great_vessels": {"disease": {"name": "abdominal_aneurysm"}}})),
    ("twin_great_vessels_speeds", _TWIN, _chest({}, speeds={"thoracic_aorta": {"systolic_cm_s": [80, 90], "diastolic_cm_s": [1, 2]}})),
    ("twin_great_vessels_jet_of_the_other", _TWIN, _chest({"tree": "pulmonary_arteries"}, jet={"vessel": "aorta"})),
    ("twin_great_vessels_walls", _TWIN, _chest({}, {"walls": True}, heart_phases=4)),
    ("twin_great_vessels_sac", _TWIN, _chest({}, {"aneurysm": {"part": "aorta"}})),
    ("twin_great_vessels_short_slab", _TWIN, _chest({}, volume={"partitions": 64, "slice_mm": 3.0})),
    ("twin_vessels_physics_of_a_slice", _TWIN, _FLOW_SCAN | {"phase_contrast": {"vessel_physics": {"walls": True}}}),
    ("twin_vessels_chamber_that_reverses", _TWIN, _FLOW_SCAN | {"phase_contrast": {"speeds": {"left_ventricle": {"systolic_cm_s": [80, 90], "diastolic_cm_s": [20, 30], "reversal_cm_s": [5, 10]}}}}),
    ("twin_vessels_chamber_with_a_wave", _TWIN, _FLOW_SCAN | {"phase_contrast": {"speeds": {"left_ventricle": {"systolic_cm_s": [80, 90], "diastolic_cm_s": [20, 30], "wave": [0, 1]}}}}),
    ("twin_vessels_wave_and_reversal", "ScannerTwinVesselSchema", {"systolic_cm_s": [80, 90], "diastolic_cm_s": [20, 30], "reversal_cm_s": [5, 10], "wave": [0, 1]}),
    ("twin_vessels_wave_without_a_top", "ScannerTwinVesselSchema", {"systolic_cm_s": [80, 90], "diastolic_cm_s": [20, 30], "wave": [0, 0.5]}),
    ("twin_velocity_spoiling_of_a_slab", _TWIN, _FLOW_SCAN | {"phase_contrast": {"volume": {"partitions": 8, "slice_mm": 5.0}}, "protocols": {"pc": {"family": "phase_contrast", "tr_ms": 8, "te_ms": 4, "flip_deg": 15, "ideal_spoiling": True}}}),
    ("twin_velocity_views_of_a_slice", _TWIN, _FLOW_SCAN | {"phase_contrast": {"views": 6}}),
    ("twin_velocity_lines_of_one_phase", _TWIN, _FLOW_SCAN | {"phase_contrast": {"line_sampling": "per_phase"}}),
    ("twin_velocity_lines_not_drawn", _TWIN, _FLOW_SCAN | {"phase_contrast": {"line_sampling": "per_phase", "heart_phases": 2}, "scanners": {"a": {"snr0": {"heart": 6}, "line_pattern": "equispaced"}}}),
    ("twin_cine_anatomy", _TWIN, _CINE | {"patients": ["heart/healthy", "brain/healthy"], "protocol_of": {"heart": ["c"], "brain": ["c"]}, "fov_mm": {"heart": 380.0, "brain": 224.0}, "scanners": {"a": {"snr0": {"heart": 20.0, "brain": 20.0}, "acceleration": 1.0}}}),
    ("twin_cine_play_by_tissue", _TWIN, _CINE | {"play_sum": "tissues"}),
    ("twin_cine_no_beat", _TWIN, _CINE | {"physiology": {"heartbeat": False, "levels": 6, "breathing": True}}),
    ("twin_cine_no_truth", _TWIN, _CINE | {"patients": ["heart/healthy", "heart/infarct/chronic"]}),
    ("twin_cine_start_up_gated", _TWIN, _CINE | {"protocols": {"c": _CINE_P | {"ecg_gated": True, "breath_hold": True}}, "cine": {"mode": "retrospective", "start_up": True}}),
    ("twin_cine_start_up_bent", _TWIN, _CINE | {"scanners": {"a": _CINE_S | {"concomitant": True}}, "cine": {"start_up": True}}),
    ("twin_cine_views_real_time", _TWIN, _CINE | {"cine": {"views": 4}}),
    ("twin_cine_ed_es_real_time", _TWIN, _CINE | {"cine": {"serve": "ed_es"}}),
    ("twin_cine_ed_es_irregular", _TWIN, _CINE | {"protocols": {"c": _CINE_P | {"ecg_gated": True, "breath_hold": True}}, "physiology": {"heartbeat": True, "levels": 6, "rhythm": {"kind": "atrial_fibrillation"}}, "cine": {"mode": "retrospective", "frames": 20, "target": "labels", "serve": "ed_es"}}),
    ("twin_cine_ed_es_missing", _TWIN, _CINE | {"protocols": {"c": _CINE_P | {"ecg_gated": True, "breath_hold": True}}, "cine": {"mode": "prospective", "frames": 5, "target": "labels", "serve": "ed_es"}}),
    ("twin_cine_family", _TWIN, _CINE | {"protocols": {"c": _CINE_P | {"family": "spin_echo", "tr_ms": 500, "te_ms": 20, "flip_deg": None, "pulse_ms": None}}}),
    ("twin_cine_not_gated", _TWIN, _CINE | {"cine": {"mode": "retrospective"}}),
    ("twin_cine_shots", _TWIN, _CINE | {"protocols": {"c": _CINE_P | {"ecg_gated": True, "breath_hold": True, "shots_per_beat": 4}}, "cine": {"mode": "retrospective"}}),
    ("twin_cine_gate_retrospective", _TWIN, _CINE | {"protocols": {"c": _CINE_P | {"ecg_gated": True, "breath_hold": True, "gate_ms": 10.0}}, "cine": {"mode": "retrospective"}}),
    ("twin_cine_window", _TWIN, _CINE | {"protocols": {"c": _CINE_P | {"ecg_gated": True, "breath_hold": True}}, "cine": {"mode": "prospective", "frames": 30}}),
    ("twin_cine_views_long", _TWIN, _CINE | {"protocols": {"c": _CINE_P | {"ecg_gated": True, "breath_hold": True}}, "physiology": {"heartbeat": True, "levels": 6, "rhythm": {"kind": "atrial_fibrillation"}}, "cine": {"mode": "retrospective", "views": 32}}),
    ("twin_cine_comb", _TWIN, _CINE | {"scanners": {"a": _CINE_S | {"acceleration": 2.5}}}),
    ("twin_cine_gated_comb", _TWIN, _CINE | {"protocols": {"c": _CINE_P | {"ecg_gated": True, "breath_hold": True}}, "scanners": {"a": _CINE_S | {"acceleration": 2.0}}, "cine": {"mode": "retrospective"}}),
    ("twin_cine_scanner_unread", _TWIN, _CINE | {"scanners": {"a": _CINE_S | {"center_fraction": 0.2}}}),
    ("twin_cine_motion", _TWIN, _CINE | {"scanners": {"a": _CINE_S | {"errors": {"motion": {"kind": "step", "translation_mm": 2.0}}}}}),
    ("twin_cine_eddy", _TWIN, _CINE | {"scanners": {"a": _CINE_S | {"errors": {"eddy": [[0.01, 1.0]]}}}}),
    ("twin_cine_low_field", _TWIN, _CINE | {"field_t": 0.3, "scanners": {"a": _CINE_S | {"concomitant": True, "b0_axis": "x"}}}),
    ("twin_cine_low_field_offset", _TWIN, _CINE | {"field_t": 0.064, "scanners": {"a": _CINE_S | {"concomitant": True, "offset_mm": -50.0}}}),
    ("twin_beat_range", _TWIN, _CINE | {"physiology": {"heartbeat": True, "levels": 6, "rr_ms": [900.0, 800.0]}}),
    ("twin_breath_unread", _TWIN, _CINE | {"physiology": {"breathing": False, "levels": 6, "breath_s": [3.0, 4.0]}}),
    ("twin_cine_stepped_spoiled", _TWIN, _CINE | {"cine": {"method": "stepped"}, "protocols": {"c": _CINE_P | {"family": "gradient_echo", "te_ms": 2.4, "tr_ms": 6.0}}}),
    ("twin_cine_stepped_start_up", _TWIN, _CINE | {"cine": {"method": "stepped", "start_up": True}}),
    ("twin_cine_inflow_of_none", _TWIN, _CINE | {"cine": {"inflow": True}, "heart_function": None}),
    ("twin_cine_inflow_start_up", _TWIN, _CINE | {"cine": {"inflow": True, "start_up": True}}),
    ("twin_cine_gap", _TWIN, _CINE | {"protocols": {"c": _CINE_P | {"ecg_gated": True, "breath_hold": True}}, "cine": {"mode": "retrospective", "frames": 20, "target": "labels", "serve": "ed_es", "slice_gap_mm": 2.0}}),
    ("twin_cine_stack_of_frames", _TWIN, _CINE | {"cine": {"slices": 4}}),
    ("twin_cine_stack_short", _TWIN, _CINE | {"protocols": {"c": _CINE_P | {"ecg_gated": True, "breath_hold": True}}, "cine": {"mode": "retrospective", "frames": 20, "target": "labels", "serve": "ed_es", "slices": 6}}),
    ("twin_cine_function_of_none", _TWIN, _CINE | {"heart_function": {"heart/infarct": {}}}),
    ("twin_cine_function_of_health", _TWIN, _CINE | {"heart_function": {"heart/healthy": {"wall_motion": "akinetic"}}}),
    ("twin_cine_function_order", _TWIN, _CINE | {"heart_function": {"heart/healthy": {"wall": [1.2, 0.8]}}}),
    ("twin_cine_function_range", _TWIN, _CINE | {"heart_function": {"heart/healthy": {"cavity": 3.0}}}),
    ("twin_cine_gate_ungated", _TWIN, _CINE | {"protocols": {"c": _CINE_P | {"gate_ms": 10.0}}}),
    ("twin_navigator_of_a_still_chest", _TWIN, _CINE | {"physiology": {"breathing": False, "navigator": {}}}),
    ("twin_navigator_in_real_time", _TWIN, _CINE | {"physiology": {"navigator": {}}}),
    ("twin_navigator_ungated", _TWIN, _GATED_HEART | {"protocols": {"g": _HEART_GRE}, "physiology": {"navigator": {}}}),
    ("twin_navigator_held", _TWIN, _GATED_HEART | {"protocols": {"g": _HEART_GRE | {"ecg_gated": True, "breath_hold": True}}, "physiology": {"navigator": {}}}),
    ("twin_navigator_averages", _TWIN, _GATED_HEART | {"protocols": {"g": _HEART_GRE | {"ecg_gated": True, "averages": 2}}, "physiology": {"navigator": {}}}),
    ("twin_navigator_narrow", _TWIN, _GATED_HEART | {"protocols": {"g": _HEART_GRE | {"ecg_gated": True}}, "physiology": {"navigator": {"window": 0.01}}}),
    ("twin_cine_triggers_ungated", _TWIN, _CINE | {"physiology": {"heartbeat": True, "levels": 6, "missed_triggers": 0.1}}),
    ("twin_cine_rhythm_still", _TWIN, _CINE | {"physiology": {"heartbeat": False, "levels": 6, "rhythm": {"kind": "atrial_fibrillation"}, "breathing": True}}),
    ("twin_cine_rhythm_averages", _TWIN, _CINE | {"protocols": {"c": _CINE_P | {"averages": 2}}, "physiology": {"heartbeat": True, "levels": 6, "rhythm": {"kind": "atrial_fibrillation"}}, "item": "scan", "cine": None}),
    ("twin_cine_rhythm_option", _TWIN, _CINE | {"physiology": {"heartbeat": True, "levels": 6, "rhythm": {"kind": "ectopic", "options": {"speed": 1.0}}}}),
    ("twin_series_without_a_run", _TWIN, {"item": "series"}),
    ("twin_series_size_reversed", "ScannerTwinBlocksSchema", {"on_s": [9, 5]}),
    ("twin_series_size_zero", "ScannerTwinBlocksSchema", {"off_s": 0}),
    ("twin_series_band_reversed", "ScannerTwinRestSchema", {"band_hz": [0.1, 0.01]}),
    ("twin_series_motion_of_nothing", "ScannerTwinHeadMotionSchema", {"walk_mm": 0, "walk_deg": 0, "jerk_rate": 0}),
    ("twin_series_of_a_knee", _TWIN, _SERIES | {"patients": ["knee/healthy"], "protocol_of": {"knee": ["b"]}, "scanners": {"s": {"snr0": {"knee": 9.0}, "acceleration": 1.0}}}),
    ("twin_series_veins_of_a_spin_echo", _TWIN, _SERIES | {"protocols": {"b": {"family": "spin_echo_planar", "tr_ms": 2000, "te_ms": 80, "flip_deg": 90}}, "functional": {"volumes": 32, "veins": {}}}),
    ("twin_series_veins_unread_share", _TWIN, _SERIES | {"functional": {"volumes": 32, "veins": {"vessels": ["sagittal_sinus"], "share": 0.2}}}),
    ("twin_series_echoes_of_a_spin_echo", _TWIN, _SERIES | {"protocols": {"b": {"family": "spin_echo_planar", "tr_ms": 2000, "te_ms": 80, "flip_deg": 90}}, "functional": {"volumes": 32, "echo_times_ms": [80, 160]}}),
    ("twin_series_echoes_from_another_time", _TWIN, _SERIES | {"functional": {"volumes": 32, "echo_times_ms": [20, 90]}}),
    ("twin_series_echoes_too_close", _TWIN, _SERIES | {"protocols": {"b": {"family": "echo_planar", "tr_ms": 2000, "te_ms": 70, "flip_deg": 77}}, "functional": {"volumes": 32, "echo_times_ms": [70, 80]}}),
    ("twin_series_echoes_te_too_short", _TWIN, _SERIES | {"functional": {"volumes": 32, "echo_times_ms": [2, 80]}, "protocols": {"b": {"family": "echo_planar", "tr_ms": 2000, "te_ms": 2, "flip_deg": 77}}}),
    ("twin_series_without_a_task", _TWIN, _SERIES | {"corrects": None}),
    ("twin_series_rest_with_regions", _TWIN, _SERIES | {"functional": {"volumes": 32, "regions": 3, "paradigm": {"kind": "rest"}}}),
    ("twin_series_too_short", _TWIN, _SERIES | {"functional": {"volumes": 10}}),
    ("twin_series_scan_sum", _TWIN, _SERIES | {"scan_sum": "separable"}),
    ("twin_draw_between_echoes", "ScannerTwinProtocolSchema", {"family": "fast_spin_echo", "tr_ms": 4000, "te_ms": 82, "echo_train": 16, "echo_spacing_ms": 10, "draw": {"te_ms": [81, 84]}}),
    ("twin_draw_no_whole_acceleration", "ScannerTwinPresetSchema", {"snr0": {"brain": 9.0}, "acceleration": 2.5, "draw": {"line_pattern": ["random", "equispaced"]}}),
    ("twin_series_slice_position", _TWIN, _SERIES | {"scanners": {"s": {"snr0": {"brain": 9.0}, "acceleration": 1.0, "offset_mm": 80}}}),
    ("twin_series_calibration_lines", _TWIN, _SERIES | {"scanners": {"s": {"snr0": {"brain": 9.0}, "acceleration": 1.0, "center_fraction": 0.2}}}),
    ("twin_series_motion_of_the_scanner", _TWIN, _SERIES | {"scanners": {"s": {"snr0": {"brain": 9.0}, "acceleration": 1.0, "errors": {"motion": {"kind": "step", "translation_mm": 1.0}}}}}),
    ("twin_series_of_an_echo_train", _TWIN, _SERIES | {"protocols": {"b": {"family": "fast_spin_echo", "tr_ms": 4000, "te_ms": 16, "echo_train": 4, "echo_spacing_ms": 8}}}),
    ("twin_series_without_a_flip", _TWIN, _SERIES | {"protocols": {"b": {"family": "echo_planar", "tr_ms": 2000, "te_ms": 35}}}),
    ("twin_series_with_dummies", _TWIN, _SERIES | {"protocols": {"b": {"family": "echo_planar", "tr_ms": 2000, "te_ms": 35, "flip_deg": 77, "dummies": 4}}}),
    ("twin_series_networks_too_opposed", "ScannerTwinRestSchema", {"networks": 3, "between": -0.6}),
    ("twin_series_noise_ratio_above_one", "ScannerTwinNoiseSchema", {"ratio": 1.5}),
    ("twin_series_walk_of_a_group", "ScannerTwinRunMotionSchema", {"kind": "adults", "walk_mm": 0.2}),
    ("twin_series_outside_of_discs", "ScannerTwinFunctionalSchema", {"outside": "drop"}),
    ("twin_series_network_twice", "ScannerTwinFunctionalSchema", {"networks": ["motor", "motor"]}),
    ("twin_series_networks_and_regions", "ScannerTwinFunctionalSchema", {"networks": ["motor"], "regions": 2}),
    ("twin_series_rest_of_other_networks", "ScannerTwinFunctionalSchema", {"networks": ["motor"], "paradigm": {"kind": "rest"}}),
    ("twin_series_rest_regions_of_networks", "ScannerTwinFunctionalSchema", {"networks": ["motor", "visual"], "paradigm": {"kind": "rest", "regions_per_network": 3}}),
    ("twin_series_published_rest", "ScannerTwinFunctionalSchema", {"amplitude_per_s": "published", "paradigm": {"kind": "rest"}}),
    ("twin_series_spread_too_wide", "ScannerTwinFunctionalSchema", {"amplitude_spread": [0.2, 1.0]}),
    ("twin_series_published_at_low_field", _TWIN, _SERIES | {"field_t": 0.35, "functional": {"volumes": 32, "nuisance": "published"}}),
    ("twin_series_ratio_at_another_field", _TWIN, _SERIES | {"field_t": 7.0, "functional": {"volumes": 32, "nuisance": {"noise": {"ratio": "kruger_2001"}}}}),
    ("twin_series_shared_in_a_mix", _TWIN, _SERIES | {"play_sum": "shared", "item_mix": {"scan": 0.5}}),
    ("twin_series_eeg_of_a_rest", _TWIN, _SERIES | {"functional": {"volumes": 32, "paradigm": {"kind": "rest"}, "eeg": {}}}),
    ("twin_series_eeg_of_no_condition", _TWIN, _SERIES | {"functional": {"volumes": 32, "eeg": {"condition": 1}}}),
    ("twin_series_eeg_of_single_lines", _TWIN, _SERIES | {"protocols": {"b": {"family": "gradient_echo", "tr_ms": 40, "te_ms": 30, "flip_deg": 15}}, "functional": {"volumes": 32, "eeg": {}}}),
    ("twin_saturation_ratio_of_cest", _TWIN, _SATURATION | {"saturation": _OFFSETS | {"target": "mt_ratio"}}),
    ("twin_saturation_unread_offset", _TWIN, _SATURATION | {"saturation": _PAIR | {"reference_ppm": 300.0}}),
    ("twin_saturation_asymmetry_of_what", _TWIN, _SATURATION | {"saturation": _OFFSETS}),
    ("twin_saturation_offset_not_scanned", _TWIN, _SATURATION | {"saturation": _OFFSETS | {"asymmetry_ppm": 2.0, "reference_ppm": 300.0}}),
    ("twin_saturation_reference_on_a_side", _TWIN, _SATURATION | {"saturation": _OFFSETS | {"asymmetry_ppm": 3.5, "reference_ppm": 3.5}}),
    ("twin_saturation_reference_near_water", _TWIN, _SATURATION | {"saturation": _OFFSETS | {"asymmetry_ppm": 3.5, "reference_ppm": 0.0, "scan": {"kind": "cest", "offsets_ppm": [0.0, -3.5, 3.5]}}}),
    ("twin_saturation_asymmetry_of_the_first", _TWIN, _SATURATION | {"protocols": {"p": {"family": "echo_planar", "tr_ms": 3000, "te_ms": 40, "flip_deg": 90, "dwell_us": 4.0}}, "saturation": _OFFSETS | {"asymmetry_ppm": 3.5, "reference_ppm": 300.0, "scan": {"kind": "cest", "offsets_ppm": [-3.5, 3.5, 300.0]}}}),
    ("twin_saturation_value_unread", _TWIN, _SATURATION | {"saturation": _PAIR | {"values": {"white_matter": {"amide_ratio": 0.5}}}}),
    ("twin_saturation_unknown_table", _TWIN, _SATURATION | {"saturation": _PAIR | {"table": "fitted"}}),
    ("twin_saturation_measured_unread", _TWIN, _SATURATION | {"saturation": _PAIR | {"measured": ["amide_ratio"]}}),
    ("twin_saturation_without_a_task", _TWIN, _SATURATION | {"corrects": None}),
    ("twin_saturation_scan_sum", _TWIN, _SATURATION | {"scan_sum": "separable"}),
    ("twin_saturation_of_a_spin_echo", _TWIN, _SATURATION | {"protocols": {"p": {"family": "spin_echo", "tr_ms": 500, "te_ms": 15}}}),
    ("twin_saturation_lines_not_drawn", _TWIN, _SATURATION | {"saturation": _PAIR | {"line_sampling": "per_image"}}),
    ("twin_rodent_without_its_block", _TWIN, _RODENT | {"rodent": None}),
    ("twin_rodent_slice_range", _TWIN, _RODENT | {"rodent": {"size_cv": 0.1, "z_mm": [1.0, 0.0]}}),
    ("twin_rodent_with_a_disease", _TWIN, _RODENT | {"patients": ["mouse_brain/tumour"]}),
    ("twin_rodent_as_a_human", _TWIN, _RODENT | {"tissue_cv": 0.1}),
    ("twin_rodent_at_a_clinical_field", _TWIN, _RODENT | {"field_t": 3.0}),
    ("twin_quantity_target", _TWIN, _SODIUM | {"quantity": {"scan": {"kind": "sodium"}, "target": "kpl"}}),
    ("twin_quantity_series_with_a_drift", _TWIN, _SODIUM | {"quantity": {"scan": _HEATED, "target": "series"}}),
    ("twin_quantity_without_a_task", _TWIN, _SODIUM | {"corrects": None}),
    ("twin_quantity_scan_sum", _TWIN, _SODIUM | {"scan_sum": "separable"}),
    ("twin_quantity_anatomy", _TWIN, _SODIUM | {"quantity": {"scan": {"kind": "ventilation"}, "target": "ventilation"}}),
    ("twin_quantity_family", _TWIN, _SODIUM | {"quantity": {"scan": {"kind": "carbon"}, "target": "kpl"}}),
    ("twin_quantity_unread_limit", _TWIN, _SODIUM | {"protocols": {"p": {"family": "echo_planar", "tr_ms": 3000, "te_ms": 60, "flip_deg": 30, "dwell_us": 20.0}}, "quantity": {"scan": {"kind": "carbon"}, "target": "kpl"}}),
    ("twin_quantity_fixed_flip", _TWIN, _SODIUM | {"quantity": {"scan": {"kind": "t1rho", "lock_ms": [0, 20]}, "target": "t1rho_ms"}}),
    ("twin_quantity_editing_an_image", _TWIN, _SODIUM | _PRESS | {"quantity": {"scan": _SPECTRA | {"readout": {"kind": "mega_press"}}, "target": "concentrations"}}),
    ("twin_quantity_readout_family", _TWIN, _SODIUM | {"quantity": {"scan": _SPECTRA, "target": "concentrations"}}),
    ("twin_quantity_fast_spectra", _TWIN, _SODIUM | _PRESS | {"scanners": {"s": {"snr0": {"brain": 9.0}, "acceleration": 2.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}}, "corrects": ["noise", "undersampling"], "quantity": {"scan": _SPECTRA, "target": "concentrations"}}),
    ("twin_quantity_asked_of_the_library", _TWIN, _SODIUM | {"quantity": {"scan": {"kind": "sodium", "concentrations": {"wood": 3.0}}, "target": "sodium_mm"}}),
    ("twin_saturation_draw_of_nothing", _TWIN, _SATURATION | {"saturation": _PAIR | {"draw": {}}}),
    ("twin_saturation_draw_backwards", _TWIN, _SATURATION | {"saturation": _PAIR | {"draw": {"b1_ut": [6.0, 4.0]}}}),
    ("twin_saturation_draw_without_nominal", _TWIN, _SATURATION | {"saturation": _PAIR | {"draw": {"b1_ut": [6.0, 9.0]}}}),
    ("twin_saturation_draw_on_water", _TWIN, _SATURATION | {"saturation": _PAIR | {"draw": {"offset_hz": [-100.0, 3000.0]}}}),
    ("twin_saturation_draw_of_the_offsets", _TWIN, _SATURATION | {"saturation": _OFFSETS | {"target": "series", "draw": {"offset_hz": [1000.0, 3000.0]}}}),
    ("twin_saturation_draw_that_does_not_fit", _TWIN, _SATURATION | {"saturation": _PAIR | {"draw": {"pulse_ms": [5.0, 35.0]}}}),
    ("twin_saturation_draws_averages", _TWIN, _SATURATION | {"protocols": {"p": _SATURATION["protocols"]["p"] | {"draw": {"averages": [1, 2]}}}}),
    ("twin_saturation_spread_of_nothing", _TWIN, _SATURATION | {"saturation": _PAIR | {"pool_cv": 0}}),
    ("twin_saturation_spread_unknown", _TWIN, _SATURATION | {"saturation": _PAIR | {"pool_cv": "measured"}}),
    ("twin_saturation_spread_unread", _TWIN, _SATURATION | {"saturation": _PAIR | {"pool_spatial_cv": {"white_matter": {"amide_ratio": 0.1}}}}),
    ("twin_saturation_spread_of_a_shift", _TWIN, _SATURATION | {"saturation": _PAIR | {"pool_cv": {"white_matter": {"bound_t2_us": 0.1}}}}),
    ("twin_saturation_spread_to_zero", _TWIN, _SATURATION | {"saturation": _PAIR | {"pool_cv": 0.45}}),
    ("twin_saturation_length_unread", _TWIN, _SATURATION | {"saturation": _PAIR | {"pool_cv": "table", "pool_length_mm": 15.0}}),
    ("twin_saturation_length_too_short", _TWIN, _SATURATION | {"saturation": _PAIR | {"pool_spatial_cv": "table", "pool_length_mm": 1.0}}),
    ("twin_saturation_motion_of_nothing", _TWIN, _SATURATION | {"saturation": _PAIR | {"motion": {"walk_mm": 0, "walk_deg": 0, "jerk_rate": 0}}}),
    ("twin_saturation_map_with_motion", _TWIN, _SATURATION | {"saturation": _PAIR | {"motion": {}}}),
    ("label_measures_of_a_float", "OutputChannelSchema", {"name": "labels", "label_measures": True}),
]
# fmt: on


def _facade():
    return importlib.import_module(FACADE)


def record(target: str, payload: dict) -> dict:
    """The comparable outcome of one case: ok, the pydantic errors, or a non-pydantic raise."""
    ns = _facade()
    try:
        if target == "validate_prefetch_factor":
            return {"ok": ns.validate_prefetch_factor(payload["value"])}
        if target == "DataSamplingConfigSchema.validate_patch_size":
            return {"ok": ns.DataSamplingConfigSchema.validate_patch_size(payload["value"])}
        if target == "resolve_mode":
            ns.DataConfigSchema.model_construct().resolve_mode(payload["mode"])
        else:
            getattr(ns, target).model_validate(payload)
    except ValidationError as exc:
        errors = [{"loc": list(e["loc"]), "type": e["type"], "msg": e["msg"]} for e in exc.errors()]
        return {"errors": errors}
    except Exception as exc:
        return {"raised": type(exc).__name__, "msg": str(exc)}
    return {"ok": True}


def _records() -> dict[str, dict]:
    return {cid: record(target, payload) for cid, target, payload in CASES}


def _drift(live: dict, golden: dict) -> list[str]:
    return sorted(k for k in live.keys() | golden.keys() if live.get(k) != golden.get(k))


@pytest.fixture
def expected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
    pin_environment(monkeypatch, tmp_path)
    return golden_json(GOLDEN, lambda: {"cases": _records()})["cases"]


def test_corpus_and_golden_name_the_same_cases(expected) -> None:
    assert sorted(c[0] for c in CASES) == sorted(expected), REGEN_HINT


@pytest.mark.parametrize(("cid", "target", "payload"), CASES, ids=[c[0] for c in CASES])
def test_refusal_matches_golden(cid, target, payload, expected) -> None:
    assert record(target, payload) == expected[cid], REGEN_HINT


# --- completeness: every raise statement is reached by some case ---------------------


def _source_files() -> set[Path]:
    files = set()
    for obj in vars(_facade()).values():
        if (inspect.isclass(obj) or inspect.isfunction(obj)) and obj.__module__.split(".")[
            :4
        ] == FACADE.split("."):
            files.add(Path(inspect.getsourcefile(obj)))
    for path in list(files):
        if path.name == "__init__.py":
            files.update(path.parent.glob("*.py"))
    return files


def _raises(node: ast.AST, scope: tuple[str, ...] = ()) -> list[tuple[str, int]]:
    found = []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Raise):
            found.append((".".join(scope), child.lineno))
        named = isinstance(child, ast.ClassDef | ast.FunctionDef)
        found += _raises(child, (*scope, child.name) if named else scope)
    return found


def _raise_sites() -> dict[str, tuple[Path, int]]:
    sites: dict[str, tuple[Path, int]] = {}
    for path in sorted(_source_files()):
        seen: dict[str, int] = {}
        for qual, line in sorted(_raises(ast.parse(path.read_text())), key=lambda f: f[1]):
            seen[qual] = seen.get(qual, 0) + 1
            sites[f"{qual}#{seen[qual]}"] = (path, line)
    return sites


def _traced_lines(files: set[Path]) -> dict[str, set[tuple[str, int]]]:
    """Per case, the (file, line) pairs executed inside the schema sources."""
    names = {str(p) for p in files}
    out: dict[str, set[tuple[str, int]]] = {}
    current: set[tuple[str, int]] = set()

    def local(frame, event, _arg):
        if event == "line":
            current.add((frame.f_code.co_filename, frame.f_lineno))
        return local

    def glob(frame, _event, _arg):
        return local if frame.f_code.co_filename in names else None

    for cid, target, payload in CASES:
        current = set()
        sys.settrace(glob)
        try:
            record(target, payload)
        finally:
            sys.settrace(None)
        out[cid] = current
    return out


@pytest.fixture(scope="module")
def traced() -> dict[str, set[tuple[str, int]]]:
    return _traced_lines(_source_files())


def _uncovered(traced: dict, skip: str | None = None) -> list[str]:
    hit = set().union(*(v for k, v in traced.items() if k != skip))
    return sorted(k for k, (p, ln) in _raise_sites().items() if (str(p), ln) not in hit)


def test_every_raise_site_is_exercised(traced) -> None:
    assert _uncovered(traced) == sorted(EXEMPT), "raise sites no case reaches (add a case)"
    assert set(EXEMPT) <= set(_raise_sites()), "stale EXEMPT entry"


def test_plant_dropping_a_case_leaves_a_raise_site_uncovered(traced) -> None:
    """Rule 15: the completeness gate must go red when a case is removed."""
    assert _uncovered(traced, skip="bids_no_contrasts") != _uncovered(traced)


def test_plant_a_noop_validator_changes_the_record(expected, monkeypatch) -> None:
    """Rule 15: a refusal removed from the code differs from the golden."""
    cid = "loader_prefetch_factor_zero"
    case = next(c for c in CASES if c[0] == cid)
    assert record(case[1], case[2]) == expected[cid]
    module = sys.modules[_facade().DataLoaderConfigSchema.__module__]
    monkeypatch.setattr(module, "validate_prefetch_factor", lambda value: value)
    assert record(case[1], case[2]) != expected[cid]


def test_plant_a_reworded_message_is_detected(expected) -> None:
    """Rule 15: one changed character in a golden message is reported as drift."""
    live = {"c": {"errors": [{"loc": [], "type": "value_error", "msg": "abc"}]}}
    golden = {"c": {"errors": [{"loc": [], "type": "value_error", "msg": "abd"}]}}
    assert _drift(live, golden) == ["c"]
    assert _drift(live, live) == []
