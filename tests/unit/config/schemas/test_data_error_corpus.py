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
_CROSS = {"pairing": {"single_contrast": False}}
_WH = {"coils": {"whitening": {"enabled": True}}}
_TMP = "/tmp/x"
_N2N = {"n2n_pairing": "random_pair", "target_mode": "rep_pair", "nex_target_exclude_input": True}

# fmt: off
CASES: list[tuple[str, str, dict]] = [
    ("panel_empty", "ReferenceTissuePanelConfig", {"tissues": []}),
    ("contrast_bloch_no_panel", "MultiContrastConfigSchema", {"bloch_grounded": True}),
    ("contrast_bloch_no_params", "MultiContrastConfigSchema", {"bloch_grounded": True, "reference_panel": {"tissues": ["gm"]}}),
    ("source_unknown_variant", "DatasetSourceSchema", {"variant": "bogus"}),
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
