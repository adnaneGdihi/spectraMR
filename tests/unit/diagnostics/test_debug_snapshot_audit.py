"""Tests for the debug-snapshot audit (scripts/diagnostics/debug_snapshot_audit.py).

Every finding code ships with a **planted** manifest that turns it red, and -- for
S2, whose whole difficulty is not over-firing -- planted clean manifests that must
stay green (non-negotiable 15). S2 compares the model input the forward hooks
recorded with ``input_raw``; a strategy that degrades inside the step feeds a
different tensor, so it no longer needs an exemption.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

from tests.utils.repo_scripts import require_repo_file

_SCRIPT_REL = "scripts/diagnostics/debug_snapshot_audit.py"


def _load():
    script = require_repo_file(_SCRIPT_REL)
    spec = importlib.util.spec_from_file_location("debug_snapshot_audit", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tensor(key: str, *, std: float = 1.0, nan: int = 0, inf: int = 0, mean: float = 0.0):
    return {
        "key": key,
        "shape": [1, 8, 16, 16],
        "dtype": "torch.float32",
        "nan_count": nan,
        "inf_count": inf,
        "min": -1.0,
        "max": 1.0,
        "mean": mean,
        "std": std,
        "png": [],
    }


def _write_manifest(
    arm: pathlib.Path,
    step: int = 1,
    *,
    run: str = "run-a",
    stages=None,
    provenance=None,
    extra=None,
):
    d = arm / "snapshots" / run / "train" / f"step_{step:06d}"
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "strategy": "T",
        "phase": "train",
        "step": step,
        "provenance": provenance or {"declared": {}, "applied": {}, "incomplete": []},
        "extra": extra or {},
        "stages": stages if stages is not None else _stages(),
    }
    (d / "manifest.json").write_text(json.dumps(payload))
    return d


def _stages(*, model_std: float = 0.5, target_std: float = 1.0, nan: int = 0, model: bool = True):
    """Raw batch, prepared input and (by default) a model input DIFFERENT from raw."""
    stages = [
        {"group": "batch", "name": "input_raw", "tensors": [_tensor("input"), _tensor("target")]},
        {
            "group": "prepare",
            "name": "input_prepared",
            "tensors": [_tensor("input_prepared"), _tensor("target", std=target_std, nan=nan)],
        },
    ]
    if model:
        stages.append(
            {
                "group": "model",
                "name": "input[generator]",
                "tensors": [_tensor("arg.0", std=model_std)],
            }
        )
    return stages


def test_s1_fires_when_no_snapshot_exists(tmp_path):
    mod = _load()
    arm = tmp_path / "arm_without_snapshots"
    arm.mkdir()
    rec = mod.audit_arm(arm)
    assert "S1" in rec["codes"]
    assert rec["snapshot"] is None


def test_s1_fires_on_unreadable_manifest(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    d = _write_manifest(arm)
    (d / "manifest.json").write_text("{not json")
    assert "S1" in mod.audit_arm(arm)["codes"]


def test_s2_fires_when_the_model_was_fed_the_raw_input(tmp_path):
    """Planted violation: the model input is the loader's input, so a declared
    degradation never reached the model."""
    mod = _load()
    arm = tmp_path / "arm"
    _write_manifest(arm, stages=_stages(model_std=1.0))
    assert "S2" in mod.audit_arm(arm)["codes"]


def test_s2_is_silent_when_the_model_input_differs(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    _write_manifest(arm, stages=_stages(model_std=0.25))
    assert "S2" not in mod.audit_arm(arm)["codes"]


def _identical_with(arm, *, declared=None, transforms=None):
    provenance = {
        "declared": {} if declared is None else declared,
        "applied": {"transforms": transforms or []},
        "incomplete": [],
    }
    _write_manifest(arm, stages=_stages(model_std=1.0), provenance=provenance)


def test_s2_fires_when_a_degradation_is_declared_and_nothing_evidences_it(tmp_path):
    """Planted: undersampling declared, no masking transform applied, model input == raw."""
    mod = _load()
    arm = tmp_path / "arm"
    _identical_with(arm, declared={"acquisition": None, "undersampling": {"acceleration": 4}})
    assert "S2" in mod.audit_arm(arm)["codes"]


def test_s2_is_silent_when_no_degradation_is_declared(tmp_path):
    """Noise2Noise, repetition-pair and reconstruction-only arms: the 26 false positives."""
    mod = _load()
    arm = tmp_path / "arm"
    _identical_with(arm, declared={"acquisition": None, "undersampling": None})
    rec = mod.audit_arm(arm)
    assert "S2" not in rec["codes"]
    assert any("no degradation was declared" in n for n in rec["notes"])


def test_s2_is_silent_for_a_populated_undersampling_block_that_masks_nothing(tmp_path):
    """The three VAEs: the block is present with base == max == 1.0, i.e. full sampling."""
    mod = _load()
    arm = tmp_path / "arm"
    _identical_with(
        arm,
        declared={
            "acquisition": None,
            "undersampling": {
                "base_acceleration": 1.0,
                "max_acceleration": 1.0,
                "center_fraction": 0.08,
            },
        },
    )
    assert "S2" not in mod.audit_arm(arm)["codes"]


def test_s2_fires_for_an_acceleration_ladder_that_starts_at_one(tmp_path):
    """Planted: base 1.0 but max 8.0 still asks for degraded inputs later in the run."""
    mod = _load()
    arm = tmp_path / "arm"
    _identical_with(
        arm,
        declared={
            "acquisition": None,
            "undersampling": {"base_acceleration": 1.0, "max_acceleration": 8.0},
        },
    )
    assert "S2" in mod.audit_arm(arm)["codes"]


def test_s2_is_silent_when_a_declared_degradation_is_applied_by_a_masking_transform(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    _identical_with(
        arm,
        declared={"acquisition": None, "undersampling": {"acceleration": 2}},
        transforms=["EnsureSpatialConsistency", "ComplementaryRepMasking"],
    )
    rec = mod.audit_arm(arm)
    assert "S2" not in rec["codes"]
    assert any("ComplementaryRepMasking" in n for n in rec["notes"])


def test_s2_still_fires_when_the_record_does_not_say_what_was_declared(tmp_path):
    """Absent is not 'none declared': an older snapshot without the keys keeps its S2."""
    mod = _load()
    arm = tmp_path / "arm"
    _identical_with(arm, declared={"target_mode": "r2r"})
    assert "S2" in mod.audit_arm(arm)["codes"]


@pytest.mark.parametrize("field", ["nan_count", "inf_count"])
def test_s3_fires_on_non_finite_values(tmp_path, field):
    mod = _load()
    arm = tmp_path / "arm"
    stages = _stages()
    stages[1]["tensors"][0][field] = 7
    _write_manifest(arm, stages=stages)
    rec = mod.audit_arm(arm)
    assert "S3" in rec["codes"]
    assert any("input_prepared" in n for n in rec["notes"])


def test_s4_fires_on_unresolved_provenance(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    _write_manifest(
        arm, provenance={"declared": {}, "applied": {}, "incomplete": ["dataset_chain unresolved"]}
    )
    rec = mod.audit_arm(arm)
    assert "S4" in rec["codes"]
    assert any("dataset_chain" in n for n in rec["notes"])


def test_s5_fires_when_no_model_call_was_recorded(tmp_path):
    """A strategy running a model outside ``env.models`` leaves no model stage."""
    mod = _load()
    arm = tmp_path / "arm"
    _write_manifest(arm, stages=_stages(model=False))
    rec = mod.audit_arm(arm)
    assert "S5" in rec["codes"]
    assert "S2" not in rec["codes"]


def test_s5_is_silent_when_the_model_input_is_recorded(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    _write_manifest(arm)
    assert "S5" not in mod.audit_arm(arm)["codes"]


def test_s6_fires_on_a_constant_target(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    _write_manifest(arm, stages=_stages(target_std=0))
    assert "S6" in mod.audit_arm(arm)["codes"]


def test_s7_fires_when_the_snapshot_predates_the_run_window(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    d = _write_manifest(arm)
    mtime = (d / "manifest.json").stat().st_mtime
    assert "S7" in mod.audit_arm(arm, since=mtime + 60)["codes"]
    assert "S7" not in mod.audit_arm(arm, since=mtime - 60)["codes"]


def test_newest_step_of_the_newest_run_wins(tmp_path):
    """Steps are zero-padded, so the newest is the highest number; an older run's
    higher step must not win over the newest run."""
    import os

    mod = _load()
    arm = tmp_path / "arm"
    old = _write_manifest(arm, step=40, run="run-old")
    os.utime(old / "manifest.json", (1, 1))
    _write_manifest(arm, step=1, run="run-new")
    _write_manifest(arm, step=12, run="run-new")
    got = mod.newest_manifest(arm)
    assert got.parent.name == "step_000012" and got.parents[2].name == "run-new"


def test_panel_paths_resolve_the_manifest_pngs(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    stages = _stages()
    d = _write_manifest(arm, stages=stages)
    root = d.parents[1]
    for stage in stages:
        for t in stage["tensors"]:
            rel = f"train/{d.name}/{stage['name']}__{t['key']}.png"
            (root / rel).write_bytes(b"")
            t["png"] = [rel]
    _write_manifest(arm, stages=stages)
    names = [n for n, _ in mod.panel_paths(mod.audit_arm(arm))]
    assert names == list(mod.CANONICAL_KEYS)


def test_parse_since_accepts_the_compilers_window_format():
    mod = _load()
    assert mod.parse_since("2026-09-20 08:41:42") == pytest.approx(
        mod.parse_since("2026-09-20 08:41") + 42
    )
    assert mod.parse_since(None) is None
    assert mod.parse_since("none") is None
    with pytest.raises(SystemExit):
        mod.parse_since("last tuesday")


# --- the pre-redesign <arm>/debug_snapshots/<tag>_step_N/snapshot.json layout ---


def _legacy_tensor(name: str, *, std: float = 1.0, nan: int = 0):
    t = _tensor(name, std=std, nan=nan)
    t.pop("key"), t.pop("png")
    return {**t, "name": name}


def _write_legacy(arm: pathlib.Path, *, model_std: float = 0.5, target_std: float = 1.0, nan: int = 0, run_dirs=None):
    root = arm / "debug_snapshots"
    first = root / "first_steps_step_000001"
    model = root / "diffusion_step_step_000001"
    first.mkdir(parents=True)
    model.mkdir(parents=True)
    prov = {"declared": {"undersampling": {"base_acceleration": 1.0, "max_acceleration": 32.0}}, "applied": {}, "incomplete": []}
    (first / "snapshot.json").write_text(json.dumps({
        "paradigm": "DiffusionTrainingStrategy", "provenance": prov,
        "extra": {"model_input_snapshot_tag": "diffusion_step"},
        "tensors": [_legacy_tensor("input_raw"), _legacy_tensor("input_prepared"),
                    _legacy_tensor("target", std=target_std, nan=nan)],
    }))
    (model / "snapshot.json").write_text(json.dumps({
        "extra": {"model_input_key": "model_input"},
        "tensors": [_legacy_tensor("noisy_kspace"), _legacy_tensor("model_input", std=model_std)],
    }))
    if run_dirs is not None:
        (root / "RUN.json").write_text(json.dumps({"directories": run_dirs}))
    return root


def test_a_legacy_debug_snapshots_tree_is_read_not_s1(tmp_path):
    """PLANTED: every run launched before the redesign used to grade S1."""
    mod = _load()
    arm = tmp_path / "arm"
    _write_legacy(arm)
    rec = mod.audit_arm(arm)
    assert "S1" not in rec["codes"] and rec["codes"] == []
    assert rec["layout"] == "debug_snapshots"
    assert set(rec["entries"]) == {"input_raw", "input_prepared", "target", "model_input"}


def test_legacy_layout_is_graded_like_the_new_one(tmp_path):
    mod = _load()
    identical, dead = tmp_path / "identical", tmp_path / "dead"
    _write_legacy(identical, model_std=1.0)  # model input == raw input, degradation declared
    _write_legacy(dead, target_std=0.0, nan=2)
    assert "S2" in mod.audit_arm(identical)["codes"]
    assert {"S3", "S6"} <= set(mod.audit_arm(dead)["codes"])


def test_legacy_reads_only_the_current_runs_directories(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    root = _write_legacy(arm, run_dirs=["first_steps_step_000001", "diffusion_step_step_000001"])
    stale = root / "first_steps_step_000009"
    stale.mkdir()
    (stale / "snapshot.json").write_text(json.dumps({"tensors": []}))
    rec = mod.audit_arm(arm)
    assert rec["snapshot"].endswith("first_steps_step_000001/snapshot.json")


def test_the_new_layout_wins_when_both_exist(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    _write_legacy(arm)
    _write_manifest(arm)
    assert "layout" not in mod.audit_arm(arm)


def _write_legacy_first_only(arm: pathlib.Path, extra: dict, *, prepared_std: float = 1.0, run_dirs=None):
    """A legacy arm whose first_steps record is the only snapshot (no model-input tag dir)."""
    root = arm / "debug_snapshots"
    first = root / "first_steps_step_000001"
    first.mkdir(parents=True)
    prov = {"declared": {"undersampling": {"acceleration": 4}}, "applied": {}, "incomplete": []}
    (first / "snapshot.json").write_text(json.dumps({
        "paradigm": "ReconstructionStrategy", "provenance": prov, "extra": extra,
        "tensors": [_legacy_tensor("input_raw"), _legacy_tensor("input_prepared", std=prepared_std),
                    _legacy_tensor("target")],
    }))
    if run_dirs is not None:
        (root / "RUN.json").write_text(json.dumps({"directories": run_dirs}))
    return root


def test_a_legacy_default_strategy_arm_grades_s2_not_s5(tmp_path):
    """PLANTED: prepared_equals_model_input=True names no tag; the old reader graded S5 and missed S2."""
    mod = _load()
    arm = tmp_path / "arm"
    _write_legacy_first_only(arm, {"prepared_equals_model_input": True})  # prepared == raw, 4x declared
    codes = mod.audit_arm(arm)["codes"]
    assert "S2" in codes and "S5" not in codes


def test_a_legacy_default_strategy_arm_with_a_degraded_input_is_clean(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    _write_legacy_first_only(arm, {"prepared_equals_model_input": True}, prepared_std=0.4)
    assert mod.audit_arm(arm)["codes"] == []


def test_the_writer_placeholder_tag_is_a_note_not_s5(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    _write_legacy_first_only(
        arm, {"prepared_equals_model_input": False, "model_input_snapshot_tag": "see strategy docs"}
    )
    rec = mod.audit_arm(arm)
    assert "S5" not in rec["codes"] and any("see strategy docs" in n for n in rec["notes"])


def test_only_an_earlier_runs_directories_is_s1_never_graded(tmp_path):
    """PLANTED: when RUN.json matched nothing the old reader fell back to grading the stale dirs."""
    mod = _load()
    arm = tmp_path / "arm"
    _write_legacy_first_only(arm, {"prepared_equals_model_input": True}, run_dirs=["first_steps_step_000777"])
    rec = mod.audit_arm(arm)
    assert rec["codes"] == ["S1"] and "current run" in rec["notes"][0]


# --- S2 at the identity rung (t = 0): mask = acquired support ----------------------------
# M4Raw keeps ~0.77 of k-space, so the identity rung is mask.mean == acquired.mean, not 1.
_DECLARED = {"declared": {"undersampling": {"base_acceleration": 1.0, "max_acceleration": 8.0}}}


def _rung_stages(*, mask_mean, acquired_mean=0.7734375, model_std=1.0, channels=8, acquired=True):
    stages = _stages(model_std=model_std)
    model = stages[-1]
    model["tensors"][0]["shape"] = [1, channels, 16, 16]
    plane = {"shape": [1, 1, 256, 256], "dtype": "torch.bool", "min": 0.0, "max": 1.0}
    model["tensors"].append({**plane, "key": "kw.mask", "mean": mask_mean})
    if acquired:
        model["tensors"].append({**plane, "key": "kw.acquired", "mean": acquired_mean})
    model["tensors"].append({"key": "kw.timesteps", "shape": [4], "mean": 0.5})
    return stages


def _rung(arm, step, **kw):
    prov = {**_DECLARED, "applied": {"transforms": []}, "incomplete": []}
    _write_manifest(arm, step, stages=_rung_stages(**kw), provenance=prov)


def test_s2_still_fires_for_a_masked_rung_with_identical_stats(tmp_path):
    """PLANTED: the mask removed lines (0.38 < 0.77), yet the model saw the raw input."""
    mod = _load()
    arm = tmp_path / "arm"
    _rung(arm, 15, mask_mean=0.3828125)
    rec = mod.audit_arm(arm)
    assert "S2" in rec["codes"] and "S8" not in rec["codes"]


def test_the_identity_rung_is_exempt_and_labelled(tmp_path):
    """The flagged shape: newest step at t = 0, an older step masked and different from raw."""
    mod = _load()
    arm = tmp_path / "arm"
    _rung(arm, 8, mask_mean=0.3828125, model_std=0.5)
    _rung(arm, 15, mask_mean=0.7734375)
    rec = mod.audit_arm(arm)
    assert "S2" not in rec["codes"] and "S8" not in rec["codes"]
    assert rec["identity_rungs"] == [
        {
            "step": "step_000015",
            "signal": "mask",
            "mask_mean": 0.7734375,
            "acquired_mean": 0.7734375,
        }
    ]
    assert any("identity rung (mask = acquired support" in n for n in rec["notes"])
    assert any("degraded snapshot observed at step_000008" in n for n in rec["notes"])


def test_an_older_masked_step_identical_to_raw_still_fires_s2(tmp_path):
    """The identity rung only defers the verdict; the first non-identity step decides."""
    mod = _load()
    arm = tmp_path / "arm"
    _rung(arm, 8, mask_mean=0.3828125)
    _rung(arm, 15, mask_mean=0.7734375)
    assert "S2" in mod.audit_arm(arm)["codes"]


def test_an_arm_seen_only_at_identity_rungs_is_reported(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    _rung(arm, 4, mask_mean=0.76171875, acquired_mean=0.76171875)
    _rung(arm, 15, mask_mean=0.7734375)
    rec = mod.audit_arm(arm)
    assert "S8" in rec["codes"] and "S2" not in rec["codes"]
    assert len(rec["identity_rungs"]) == 2
    assert any(n.startswith("no degraded snapshot observed") for n in rec["notes"])


def test_one_element_short_of_the_acquired_support_is_not_the_identity_rung(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    _rung(arm, 15, mask_mean=0.7734375 - 1 / 65536)
    assert "S2" in mod.audit_arm(arm)["codes"]


def test_without_either_identity_record_s2_fires_as_before(tmp_path):
    """kw.mask but neither kw.acquired nor the per-sample timestep record: undecidable."""
    mod = _load()
    arm = tmp_path / "arm"
    _rung(arm, 15, mask_mean=0.7734375, acquired=False)
    rec = mod.audit_arm(arm)
    assert "S2" in rec["codes"] and "identity_rungs" not in rec


# --- second signal: per-sample t = 0 AND realised acceleration 1 (no kw.acquired) --------
# The trace keeps sample 0 of a batched tensor, so [1, ...] stats describe sample 0 only.


def _t_rung(arm, step, steps, rates, *, model_std=1.0, batch_stats=False):
    stages = _rung_stages(mask_mean=0.7734375, acquired=False, model_std=model_std)
    model = stages[-1]
    model["tensors"][-1]["mean"] = sum(steps) / len(steps)  # kw.timesteps of the same call
    if batch_stats:
        for stage in stages:
            for t in stage["tensors"]:
                if len(t["shape"]) == 4 and t["shape"][0] == 1 and t["key"] != "kw.mask":
                    t["shape"] = [len(steps), *t["shape"][1:]]
    extra = {
        "strategy/model_output_dc.timesteps": steps,
        "strategy/model_output_dc.realised_acceleration": rates,
    }
    prov = {**_DECLARED, "applied": {"transforms": []}, "incomplete": []}
    _write_manifest(arm, step, stages=stages, provenance=prov, extra=extra)


def test_t0_at_r1_is_an_identity_rung_and_labelled(tmp_path):
    """baseline_varnet_single_pass step 15: t=[0,0,1,1], R=[1,1,1.99,1.99], stats of sample 0."""
    mod = _load()
    arm = tmp_path / "arm"
    _t_rung(arm, 8, [1, 1, 1, 1], [1.99, 2.0, 1.99, 2.0], model_std=0.5)
    _t_rung(arm, 15, [0, 0, 1, 1], [1.0, 1.0, 1.99, 1.99])
    rec = mod.audit_arm(arm)
    assert not {"S2", "S8"} & set(rec["codes"])
    assert rec["identity_rungs"][0]["step"] == "step_000015"
    assert rec["identity_rungs"][0]["signal"] == "timestep"
    assert any("identity rung (t=0, realised acceleration 1" in n for n in rec["notes"])
    assert any("degraded snapshot observed at step_000008" in n for n in rec["notes"])


@pytest.mark.parametrize(
    ("steps", "rates"),
    [
        ([0, 0, 1, 1], [2.0, 1.0, 1.99, 1.99]),  # t = 0 but the mask removed lines
        ([1, 0, 1, 1], [1.0, 1.0, 1.99, 1.99]),  # R = 1 but not the t = 0 rung
        ([0, 0, 1, 1], [1.0 + 2e-6, 1.0, 1.99, 1.99]),  # outside the 1e-6 tolerance
    ],
)
def test_the_second_signal_needs_both_t0_and_r1(tmp_path, steps, rates):
    mod = _load()
    arm = tmp_path / "arm"
    _t_rung(arm, 15, steps, rates)
    rec = mod.audit_arm(arm)
    assert "S2" in rec["codes"] and "identity_rungs" not in rec


def test_sample_level_stats_follow_the_compared_sample_only(tmp_path):
    """Stats of sample 0: an identity sample 0 exempts, an identity sample 1 does not."""
    mod = _load()
    exempt, flagged = tmp_path / "a", tmp_path / "b"
    _t_rung(exempt, 15, [0, 1, 1, 1], [1.0, 2.0, 2.0, 2.0])
    _t_rung(flagged, 15, [1, 0, 0, 0], [2.0, 1.0, 1.0, 1.0])
    assert "S8" in mod.audit_arm(exempt)["codes"]  # no other step: nothing shows degradation
    assert "S2" in mod.audit_arm(flagged)["codes"]


def test_batch_level_stats_need_every_sample_at_the_identity_rung(tmp_path):
    mod = _load()
    mixed, whole = tmp_path / "a", tmp_path / "b"
    _t_rung(mixed, 15, [0, 1, 1, 1], [1.0, 2.0, 2.0, 2.0], batch_stats=True)
    _t_rung(whole, 15, [0, 0, 0, 0], [1.0, 1.0, 1.0, 1.0], batch_stats=True)
    assert "S2" in mod.audit_arm(mixed)["codes"]
    rec = mod.audit_arm(whole)
    assert "S8" in rec["codes"] and rec["identity_rungs"][0]["samples"] == [0, 1, 2, 3]


def test_an_older_step_identical_to_raw_still_fires_s2_after_a_t0_rung(tmp_path):
    mod = _load()
    arm = tmp_path / "arm"
    _t_rung(arm, 8, [1, 1, 1, 1], [1.99, 2.0, 1.99, 2.0])
    _t_rung(arm, 15, [0, 0, 1, 1], [1.0, 1.0, 1.99, 1.99])
    assert "S2" in mod.audit_arm(arm)["codes"]


def test_a_record_of_another_call_is_not_read(tmp_path):
    """The extra's timesteps must match the hooked call's kw.timesteps, or it is undecidable."""
    mod = _load()
    arm = tmp_path / "arm"
    _t_rung(arm, 15, [0, 0, 1, 1], [1.0, 1.0, 1.99, 1.99])
    path = next(arm.rglob("manifest.json"))
    manifest = json.loads(path.read_text())
    manifest["stages"][-1]["tensors"][-1]["mean"] = 0.75
    path.write_text(json.dumps(manifest))
    assert "S2" in mod.audit_arm(arm)["codes"]


def test_a_concatenated_model_input_is_not_graded_against_raw(tmp_path):
    """16-channel concat vs 8-channel raw: the shapes differ, so neither S2 nor a rung note."""
    mod = _load()
    arm = tmp_path / "arm"
    _rung(arm, 15, mask_mean=0.7734375, channels=16)
    rec = mod.audit_arm(arm)
    assert not {"S2", "S8"} & set(rec["codes"]) and "identity_rungs" not in rec
