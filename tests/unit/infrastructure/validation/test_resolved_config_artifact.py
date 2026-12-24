"""The resolved-config artifact SSOT, shared by audit and train.

The point of one producer is that the pre-flight and the run cannot describe the
same config differently. Two surfaces hand-rolling the same JSON is how the two
disjoint validation stacks happened, so these tests assert the shapes are
identical, not merely similar.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from spectramr.core.execution_ledger import ExecutionLedger, SubstitutionClass
from spectramr.infrastructure.validation.resolved_config_artifact import (
    ADAPTER_CONTRACT_KEY,
    FAILURE_SENTINEL_NAME,
    RESOLVED_CONFIG_NAME,
    build_resolved_config_payload,
    resolved_config_run_name,
)
from spectramr.infrastructure.validation.resolved_config_rebuild import (
    regrade_artifact,
    regrade_declared,
    regrade_settings,
    settings_from_resolved_config,
)
from spectramr.infrastructure.validation.resolved_config_writer import (
    write_ledger_failure_sentinel,
    write_resolved_config,
)

BASE = {
    "model": {"model_type": "unet"},
    "data": {"loader": {"batch_size": 2}},
    "training": {"max_iterations": 10},
    "optimization": {"optimizer": {"learning_rate": 1e-4}},
    "logging": {},
}


@pytest.fixture(autouse=True)
def _disarm():
    ExecutionLedger.reset()
    yield
    ExecutionLedger.reset()


def _settings(extra=None):
    import copy

    from spectramr.config.settings import TrainingSettings

    data = copy.deepcopy(BASE)
    if extra:
        data.update(extra)
    return TrainingSettings.settings_from_dict(data)


def test_payload_is_the_config_plus_an_additive_ledger_key():
    ExecutionLedger.begin_run(source="t")
    payload = build_resolved_config_payload(_settings(), run_id="r1")

    assert "_ledger" in payload
    assert payload["_ledger"]["run_id"] == "r1"
    # The config's own top-level keys survive untouched — the block is additive,
    # not an annotation tree, because cohort_ablation reads metadata.* as scalars.
    assert payload["model"]["model_type"] == "unet"


def test_the_same_config_yields_the_same_ledger_shape_on_both_surfaces():
    """Audit and train must not be able to disagree about the artifact."""
    ExecutionLedger.begin_run(source="audit")
    audit_payload = build_resolved_config_payload(
        _settings({"undersampling": {"min_centre_fraction": 0.02}}),
        ledger_source="audit",
    )
    ExecutionLedger.begin_run(source="train")
    train_payload = build_resolved_config_payload(
        _settings({"undersampling": {"min_centre_fraction": 0.02}}),
        ledger_source="run_training_pipeline",
    )

    def _shape(p):
        return sorted(p["_ledger"].keys()), [
            (s["class_id"], s["path"]) for s in p["_ledger"]["substitutions"]
        ]

    assert _shape(audit_payload) == _shape(train_payload)


def test_the_audit_surface_records_the_drop_before_any_gpu_time():
    """The whole point: the pre-flight now leaves the evidence behind."""
    ExecutionLedger.begin_run(source="audit")
    payload = build_resolved_config_payload(
        _settings({"undersampling": {"center_fraction": 0.08, "min_centre_fraction": 0.02}}),
        ledger_source="audit",
    )
    dropped = [
        s
        for s in payload["_ledger"]["substitutions"]
        if s["class_id"] == SubstitutionClass.EXTRA_IGNORE_DROPPED.value
    ]
    assert [s["path"] for s in dropped] == ["undersampling.min_centre_fraction"]


def test_clean_config_records_no_drop():
    """CONTROL: proves the artifact is not simply always reporting drops."""
    ExecutionLedger.begin_run(source="audit")
    payload = build_resolved_config_payload(_settings(), ledger_source="audit")
    dropped = [
        s
        for s in payload["_ledger"]["substitutions"]
        if s["class_id"] == SubstitutionClass.EXTRA_IGNORE_DROPPED.value
    ]
    assert dropped == []


def test_write_resolved_config_produces_readable_json(tmp_path):
    ExecutionLedger.begin_run(source="t")
    out = write_resolved_config(tmp_path, _settings(), run_id="r1")

    assert out.name == RESOLVED_CONFIG_NAME
    reloaded = json.loads(out.read_text())
    assert reloaded["_ledger"]["write_status"] == "ok"


def test_write_raises_so_the_audit_can_fail_loudly(tmp_path):
    """The audit must not exit 0 when it could not write its own record.

    Train catches this and falls back to the sentinel; the audit does not, because
    an audit that cannot report has failed at its only job.
    """
    ExecutionLedger.begin_run(source="t")
    missing = tmp_path / "nope" / "deeper"
    with pytest.raises(OSError):
        write_resolved_config(missing, _settings())


def test_failure_sentinel_preserves_the_records_collected_so_far(tmp_path):
    """A silently-failed ledger would BE the class this artifact detects."""
    ledger = ExecutionLedger.begin_run(source="t")
    ledger.record(
        class_id=SubstitutionClass.EXTRA_IGNORE_DROPPED,
        site="s",
        stage="config_finalize",
        path="acceleration.min_centre_fraction",
        requested=0.02,
    )
    out = write_ledger_failure_sentinel(tmp_path, RuntimeError("disk on fire"))

    assert out is not None and out.name == FAILURE_SENTINEL_NAME
    payload = json.loads(out.read_text())
    assert payload["write_status"] == "failed"
    assert "disk on fire" in payload["error"]
    assert payload["substitutions"][0]["path"] == "acceleration.min_centre_fraction"


def test_strict_mode_turns_a_write_failure_into_an_abort(tmp_path, monkeypatch):
    """ "A run without a ledger did not happen" — for CI and cluster audits."""
    monkeypatch.setenv("SPECTRAMR_LEDGER_STRICT", "1")
    ExecutionLedger.begin_run(source="t")
    with pytest.raises(RuntimeError, match="SPECTRAMR_LEDGER_STRICT"):
        write_ledger_failure_sentinel(tmp_path, RuntimeError("boom"))


# --------------------------------------------------------------------------
# The artifact must label which "version" is which
# --------------------------------------------------------------------------
#
# `_ledger.schema_version: 2` versions the LEDGER FILE FORMAT; `config_version`
# versions the config SCHEMA TIER; `metadata.version` is the author's revision.
# The audit's `--json` report keeps `_ledger` and discards the resolved config
# around it, so a reader who sees only this block used to have no way to tell the
# first apart from the two others — a `2` beside a `"6.0"` reads as a
# contradiction. Threading the tier in here is what makes the block self-describing.
#
# It is threaded from the payload rather than from the constant on purpose: this
# artifact is the SSOT shared by audit and train, so a tier read from anywhere but
# the config being described could make the two surfaces disagree about the same
# config — the exact failure this module's docstring exists to prevent.


def test_the_ledger_block_labels_what_its_schema_version_versions():
    ExecutionLedger.begin_run(source="t")
    block = build_resolved_config_payload(_settings(), run_id="r1")["_ledger"]

    assert block["schema_version"] == 2, "the ledger file-format version, unchanged"
    assert block["schema_version_of"] == "execution_ledger"
    assert "config_version" in block, "the schema tier must be present and named"


def test_the_declared_schema_tier_reaches_the_ledger_block():
    """Sensitivity pair, half 1: a config that states its tier is reported."""
    ExecutionLedger.begin_run(source="t")
    payload = build_resolved_config_payload(_settings({"config_version": "1.0"}), run_id="r1")
    assert payload["_ledger"]["config_version"] == "1.0"
    # And it is the config's own value, not a constant: same key, same answer.
    assert payload["run"]["config_version"] == "1.0"


def test_an_undeclared_schema_tier_is_none_rather_than_invented():
    """Half 2. A config that omits the key must not acquire one here.

    Substituting a default would be the very class of defect the ledger exists to
    record (non-negotiable 3b), and it would make an unversioned config
    indistinguishable from a canonical one in the one artifact that survives.
    """
    ExecutionLedger.begin_run(source="t")
    payload = build_resolved_config_payload(_settings(), run_id="r1")
    assert payload["_ledger"]["config_version"] is None
    assert payload["run"]["config_version"] is None


def test_the_tier_reader_does_not_guess_at_a_foreign_payload():
    """`_declared_config_version` is fail-soft by design: the artifact writer must
    not crash a run over a payload shape it did not expect."""
    from spectramr.infrastructure.validation.resolved_config_artifact import (
        _declared_config_version,
    )

    assert _declared_config_version({}) is None
    assert _declared_config_version({"anything": 1}) is None
    assert _declared_config_version({"run": "not-a-block"}) is None
    assert _declared_config_version({"run": {}}) is None
    # Stringified, so the JSON type is stable no matter how it was authored.
    assert _declared_config_version({"run": {"config_version": 1}}) == "1"


def test_both_surfaces_still_agree_once_the_tier_is_threaded():
    """The additive keys must not reintroduce the divergence this module prevents."""
    declared = {"config_version": "1.0"}
    ExecutionLedger.begin_run(source="audit")
    audit = build_resolved_config_payload(_settings(declared), ledger_source="audit")
    ExecutionLedger.begin_run(source="train")
    train = build_resolved_config_payload(
        _settings(declared), ledger_source="run_training_pipeline"
    )

    for key in ("schema_version", "schema_version_of", "config_version"):
        assert audit["_ledger"][key] == train["_ledger"][key]
    assert sorted(audit["_ledger"]) == sorted(train["_ledger"])


def test_run_id_also_lands_a_run_qualified_copy(tmp_path):
    """The canonical name is overwrite-on-launch, so the run's own record needs one too.

    #1299 gave ``provenance.json`` and the debug snapshots a run-id copy and left
    the config artifact on the old contract (#1379).
    """
    ExecutionLedger.begin_run(source="t")
    out = write_resolved_config(tmp_path, _settings(), run_id="arm-20260821_231431-c76ad2f38f58")

    copy = tmp_path / resolved_config_run_name("arm-20260821_231431-c76ad2f38f58")
    assert out.name == RESOLVED_CONFIG_NAME, "the canonical path is still what we return"
    assert copy.exists(), "a known run_id must leave a record the next launch cannot overwrite"
    assert copy.read_bytes() == out.read_bytes(), (
        "the copy must be byte-identical -- a run-id file that disagrees with the "
        "canonical one is worse than no copy at all"
    )


def test_no_run_id_writes_only_the_canonical_file(tmp_path):
    """The audit path passes no ``run_id``; it must not start emitting siblings."""
    ExecutionLedger.begin_run(source="audit")
    write_resolved_config(tmp_path, _settings(), ledger_source="audit")

    written = sorted(p.name for p in tmp_path.glob("*.json"))
    assert written == [RESOLVED_CONFIG_NAME]


def test_relaunching_into_one_directory_keeps_every_runs_config(tmp_path):
    """The violation shape the copy exists for, planted end to end.

    Two launches into one run directory is not hypothetical -- it is how
    ``experiment_11_attention_none`` ended up pairing a 40-iteration smoke config
    with a 4000-step run's ``validation_metrics.csv``. The canonical file is
    *expected* to be the newest launch; the point is that the older run stops
    being unrecoverable.
    """
    ExecutionLedger.begin_run(source="t")
    write_resolved_config(
        tmp_path, _settings({"training": {"max_iterations": 4000}}), run_id="run-B"
    )
    ExecutionLedger.reset()
    ExecutionLedger.begin_run(source="t")
    write_resolved_config(tmp_path, _settings({"training": {"max_iterations": 40}}), run_id="run-C")

    canonical = json.loads((tmp_path / RESOLVED_CONFIG_NAME).read_text())
    run_b = json.loads((tmp_path / resolved_config_run_name("run-B")).read_text())
    run_c = json.loads((tmp_path / resolved_config_run_name("run-C")).read_text())

    assert canonical["training"]["max_iterations"] == 40, "canonical is last-writer-wins"
    assert run_b["training"]["max_iterations"] == 4000, "the earlier run survives its relaunch"
    assert run_c["training"]["max_iterations"] == 40
    assert run_b["_ledger"]["run_id"] == "run-B"
    assert run_c["_ledger"]["run_id"] == "run-C"


# ---- the declared block, and rebuilding settings from the artifact (2026-09-03, #1379) ----


def _reference_settings():
    import spectramr.config.schemas as _schemas
    from spectramr.config.settings import TrainingSettings

    return TrainingSettings.from_yaml(
        str(pathlib.Path(_schemas.__file__).parent / "templates" / "v1.0_reference.yaml")
    )


def test_payload_carries_a_declared_block_that_revalidates_to_the_resolved_settings():
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.resolved_config_artifact import (
        DATA_ROOT_KEY,
        DECLARED_KEY,
        FACTS_KEY,
        LR_SCHEDULE_KEY,
        build_resolved_config_payload,
    )

    settings = _reference_settings()
    payload = build_resolved_config_payload(settings, run_id="t")
    declared = payload[DECLARED_KEY]
    assert declared and set(declared) < set(payload)
    rebuilt = TrainingSettings.model_validate(declared)
    additive = (
        "_ledger", DECLARED_KEY, LR_SCHEDULE_KEY, ADAPTER_CONTRACT_KEY, FACTS_KEY, DATA_ROOT_KEY
    )
    assert payload[DATA_ROOT_KEY]["root"] == payload["data"]["source"]["root"]
    resolved = {k: v for k, v in payload.items() if k not in additive}
    assert rebuilt.model_dump(mode="json") == resolved


def test_settings_from_resolved_config_rebuilds_the_run(tmp_path):
    from spectramr.infrastructure.validation.resolved_config_rebuild import (
        settings_from_resolved_config,
    )
    from spectramr.infrastructure.validation.resolved_config_writer import write_resolved_config

    settings = _reference_settings()
    path = write_resolved_config(tmp_path, settings, run_id="t")
    rebuilt = settings_from_resolved_config(path)
    assert rebuilt.model_dump(mode="json") == settings.model_dump(mode="json")


def test_an_artifact_without_the_declared_block_is_refused_with_guidance(tmp_path):
    from spectramr.infrastructure.validation.resolved_config_rebuild import (
        settings_from_resolved_config,
    )

    old = tmp_path / "resolved_config.json"
    old.write_text(json.dumps({"model": {"model_type": "unet"}, "_ledger": {}}))
    with pytest.raises(ValueError, match="--from-yaml"):
        settings_from_resolved_config(old)


def test_resolved_config_beside_looks_in_the_checkpoint_dir_then_its_parent(tmp_path):
    from spectramr.infrastructure.validation.resolved_config_artifact import resolved_config_beside

    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    ckpt = run / "checkpoints" / "best.pt"
    ckpt.write_bytes(b"")
    assert resolved_config_beside(ckpt) is None
    (run / "resolved_config.json").write_text("{}")
    assert resolved_config_beside(ckpt) == run / "resolved_config.json"
    (run / "checkpoints" / "resolved_config.json").write_text("{}")
    assert resolved_config_beside(ckpt) == run / "checkpoints" / "resolved_config.json"
    assert resolved_config_beside(None) is None


def test_has_declared_block_reads_the_artifact_without_rebuilding(tmp_path):
    from spectramr.infrastructure.validation.resolved_config_artifact import has_declared_block
    from spectramr.infrastructure.validation.resolved_config_writer import write_resolved_config

    old = tmp_path / "resolved_config.json"
    old.write_text(json.dumps({"model": {}, "_ledger": {}}))
    assert has_declared_block(old) is False
    assert has_declared_block(tmp_path / "missing.json") is False
    (tmp_path / "run").mkdir()
    assert (
        has_declared_block(
            write_resolved_config(tmp_path / "run", _reference_settings(), run_id="t")
        )
        is True
    )


class TestTheDumpStatesTheBuiltSchedule:
    """#2760: a defaulted ``lr_scheduler_strategy`` dumped as ``"cosine"`` on runs
    that built no scheduler, so the artifact read as an annealed run."""

    def test_an_optimizer_only_arm_dumps_no_scheduler(self):
        from spectramr.infrastructure.validation.resolved_config_artifact import LR_SCHEDULE_KEY

        settings = _settings()
        assert settings.optimization.lr_scheduler_strategy == "cosine_annealing", "precondition"
        payload = build_resolved_config_payload(settings)
        assert payload["optimization"]["lr_scheduler_strategy"] is None
        assert payload[LR_SCHEDULE_KEY] == {"scheduler": None}
        assert "lr_scheduler_strategy" not in payload["_declared"]["optimization"]

    def test_a_declared_strategy_is_left_as_declared(self):
        from spectramr.infrastructure.validation.resolved_config_artifact import LR_SCHEDULE_KEY

        extra = {
            "optimization": {
                "optimizer": {"learning_rate": 1e-4}, "lr_scheduler_strategy": "cosine"
            },
        }
        payload = build_resolved_config_payload(_settings(extra))
        assert payload["optimization"]["lr_scheduler_strategy"] == "cosine"
        assert payload[LR_SCHEDULE_KEY]["scheduler"] == "cosine_annealing"

    def test_a_scheduler_declared_elsewhere_replaces_the_defaulted_family(self):
        extra = {
            "optimization": {
                "optimizer": {"learning_rate": 1e-4},
                "scheduler_type": "step",
                "scheduler": {"step_size": 5},
            }
        }
        payload = build_resolved_config_payload(_settings(extra))
        assert payload["optimization"]["lr_scheduler_strategy"] == "step_lr"

    def test_an_unresolvable_scheduler_is_recorded_not_raised(self, monkeypatch):
        """The audit builds this payload for every arm, so the failure belongs to
        the check that owns it, not to the ledger block."""
        import spectramr.infrastructure.training.scheduler_resolution as _sr
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.infrastructure.validation.resolved_config_artifact import LR_SCHEDULE_KEY

        def boom(_config):
            raise ConfigurationError("planted")

        monkeypatch.setattr(_sr, "resolved_schedule_record", boom)
        payload = build_resolved_config_payload(_settings())
        assert payload[LR_SCHEDULE_KEY] == {"unresolved": "planted"}
        assert payload["optimization"]["lr_scheduler_strategy"] == "cosine_annealing"


# ----------------------------------------------------------------------
# A run's snapshot outlives the removal of a key it declared (#2842)
# ----------------------------------------------------------------------
#
# `early_stopping.check_interval` was removed on 2026-10-09 (#1555, #2805). 16 of
# the 24 n2n/self_supervised arms declared it until then, so every run trained
# from them carries it in its `_declared` block, and predict refused to rebuild
# those runs. Nothing read the key, so dropping it rebuilds the run that trained.


def _snapshot(tmp_path, declared):
    from spectramr.infrastructure.validation.resolved_config_artifact import DECLARED_KEY

    path = tmp_path / "resolved_config.json"
    path.write_text(json.dumps({DECLARED_KEY: declared, "_ledger": {}}))
    return path


def _declared_with(**blocks):
    import copy

    data = copy.deepcopy(BASE)
    for block, values in blocks.items():
        data.setdefault(block, {}).update(values)
    return data


def test_a_snapshot_with_a_retired_key_rebuilds_with_one_warning(tmp_path, caplog):
    import logging

    from spectramr.infrastructure.validation.resolved_config_rebuild import (
        settings_from_resolved_config,
    )

    declared = _declared_with(early_stopping={"enabled": True, "check_interval": 5120})
    with caplog.at_level(logging.WARNING):
        rebuilt = settings_from_resolved_config(_snapshot(tmp_path, declared))

    assert rebuilt.early_stopping.enabled is True
    warned = [r.getMessage() for r in caplog.records if "removed since the run" in r.getMessage()]
    assert len(warned) == 1, warned
    assert "`early_stopping.check_interval` (removed 2026-10-09" in warned[0]


def test_a_snapshot_with_the_retired_scoring_store_rebuilds(tmp_path):
    """Runs trained before 2026-11-01 carry `data.coil_maps_reference_root`; a re-grade
    of their checkpoints must rebuild without it rather than refuse."""
    from spectramr.infrastructure.validation.resolved_config_rebuild import (
        settings_from_resolved_config,
    )

    declared = _declared_with(data={"coil_maps_reference_root": "databases/m4raw/coil_maps"})
    rebuilt = settings_from_resolved_config(_snapshot(tmp_path, declared))

    assert "coil_maps_reference_root" not in rebuilt.data.model_dump()


def test_the_same_key_in_an_authored_yaml_is_still_refused(tmp_path):
    import yaml

    from spectramr.config.settings import TrainingSettings

    path = tmp_path / "arm.yaml"
    authored = _declared_with(early_stopping={"enabled": True, "check_interval": 5120})
    path.write_text(yaml.safe_dump({"config_version": "1.0", **authored}))
    with pytest.raises(ValueError, match=r"early_stopping\.check_interval"):
        TrainingSettings.from_yaml(str(path))


@pytest.mark.parametrize(
    ("declared", "named"),
    [
        (_declared_with(no_such_block={"x": 1}), "no_such_block"),
        (_declared_with(training={"seed": 3}), "seed"),
    ],
    ids=["unknown-root-key", "moved-key"],
)
def test_a_key_that_was_not_removed_still_fails_the_snapshot(tmp_path, declared, named):
    """Only `removals.py` keys are dropped: an unknown key, or one that moved to a
    new path and whose value would matter there, still refuses the rebuild."""
    from spectramr.infrastructure.validation.resolved_config_rebuild import (
        settings_from_resolved_config,
    )

    with pytest.raises(ValueError, match=named):
        settings_from_resolved_config(_snapshot(tmp_path, declared))


_DIFFUSION_POST_MODEL = {
    "training": {
        "max_iterations": 10,
        "strategy_class": "spectramr.infrastructure.training.strategies.diffusion."
        "DiffusionTrainingStrategy",
    },
    "adapters": {
        "pre_model": [{"name": "fft_image_to_kspace"}],
        "post_model": [{"name": "ifft_kspace_to_image"}],
    },
}


def _adapter_snapshot(tmp_path, *, marked: bool) -> pathlib.Path:
    payload = build_resolved_config_payload(_settings(_DIFFUSION_POST_MODEL))
    if not marked:
        del payload[ADAPTER_CONTRACT_KEY]
    out = tmp_path / RESOLVED_CONFIG_NAME
    out.write_text(json.dumps(payload))
    return out


def test_the_adapter_contract_marker_is_written():
    assert build_resolved_config_payload(_settings())[ADAPTER_CONTRACT_KEY] == 2


def test_a_pre_contract_snapshot_drops_the_post_model_that_never_ran(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        settings = settings_from_resolved_config(_adapter_snapshot(tmp_path, marked=False))
    assert settings.adapters.post_model == []
    assert [s.name for s in settings.adapters.pre_model] == ["fft_image_to_kspace"]
    assert "adapters.post_model" in caplog.text


def test_a_marked_snapshot_keeps_its_post_model(tmp_path):
    settings = settings_from_resolved_config(_adapter_snapshot(tmp_path, marked=True))
    assert [s.name for s in settings.adapters.post_model] == ["ifft_kspace_to_image"]


def test_a_snapshot_declaring_a_patch_val_sampler_still_rebuilds(tmp_path, caplog):
    """Runs written before val became full-only carry ``modes.val.sampler.type: uniform``.

    Validation always ran on full volumes, so the rebuild drops the block, warns, and
    yields the settings the run actually used.
    """
    from spectramr.infrastructure.validation.resolved_config_artifact import DECLARED_KEY
    from spectramr.infrastructure.validation.resolved_config_rebuild import (
        settings_from_resolved_config,
    )
    from spectramr.infrastructure.validation.resolved_config_writer import write_resolved_config

    path = pathlib.Path(write_resolved_config(tmp_path, _reference_settings(), run_id="t"))
    payload = json.loads(path.read_text())
    payload[DECLARED_KEY].setdefault("data", {})["modes"] = {
        "val": {"sampler": {"type": "uniform", "samples_per_volume": 4, "shuffle": False}}
    }
    path.write_text(json.dumps(payload))
    with caplog.at_level("WARNING"):
        rebuilt = settings_from_resolved_config(path)
    assert rebuilt.data.modes.val.sampler.type == "full"
    assert "modes.val" in caplog.text


def test_regrade_settings_rebuild_what_the_run_froze(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    out = write_resolved_config(tmp_path, _settings({"training": {"max_iterations": 40}}))
    settings, artifact = regrade_settings(tmp_path / "checkpoints" / "best.safetensors")
    assert artifact == out.resolve() and settings.training.max_iterations == 40
    declared, _ = regrade_declared(tmp_path / "checkpoints" / "best.safetensors")
    assert declared["training"]["max_iterations"] == 40


def test_regrade_refuses_a_run_with_no_frozen_config(tmp_path):
    with pytest.raises(FileNotFoundError, match=str(tmp_path)):
        regrade_artifact(tmp_path / "checkpoints" / "best.safetensors")


def test_regrade_refuses_an_artifact_without_a_declared_block(tmp_path):
    (tmp_path / RESOLVED_CONFIG_NAME).write_text(json.dumps({"model": {}}))
    with pytest.raises(ValueError, match="_declared"):
        regrade_artifact(tmp_path / "best.safetensors")


@pytest.mark.parametrize("checkpoint", [None, "auto", "if-present"])
def test_regrade_needs_an_explicit_checkpoint(checkpoint):
    with pytest.raises(ValueError, match="explicit checkpoint"):
        regrade_artifact(checkpoint)


# ----------------------------------------------------------------------
# Every artifact carries the arm's facts, outside the config fingerprint
# ----------------------------------------------------------------------

_ARM = (
    pathlib.Path(__file__).resolve().parents[4]
    / "experiments/inprogress/self_supervised/ssdu_m4raw_r4.yaml"
)


@pytest.fixture(scope="module")
def _arm_settings():
    from spectramr.config.settings import TrainingSettings

    return TrainingSettings.from_yaml(_ARM)


class TestFactsStamp:
    def test_the_payload_carries_the_extracted_facts(self, _arm_settings):
        from spectramr.infrastructure.validation.plan_facts import extract_facts
        from spectramr.infrastructure.validation.resolved_config_artifact import FACTS_KEY

        facts = build_resolved_config_payload(_arm_settings)[FACTS_KEY]
        assert facts == extract_facts(_arm_settings).to_json()
        assert facts["model"]["factory_class"] and facts["strategy"]["resolved"]
        assert json.dumps(facts) == json.dumps(build_resolved_config_payload(_arm_settings)[FACTS_KEY])

    def test_the_facts_leave_the_config_fingerprint_unchanged(self, _arm_settings):
        from spectramr.infrastructure.checkpointing.horizon_evidence import _hashed_dumps
        from spectramr.infrastructure.logging.provenance import config_fingerprint
        from spectramr.infrastructure.validation.resolved_config_artifact import FACTS_KEY

        payload = json.loads(json.dumps(build_resolved_config_payload(_arm_settings)))
        assert FACTS_KEY in payload
        assert config_fingerprint(next(_hashed_dumps(payload))) == config_fingerprint(
            _arm_settings
        )
        # Planted: the same block under a key the fingerprint hashes breaks the tie.
        planted = {**payload, "facts": payload[FACTS_KEY]}
        assert config_fingerprint(next(_hashed_dumps(planted))) != config_fingerprint(
            _arm_settings
        )

    def test_a_failed_extraction_is_recorded_and_logged_not_raised(
        self, _arm_settings, monkeypatch, caplog
    ):
        import spectramr.infrastructure.validation.plan_facts as plan_facts
        from spectramr.infrastructure.validation.resolved_config_artifact import FACTS_KEY

        def boom(_settings):
            raise RuntimeError("planted")

        monkeypatch.setattr(plan_facts, "extract_facts", boom)
        with caplog.at_level("ERROR"):
            payload = build_resolved_config_payload(_arm_settings)
        assert payload[FACTS_KEY] == {"error": "RuntimeError: planted"}
        assert any(r.levelname == "ERROR" and FACTS_KEY in r.getMessage() for r in caplog.records)
        assert "_ledger" in payload and "_declared" in payload

    def test_a_cold_process_writes_facts_into_the_artifact(self, tmp_path):
        """Reachable, not just registered: a fresh interpreter populates the model registry."""
        import subprocess
        import sys

        code = (
            "import json, sys, pathlib;"
            "from spectramr.config.settings import TrainingSettings;"
            "from spectramr.infrastructure.validation.resolved_config_writer import "
            "write_resolved_config;"
            "out = write_resolved_config(sys.argv[2], TrainingSettings.from_yaml(sys.argv[1]));"
            "print(json.dumps(json.loads(pathlib.Path(out).read_text())['_facts']['model']))"
        )
        done = subprocess.run(
            [sys.executable, "-c", code, str(_ARM), str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
            env={**__import__("os").environ, "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1"},
        )
        model = json.loads(done.stdout.strip().splitlines()[-1])
        assert model["factory_class"] and model["errors"] == []


# ---- the applied density_power (owner decision 2026-11-20) ----

_REPO = pathlib.Path(__file__).resolve().parents[4]
_C0 = _REPO / "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml"
_SCORE_FIELD = _REPO / "experiments/inprogress/novel_2026/idea_2_score_field_tomography.yaml"


def _c0_settings(*, declared: bool):
    import yaml

    from spectramr.config.settings import TrainingSettings

    raw = yaml.safe_load(_C0.read_text())
    if not declared:
        del raw["undersampling"]["density_power"]
    return TrainingSettings.settings_from_dict(raw)


def _built_density_power(settings) -> float:
    """The density_power of the accelerator the C0 mask process draws from (no model)."""
    from spectramr.models.diffusion.cold_rung import schedule_accelerator
    from spectramr.models.diffusion.forward_process_registry import build_forward_process
    from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

    resolved = resolve_undersampling_kwargs(
        settings.undersampling,
        dict(settings.model.model_kwargs),
        phase_encode_axis=settings.data.acquisition.phase_encode_axis,
    )
    process = build_forward_process(
        "cartesian_mask", num_timesteps=settings.training.diffusion.timesteps, device="cpu", **resolved
    )
    return schedule_accelerator(process).accelerator.density_power


class TestTheDumpStatesTheAppliedDensityPower:
    def test_c0_stamps_the_density_power_its_accelerator_is_built_with(self):
        settings = _c0_settings(declared=True)
        stamped = build_resolved_config_payload(settings)["undersampling"]["density_power"]
        assert stamped == _built_density_power(settings) == 1.6

    def test_an_undeclared_arm_stamps_the_applied_value_not_the_schema_default(self):
        settings = _c0_settings(declared=False)
        built = _built_density_power(settings)
        assert settings.model_dump(mode="json")["undersampling"]["density_power"] == 2.0 != built
        payload = build_resolved_config_payload(settings)
        assert payload["undersampling"]["density_power"] == built == 1.6
        assert "density_power" not in payload["_declared"]["undersampling"]

    def test_the_plant_without_the_stamp_is_a_mismatch(self, monkeypatch):
        """Rule 15: with the stamp removed, the dump disagrees with the built accelerator."""
        from spectramr.infrastructure.validation import resolved_config_artifact as artifact

        monkeypatch.setattr(artifact, "_stamp_applied_density_power", lambda s, p: None)
        settings = _c0_settings(declared=False)
        stamped = build_resolved_config_payload(settings)["undersampling"]["density_power"]
        assert stamped != _built_density_power(settings)

    def test_an_arm_no_mask_process_reads_keeps_the_schema_value(self):
        """The score-field strategy reads undersampling.density_power itself: 2.0 is applied."""
        from spectramr.config.settings import TrainingSettings

        settings = TrainingSettings.from_yaml(str(_SCORE_FIELD))
        assert "density_power" not in settings.undersampling.model_fields_set
        payload = build_resolved_config_payload(settings)
        assert payload["undersampling"]["density_power"] == settings.undersampling.density_power == 2.0


def test_the_payload_records_the_child_nodes_as_authored_and_the_judged_keys():
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.resolved_config_artifact import (
        DECLARED_KEY,
        build_resolved_config_payload,
    )

    arm = "n2n_repetition/n2n_k_rep_kernel_m4raw.yaml"
    settings = TrainingSettings.from_yaml(pathlib.Path(__file__).parents[4] / "experiments/inprogress" / arm)
    payload = build_resolved_config_payload(settings)
    node = payload[DECLARED_KEY]["model"]["model_kwargs"]["kernel"]
    assert node["type"] == "complex_unet" and node["params"]["features"] == [32, 64, 128, 256]
    from spectramr.infrastructure.validation.plan_facts import extract_facts

    judged = {row[0]: row for row in extract_facts(settings).to_json()["model"]["child_judgements"]}
    assert judged["kernel.params.features"][1:3] == ["declared", "complex_unet"]
