"""An unstamped checkpoint's ladder comes from the run record written with it, never a guess."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.config.overrides import apply_overrides
from spectramr.infrastructure.checkpointing import codecs, store
from spectramr.infrastructure.checkpointing.horizon_evidence import recorded_horizon
from spectramr.infrastructure.checkpointing.layout import CheckpointLayout
from spectramr.infrastructure.checkpointing.manifest import DEFAULTED
from spectramr.infrastructure.checkpointing.restore import weights
from spectramr.infrastructure.checkpointing.resume import resume
from spectramr.infrastructure.logging.provenance import config_fingerprint
from spectramr.infrastructure.validation.resolved_config_artifact import RESOLVED_CONFIG_NAME
from spectramr.infrastructure.validation.resolved_config_writer import write_resolved_config
from spectramr.models.generators.kspace_horizon_stamp import (
    CROSS_HORIZON_KNOB,
    HORIZON_KEY,
    LEGACY_TIMESTEPS_KNOB,
    stamp_horizon,
)
from tests.fixtures.manifest_stub import stub_manifest
from tests.utils.minimal_settings import minimal_settings_for


def _stamped(T: int, legacy: int | None = None, cross: str | None = None) -> nn.Module:
    torch.manual_seed(0)
    module = nn.Linear(4, 2)
    stamp_horizon(module, T, legacy, cross)
    return module


def _pipeline(gen: nn.Module) -> SimpleNamespace:
    return SimpleNamespace(
        generator=gen,
        discriminator=None,
        optimizer_g=torch.optim.Adam(gen.parameters(), lr=1e-3),
        optimizer_d=None,
        scheduler_g=None,
        scheduler_d=None,
        ema=None,
        scaler=None,
        device="cpu",
    )


def _config() -> SimpleNamespace:
    return SimpleNamespace(checkpoint=SimpleNamespace(format="pt", keep_last_n=5))


def _settings(T: int):
    return apply_overrides(
        minimal_settings_for("reconstruction"), [f"model.model_kwargs.timesteps={T}"]
    )


def _unstamped_checkpoint(run: Path, *, T: int, fingerprint: str | None) -> Path:
    """A checkpoint as a pre-stamp build wrote it: no horizon key, the launch's fingerprint."""
    path = store.save_step(
        _pipeline(_stamped(T)),
        layout=CheckpointLayout.for_run(run),
        config=_config(),
        strategy=None,
        parallel=None,
        early_stopping=None,
        manifest=stub_manifest(config_fingerprint=fingerprint),
        reason="periodic",
        epoch=1,
        step=4,
    )
    state = codecs.read(path)
    del state["models"]["generator"][HORIZON_KEY]
    codecs.write(path, state)
    return path


def _launch(run: Path, T: int, run_id: str) -> Path:
    """One launch's record, written the way the training pipeline writes it."""
    settings = _settings(T)
    run.mkdir(parents=True, exist_ok=True)
    write_resolved_config(run, settings, run_id=run_id)
    return _unstamped_checkpoint(run, T=T, fingerprint=config_fingerprint(settings))


def _resume(path: Path, gen: nn.Module):
    return resume(path, _pipeline(gen), strategy=None, parallel=None, config=_config())


def test_resume_takes_the_recorded_ladder_and_the_next_save_carries_the_stamp(tmp_path):
    path = _launch(tmp_path, 29, "a")
    gen = _stamped(29)
    _resume(path, gen)
    assert int(gen.state_dict()[HORIZON_KEY]) == 29


def test_resume_into_another_ladder_names_both(tmp_path):
    path = _launch(tmp_path, 29, "a")
    with pytest.raises(RuntimeError, match=r"T=29 ladder; this arm declares T=35"):
        _resume(path, _stamped(35))


def test_a_later_launch_that_overwrote_the_canonical_record_is_not_the_evidence(tmp_path):
    path = _launch(tmp_path, 29, "first")
    # The relaunch on the 35-rung ladder rewrites resolved_config.json in the same run dir.
    write_resolved_config(tmp_path, _settings(35), run_id="second")
    found = recorded_horizon(path, codecs.read(path)["meta"])
    assert found is not None and found.timesteps == 29
    assert found.record.name == "resolved_config_run_first.json"
    with pytest.raises(RuntimeError, match=r"T=29 ladder; this arm declares T=35"):
        _resume(path, _stamped(35))


def test_without_a_record_the_resume_refuses_naming_the_remedies(tmp_path):
    path = _unstamped_checkpoint(tmp_path, T=35, fingerprint="feedfacecafe")
    with pytest.raises(
        RuntimeError,
        match=rf"no '{HORIZON_KEY}' stamp.*{LEGACY_TIMESTEPS_KNOB}: 35.*--legacy-checkpoint-timesteps",
    ):
        _resume(path, _stamped(35))
    _resume(path, _stamped(35, legacy=35))


@pytest.mark.parametrize("fingerprint", [None, "000000000000"])
def test_a_missing_or_unmatched_fingerprint_is_no_evidence(tmp_path, fingerprint):
    write_resolved_config(tmp_path, _settings(29), run_id="a")
    path = _unstamped_checkpoint(tmp_path, T=29, fingerprint=fingerprint)
    assert recorded_horizon(path, codecs.read(path)["meta"]) is None


def test_the_canonical_record_alone_is_evidence_when_it_matches(tmp_path):
    settings = _settings(29)
    write_resolved_config(tmp_path, settings)
    assert not list(tmp_path.glob("resolved_config_run_*.json"))
    path = _unstamped_checkpoint(tmp_path, T=29, fingerprint=config_fingerprint(settings))
    found = recorded_horizon(path, codecs.read(path)["meta"])
    assert found is not None and found.timesteps == 29 and found.record.name == RESOLVED_CONFIG_NAME


def test_the_knob_and_the_record_must_agree(tmp_path):
    path = _launch(tmp_path, 29, "a")
    with pytest.raises(RuntimeError, match=rf"{LEGACY_TIMESTEPS_KNOB}=35 asserts.*says T=29"):
        _resume(path, _stamped(35, legacy=35))


def test_weights_transfer_takes_the_record_too(tmp_path):
    path = _launch(tmp_path, 29, "a")
    weights(path, "generator", _stamped(29), policy="exact")
    with pytest.raises(Exception, match=r"T=29 ladder; this arm declares T=1"):
        weights(path, "generator", _stamped(1), policy="overlap")


def test_allow_transfers_weights_across_ladders_with_one_warning(tmp_path, caplog):
    stamped = _launch(tmp_path / "stamped", 29, "a")
    state = codecs.read(stamped)
    state["models"]["generator"][HORIZON_KEY] = torch.tensor(28)
    codecs.write(stamped, state)
    # Schema 2 has no None fingerprint: a converted file whose run recorded none holds the marker.
    unstamped = _unstamped_checkpoint(tmp_path / "bare", T=28, fingerprint=DEFAULTED)
    with caplog.at_level(logging.WARNING):
        for source in (stamped, unstamped, stamped):
            gen = _stamped(1000, cross="allow")
            weights(source, "generator", gen, policy="overlap")
            assert int(gen.state_dict()[HORIZON_KEY]) == 1000
    warned = [r.getMessage() for r in caplog.records if CROSS_HORIZON_KNOB in r.getMessage()]
    assert len(warned) == 2
    assert any("T=28 checkpoint into a T=1000" in m for m in warned)
    assert any("T=unknown checkpoint into a T=1000" in m for m in warned)


def test_allow_never_crosses_ladders_on_resume(tmp_path):
    path = _launch(tmp_path, 29, "a")
    with pytest.raises(
        RuntimeError, match=rf"A resume never crosses ladders, {CROSS_HORIZON_KNOB}"
    ):
        _resume(path, _stamped(35, cross="allow"))


def test_the_default_refuses_a_cross_ladder_transfer(tmp_path):
    path = _launch(tmp_path, 28, "a")
    with pytest.raises(Exception, match=rf"declare model.model_kwargs.{CROSS_HORIZON_KNOB}: allow"):
        weights(path, "generator", _stamped(1), policy="overlap")


def _meta_with(fingerprint: str | None) -> dict:
    return {"manifest": stub_manifest(config_fingerprint=fingerprint)}


def test_the_production_fingerprint_and_record_writer_tie_the_ladder(tmp_path):
    """The hash training stamps (``config_fingerprint(config)``) against the record
    ``write_resolved_config`` writes; neither side goes through the reader's helpers."""
    settings = _settings(29)
    write_resolved_config(tmp_path, settings, run_id="a")
    found = recorded_horizon(tmp_path / "step.pt", _meta_with(config_fingerprint(settings)))
    assert found is not None and found.timesteps == 29


def test_a_fingerprint_of_another_ladder_finds_no_record(tmp_path):
    write_resolved_config(tmp_path, _settings(29), run_id="a")
    other = config_fingerprint(_settings(35))
    assert recorded_horizon(tmp_path / "step.pt", _meta_with(other)) is None


def test_a_record_written_before_a_schema_field_existed_still_ties(tmp_path):
    """The launch's settings lacked a field today's schema defaults; re-validating the
    record would add it back and break the tie, the raw dump does not."""
    import json

    settings = _settings(29)
    assert "deterministic" not in settings.training.model_fields_set  # defaulted, so re-added
    write_resolved_config(tmp_path, settings, run_id="old")
    record = tmp_path / "resolved_config_run_old.json"
    payload = json.loads(record.read_text())
    del payload["training"]["deterministic"]
    record.write_text(json.dumps(payload))
    old_dump = settings.model_dump(mode="json")
    del old_dump["training"]["deterministic"]
    old_fingerprint = config_fingerprint(old_dump)
    assert old_fingerprint != config_fingerprint(settings)
    found = recorded_horizon(tmp_path / "step.pt", _meta_with(old_fingerprint))
    assert found is not None and found.timesteps == 29


def _scheduled_settings(declared: bool):
    from spectramr.infrastructure.training.scheduler_resolution import resolved_schedule_record

    overrides = ["optimization.lr_scheduler_strategy=cosine"] if declared else []
    settings = apply_overrides(_settings(29), overrides)
    return settings, resolved_schedule_record(settings)["scheduler"]


def test_an_undeclared_scheduler_the_writer_replaced_is_reverted_before_hashing(tmp_path):
    import json

    settings, built = _scheduled_settings(declared=False)
    write_resolved_config(tmp_path, settings, run_id="a")
    payload = json.loads((tmp_path / "resolved_config_run_a.json").read_text())
    written = payload["optimization"]["lr_scheduler_strategy"]
    # Precondition: the writer substituted a value the fingerprint never saw.
    assert written == built != settings.optimization.lr_scheduler_strategy
    found = recorded_horizon(tmp_path / "step.pt", _meta_with(config_fingerprint(settings)))
    assert found is not None and found.timesteps == 29


def test_a_declared_scheduler_is_hashed_as_written(tmp_path):
    import json

    settings, _ = _scheduled_settings(declared=True)
    write_resolved_config(tmp_path, settings, run_id="a")
    payload = json.loads((tmp_path / "resolved_config_run_a.json").read_text())
    assert payload["optimization"]["lr_scheduler_strategy"] == "cosine"
    found = recorded_horizon(tmp_path / "step.pt", _meta_with(config_fingerprint(settings)))
    assert found is not None and found.timesteps == 29


def test_a_record_hashed_under_the_old_cosine_default_still_ties(tmp_path):
    """The default became cosine_annealing on 2026-11-18; a launch before that hashed
    ``cosine`` for an undeclared scheduler, and its checkpoint must still find the record."""
    settings, _ = _scheduled_settings(declared=False)
    assert settings.optimization.lr_scheduler_strategy == "cosine_annealing"
    write_resolved_config(tmp_path, settings, run_id="old")
    old_dump = settings.model_dump(mode="json")
    old_dump["optimization"]["lr_scheduler_strategy"] = "cosine"
    found = recorded_horizon(tmp_path / "step.pt", _meta_with(config_fingerprint(old_dump)))
    assert found is not None and found.timesteps == 29
