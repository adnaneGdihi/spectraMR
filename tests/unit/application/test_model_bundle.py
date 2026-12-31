"""Pack, verify and tamper with a bundle built from a small synthetic checkpoint."""

import json

import pytest
import torch
import yaml
from pydantic import ValidationError

from spectramr.application.model_bundle import check_config, pack_bundle, verify_bundle
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.validation.inference_settings import resolve_inference_settings
from spectramr.infrastructure.validation.resolved_config_artifact import (
    build_resolved_config_payload,
)
from tests.fixtures.manifest_stub import stub_manifest
from tests.fixtures.run_state_files import write_run_state
from tests.fixtures.self_supervised_batches import load_arm


def _card(**over):
    card = yaml.safe_load(
        """
        name: unet-seg
        version: "1.0.0"
        inputs: {contrast: [T1w], field_strength_tesla: [0.3], matrix: [256, 256], coils: 1}
        training_data: synthetic
        metrics: {val_dice: 0.9}
        intended_use: research
        limits: not validated
        licence: Apache-2.0
        spectramr_io_version: "0.1.0"
        """
    )
    card.update(over)
    return card


@pytest.fixture
def checkpoint(tmp_path):
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "resolved_config.json").write_text(json.dumps({"_declared": {"model": {}}}))
    manifest = stub_manifest()
    manifest["run"]["library_versions"].pop("spectramr_io", None)
    return write_run_state(
        run / "checkpoints" / "best.safetensors",
        {"generator": {"w": torch.ones(2)}},
        extra_parts={"sched": {"generator": {}}},
        manifest=manifest,
    )


def test_a_packed_bundle_verifies_and_leaves_training_state_behind(checkpoint, tmp_path):
    bundle = pack_bundle(checkpoint, _card(), tmp_path / "out")
    manifest = verify_bundle(bundle)
    assert bundle.name == "unet-seg-1.0.0"
    assert manifest.spectramr_io_version == "0.1.0"
    assert "sched" not in codecs.read(bundle / "weights.safetensors")
    with pytest.raises(FileExistsError):
        pack_bundle(checkpoint, _card(), tmp_path / "out")


@pytest.mark.parametrize("field", ["licence", "limits", "metrics", "inputs", "training_data"])
def test_a_missing_card_field_is_refused(checkpoint, tmp_path, field):
    card = _card()
    del card[field]
    with pytest.raises(ValidationError, match=field):
        pack_bundle(checkpoint, card, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_an_unrecorded_io_version_must_be_declared(checkpoint, tmp_path):
    card = _card()
    del card["spectramr_io_version"]
    with pytest.raises(ValueError, match="spectramr_io_version"):
        pack_bundle(checkpoint, card, tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []


def test_a_changed_or_added_file_is_refused(checkpoint, tmp_path):
    bundle = pack_bundle(checkpoint, _card(), tmp_path / "out")
    config = bundle / "resolved_config.json"
    original = config.read_text()
    config.write_text(original + " ")
    with pytest.raises(ValueError, match="checksum"):
        verify_bundle(bundle)
    config.write_text(original)
    (bundle / "extra.py").write_text("")
    with pytest.raises(ValueError, match="unexpected"):
        verify_bundle(bundle)


@pytest.mark.parametrize(
    "declared",
    [
        {"plugins": {"enabled": True, "paths": ["evil"]}},
        {"training": {"strategy_class": "evil.Strategy"}},
        {"training": {"evaluation": {"metrics": {"m": {"target": "os.system"}}}}},
    ],
)
def test_a_config_that_names_outside_code_is_refused(declared):
    with pytest.raises(ValueError, match="may not"):
        check_config(declared)


def test_the_packed_weights_record_their_new_format(checkpoint, tmp_path):
    bundle = pack_bundle(checkpoint, _card(), tmp_path / "out")
    assert codecs.read(bundle / "weights.safetensors")["meta"]["format"] == "safetensors"


def test_no_path_host_or_user_of_the_training_machine_survives_packing(tmp_path):
    secret = "/project/lab/alice"
    settings = load_arm("ei_multicoil_m4raw_r4")
    payload = build_resolved_config_payload(settings)
    payload["_declared"]["data"]["source"]["root"] = f"{secret}/databases/m4raw"
    payload["_data_root"] = {"root": f"{secret}/databases/m4raw", "declared": "x", "base": None}
    payload["command"] = f"spectramr train --config {secret}/arm.yaml"
    payload["env"] = {"hostname": "node-secret", "user": "alice"}
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    source = run / "resolved_config.json"
    source.write_text(json.dumps(payload))
    manifest = stub_manifest(run_id=f"{secret}/runs/r1")
    checkpoint = write_run_state(
        run / "checkpoints" / "best.safetensors",
        {"generator": {"w": torch.ones(2)}},
        manifest=manifest,
    )
    before = source.read_bytes()

    bundle = pack_bundle(
        checkpoint, _card(training_data=f"scans in {secret}/databases"), tmp_path / "out"
    )

    for file in bundle.iterdir():
        content = file.read_bytes()
        assert b"alice" not in content and b"node-secret" not in content, file.name
    assert source.read_bytes() == before
    verify_bundle(bundle)
    loaded, origin = resolve_inference_settings(None, bundle / "weights.safetensors")
    assert origin["kind"] == "resolved_config"
    assert loaded.data.source.root.endswith("m4raw")
