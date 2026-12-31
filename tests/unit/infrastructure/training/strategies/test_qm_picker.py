"""Each picker returns a chain per volume and records it; learned ones refuse wrong weights."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest
import torch

from spectramr.config.schemas.training.quality_matching import QualityMatchingConfig
from spectramr.data.encodings import write_nifti
from spectramr.infrastructure.checkpointing.frozen import (
    TrainingPeopleOverlapError,
    write_training_record,
)
from spectramr.infrastructure.physics.quality_env import range_records
from spectramr.infrastructure.physics.severity_local import LocalSeverity
from spectramr.infrastructure.training.strategies import qm_learned
from spectramr.infrastructure.training.strategies.qm_picker import build_picker, contrast_volumes
from spectramr.infrastructure.training.strategies.qm_selection import manifest_records
from spectramr.infrastructure.training.strategies.quality_matching_strategy import (
    run_quality_matching,
)
from spectramr.models.generators.degradation_policy import DegradationPolicyNet
from tests.fixtures.frozen_checkpoint import write_checkpoint
from tests.unit.infrastructure.training.strategies.test_quality_matching_strategy import (
    _explicit_cfg,
    _explicit_manifest,
)

ATTR = ["ecfd", "hfrw"]
TARGET = {"ecfd": 0.012, "hfrw": 0.05}


def _qm(**picker):
    return QualityMatchingConfig(
        axes=["complex_gaussian", "resolution_snr"],
        target={"source": "literal", "attributes": ATTR, "override": TARGET},
        match_spacing=False,
        max_evals=20,
        picker=picker or {"name": "fixed"},
    )


def _volume() -> torch.Tensor:
    y, x = torch.meshgrid(torch.linspace(-1, 1, 48), torch.linspace(-1, 1, 48), indexing="ij")
    disc = ((x**2 + y**2) < 0.5).float() + 0.02 * torch.rand(48, 48)
    return disc.expand(2, -1, -1).clone()


def _checkpoint(path: Path, method: str) -> Path:
    torch.manual_seed(0)
    net = DegradationPolicyNet(
        axes=["complex_gaussian", "resolution_snr"], attributes=ATTR, method=method
    )
    return write_checkpoint(path, net)


def test_the_default_builds_no_picker() -> None:
    assert build_picker(_qm(), TARGET, seed=1) is None


def test_the_pick_is_recorded_per_volume() -> None:
    picker = cast(Any, build_picker(_qm(name="search"), TARGET, seed=1))
    picker(_volume(), "a")
    assert [link["axis"] for link in picker.picks["a"]] == ["complex_gaussian", "resolution_snr"]
    assert picker.stamp == {"picker": {"name": "search"}}


@pytest.mark.parametrize(("name", "method"), [("policy", "policy_gradient"), ("regression",) * 2])
def test_a_network_picks_and_its_weights_are_stamped(
    tmp_path: Path, name: str, method: str
) -> None:
    weights = _checkpoint(tmp_path / "net.pt", method)
    qm = _qm(name=name, checkpoint=str(weights), training_people="unknown")
    picker = cast(Any, build_picker(qm, TARGET, seed=1))
    picker(_volume(), "a")
    assert picker.stamp["picker"]["weights"]["training_people"] == "unknown"
    assert len(picker.stamp["picker"]["weights"]["sha256"]) == 64


def test_weights_of_the_other_method_are_refused(tmp_path: Path) -> None:
    weights = _checkpoint(tmp_path / "net.pt", "regression")
    qm = _qm(name="policy", checkpoint=str(weights), training_people="unknown")
    with pytest.raises(Exception, match="trained for something else"):
        build_picker(qm, TARGET, seed=1)


def test_the_contrast_step_returns_noiseless_input_and_target_on_the_protocol_grid(
    tmp_path: Path,
) -> None:
    labels = torch.zeros(40, 40, 40)
    labels[10:30, 10:30, 10:30] = 2
    for key, image in (("t1w", labels * 10), ("t2w", labels + 5), ("labels", labels)):
        write_nifti(image[None], np.diag([2.0, 2.0, 2.0, 1.0]), tmp_path / f"a_{key}.nii")
    row = {"name": "a", "t1w": "a_t1w.nii", "t2w": "a_t2w.nii", "labels": "a_labels.nii"}
    (tmp_path / "people.json").write_text(json.dumps([row]))
    step = QualityMatchingConfig(
        axes=["complex_gaussian"],
        target={"source": "literal", "attributes": ATTR, "override": TARGET},
        match_spacing=False,
        picker={"name": "search"},
        contrast_step={
            "people": str(tmp_path / "people.json"),
            "protocol": "hyperfine_rc8_axial",
            "contrast": "T1w",
        },
    ).contrast_step
    ((stem, person, degraded, clean, spacing, split),) = contrast_volumes(
        step, seed=1, device=torch.device("cpu")
    )
    assert (stem, person, split) == ("a_T1w", "a", "train")
    assert degraded.shape == clean.shape and len(spacing) == 3
    assert not torch.allclose(degraded, clean)


@pytest.mark.parametrize("case", ["no manifest", "row without subject_id", "trained on them"])
def test_recorded_weights_refuse_volumes_they_cannot_clear(tmp_path: Path, case: str) -> None:
    weights = _checkpoint(tmp_path / "net.pt", "regression")
    write_training_record(weights, "toy", ["p1"])
    picker = cast(
        Any, build_picker(_qm(name="regression", checkpoint=str(weights)), TARGET, seed=1)
    )
    row = {"target_path": str(tmp_path / "v.nii"), "subject_id": "p1"}
    if case == "row without subject_id":
        del row["subject_id"]
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"records": [row]}))
    paths = [None] if case == "no manifest" else [[row["target_path"]]]
    message = {"trained on them": "trained on", "no manifest": "without a manifest"}
    with (
        pytest.raises(TrainingPeopleOverlapError, match=message.get(case, "no subject_id")),
        patch.object(qm_learned, "manifest_records", lambda _: [row]),
    ):
        picker.refuse_volumes(paths, [str(manifest)])


def test_the_run_refuses_a_training_person_before_it_writes(tmp_path: Path) -> None:
    manifest = _explicit_manifest(tmp_path, n=2)
    weights = tmp_path / "net.pt"
    net = DegradationPolicyNet(
        axes=["complex_gaussian"], attributes=["tenengrad_variance"], method="regression"
    )
    write_checkpoint(weights, net)
    write_training_record(weights, "toy", [manifest_records(manifest)[0]["subject_id"]])
    picker = {"name": "regression", "checkpoint": str(weights)}
    cfg = _explicit_cfg(tmp_path, manifest, synthesise=True, picker=picker)
    with pytest.raises(TrainingPeopleOverlapError, match="trained on"):
        run_quality_matching(cfg, torch.zeros(1), hq_manifest=None)
    assert not (tmp_path / "out" / "calibration.yaml").exists()


def test_a_network_with_ranges_picks_only_with_the_same_ranges(tmp_path: Path) -> None:
    ranges = {"complex_gaussian": {"start": 40.0, "end": 30.0}}  # SNR
    qm = _qm(name="policy", checkpoint="x", training_people="unknown", severity_axes=ranges)
    torch.manual_seed(0)
    net = DegradationPolicyNet(
        axes=["complex_gaussian", "resolution_snr"], attributes=ATTR,
        severity_axes=range_records(qm.picker.severity_axes),
    )  # fmt: skip
    with torch.no_grad():
        net.actions.bias[:2] = 20.0
    weights = str(write_checkpoint(tmp_path / "net.pt", net))
    known = {"name": "policy", "checkpoint": weights, "training_people": "unknown"}
    picker = cast(Any, build_picker(_qm(**known, severity_axes=ranges), TARGET, seed=1))
    chain = picker(_volume(), "a")
    local = LocalSeverity.resolve("complex_gaussian", qm.picker.severity_axes["complex_gaussian"])
    assert 0.0 < chain.links[0].theta < local.native_theta(1.0) < 1.0
    with pytest.raises(Exception, match="severity_axes"):
        build_picker(_qm(**known), TARGET, seed=1)


@pytest.mark.parametrize(
    ("picker", "reason"),
    [
        ({"name": "search"}, "reads no severity_axes"),
        ({"name": "policy", "checkpoint": "x"}, "not in axes"),
    ],
)
def test_a_range_the_picker_does_not_read_is_refused(picker: dict, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        _qm(**picker, severity_axes={"rigid_motion": {"start": 0.0, "end": 4.0}})
