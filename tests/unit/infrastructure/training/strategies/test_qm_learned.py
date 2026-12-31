"""Learned steps in quality matching: built by the production run, and kept off their people."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import yaml

from spectramr.config.schemas.training.quality_matching import QualityMatchingConfig
from spectramr.data.encodings import write_nifti
from spectramr.infrastructure.checkpointing.frozen import (
    TrainingPeopleOverlapError,
    write_training_record,
)
from spectramr.infrastructure.physics.mixed_chain import MixedChain
from spectramr.infrastructure.physics.quality_descriptors import measure_attributes
from spectramr.infrastructure.training.strategies.qm_learned import (
    chain_entries,
    refuse_training_people,
)
from spectramr.infrastructure.training.strategies.quality_matching_strategy import (
    run_quality_matching,
)
from spectramr.models.init_registry import populate_model_registry
from spectramr.models.registry import get_model_class
from tests.fixtures.frozen_checkpoint import write_checkpoint

KW = {"features": 4, "num_layers": 3, "num_cascades": 1, "blur_cutoff": 0.5}


@pytest.fixture
def checkpoint(tmp_path):
    populate_model_registry()
    torch.manual_seed(0)
    return write_checkpoint(tmp_path / "w.pt", get_model_class("modl_ulf")(**KW))


def _config(checkpoint, tmp_path, people="unknown", goal=0.02):
    step = {"model": "modl_ulf", "checkpoint": str(checkpoint), "model_kwargs": KW,
            "provides": ["contrast"], "training_people": people}  # fmt: skip
    return QualityMatchingConfig(
        axes=[step, "t2star_blur"],
        target={"source": "literal", "attributes": ["tenengrad_variance"],
                "override": {"tenengrad_variance": goal}},
        max_evals=20, min_gap_closed=0.0, output_dir=str(tmp_path / "out"),
        match_spacing=False, synthesise=False,
    )  # fmt: skip


def _manifest(tmp_path, people):
    from spectramr.data.index.manifest_v1 import write_v1

    rows = [{"path": f"{p}.nii.gz", "subject_id": p, "contrast": "T1w",
             "target_path": f"{p}_t.nii.gz", "target_contrast": "T1w",
             "pairing_status": "paired", "split_hint": "train"} for p in people]  # fmt: skip
    for name in [v for p in people for v in (f"{p}.nii.gz", f"{p}_t.nii.gz")]:
        write_nifti(torch.ones(1, 4, 4, 4), np.eye(4), tmp_path / name)
    write_v1("manifest_from_pairs", tmp_path, "flat_nifti", rows, tmp_path / "m.json")
    return tmp_path / "m.json", [str(tmp_path / f"{p}.nii.gz") for p in people]


def test_the_run_fits_only_the_axis_and_stamps_the_step(checkpoint, tmp_path):
    hq = torch.rand(2, 32, 32, generator=torch.Generator().manual_seed(0))
    entries = chain_entries(_config(checkpoint, tmp_path).axes, hq.device)
    made = MixedChain(entries, [0.5]).apply(hq[:, None], seed=0)[:, 0]
    goal = measure_attributes(made, attributes=["tenengrad_variance"])["tenengrad_variance"]
    result = run_quality_matching(_config(checkpoint, tmp_path, goal=goal), hq)
    assert result.chain.links[0].theta == pytest.approx(0.5, abs=0.05)
    assert [link.axis for link in result.chain.links] == ["t2star_blur"]
    doc = yaml.safe_load((tmp_path / "out" / "calibration.yaml").read_text())
    step, axis = doc["chain"]
    assert step["learned_step"]["step"] == "modl_ulf"
    assert step["learned_step"]["training_people"] == "unknown"
    assert axis["axis"] == "t2star_blur"
    assert doc["status"] == "SIMULATED" and doc["digital_twin"] is None


def test_a_person_of_the_training_set_is_refused(checkpoint, tmp_path):
    write_training_record(checkpoint, "d", ["p1"])
    entries = chain_entries(_config(checkpoint, tmp_path, "record").axes, torch.device("cpu"))
    manifest, paths = _manifest(tmp_path, ["p1", "p2"])
    refuse_training_people(entries, [paths[1:], ()], [None, str(manifest)])
    with pytest.raises(TrainingPeopleOverlapError, match="trained on 1"):
        refuse_training_people(entries, [paths], [str(manifest)])
    with pytest.raises(TrainingPeopleOverlapError, match="no subject_id"):
        refuse_training_people(entries, [["elsewhere.nii"]], [str(manifest)])


def test_the_run_refuses_volumes_nobody_can_name(checkpoint, tmp_path):
    write_training_record(checkpoint, "d", ["p1"])
    with pytest.raises(TrainingPeopleOverlapError, match="without a manifest"):
        run_quality_matching(_config(checkpoint, tmp_path, "record"), torch.rand(2, 32, 32))


def test_a_physics_chain_needs_no_people_and_no_network(tmp_path):
    assert chain_entries(["gibbs"], torch.device("cpu")) == ["gibbs"]
    refuse_training_people(["gibbs"], [None], [None])


def test_a_step_of_another_contrast_than_the_cohort_is_refused(checkpoint, tmp_path):
    write_training_record(checkpoint, "d", ["p1"], contrast="T1w")
    axes = _config(checkpoint, tmp_path, "record").axes
    chain_entries(axes, torch.device("cpu"), "t1w")
    with pytest.raises(ValueError, match="for contrast 'T1w', not 't2w'"):
        chain_entries(axes, torch.device("cpu"), "t2w")
