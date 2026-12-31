"""``dataset_type: dicom`` from a YAML through the director: DICOM folders are read where they lie."""

from __future__ import annotations

import hashlib
import logging
import multiprocessing
from pathlib import Path

import numpy as np
import pytest
import spectramr_io as sio
import torch
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.directors.data_pipeline_director import DataPipelineDirector
from tests.unit.data.builders import _dicom_study as made
from tests.unit.pipelines._scan_arms import arm


def _merged(node: dict, edits: dict) -> dict:
    for key, value in edits.items():
        nested = isinstance(value, dict) and isinstance(node.get(key), dict)
        node[key] = _merged(node[key], value) if nested else value
    return node


def _config(tmp_path: Path, *data: str, patch=(8, 8, 4)):
    """The arm of ``_scan_arms`` with each YAML block of ``data`` merged in, whole volumes a step."""
    arm(tmp_path, "dataset_type: dicom\n", patch=patch)
    path = tmp_path / "arm.yaml"
    config = yaml.safe_load(path.read_text())
    split = "{split: {type: random, validation_fraction: 0.25}, modes: {train: {sampler: {type: full}}}}"
    for block in (split, *data):
        _merged(config["data"], yaml.safe_load(block))
    path.write_text(yaml.safe_dump(config))
    return TrainingSettings.from_yaml(str(path))


def _sides(config, device: str = "cpu") -> tuple:
    return DataPipelineDirector(config, torch.device(device)).build_dataloaders(
        num_workers=0, persistent_workers=False
    )


def _volumes(tmp_path: Path) -> tuple[Path, str]:
    root = made.study(tmp_path / "study")
    sio.manifest_build(str(root), "dicom_folders", str(tmp_path / "m.json"))
    return root, f"source: {{index_path: {tmp_path / 'm.json'}}}\n"


def _pairs(tmp_path: Path) -> tuple[Path, str]:
    root = made.study(tmp_path / "study")
    manifest = made.paired_manifest(root, tmp_path / "p.json")
    return root, f"source: {{paired_manifest_path: {manifest}}}\n"


def _served(dataset) -> list:
    return [dataset[i] for i in range(len(dataset))]


def test_two_volumes_of_a_folder_are_two_items_of_one_subject(tmp_path):
    root, source = _volumes(tmp_path)
    train, val = (_served(loader.dataset) for loader in _sides(_config(tmp_path, source)))
    subjects = [{str(i["subject_id"]) for i in side} for side in (train, val)]
    assert [len(s) for s in subjects] == [3, 1] and not subjects[0] & subjects[1]
    assert len(val) == 2 and val[0]["file_id"] != val[1]["file_id"]
    for item in val:
        echo = {"echo1": 10.0, "echo2": 20.0}[item["dicom_volume"]]
        want = made.stored(root / item["subject_id"] / "T1", echo)
        image = item["input"].data.numpy()
        assert image.shape == (1, made.COLUMNS, made.ROWS, made.SLICES)
        np.testing.assert_array_equal(image[0], want)


def test_a_pair_within_one_folder_is_an_input_and_its_target(tmp_path):
    root, source = _pairs(tmp_path)
    train, val = _sides(_config(tmp_path, source))
    assert (len(train.dataset), len(val.dataset)) == (3, 1)
    (item,) = _served(val.dataset)
    folder = root / item["subject_id"] / "T1"
    np.testing.assert_array_equal(item["input"].data[0], made.stored(folder, 20.0))
    np.testing.assert_array_equal(item["target"].data[0], made.stored(folder, 10.0))


@pytest.mark.gpu
def test_a_pair_reaches_the_gpu_with_the_values_it_has_on_the_cpu(tmp_path):
    _, source = _pairs(tmp_path)
    config = _config(tmp_path, source, "processing: {normalization_type: minmax}")
    here, there = (next(iter(_sides(config, d)[1])) for d in ("cpu", "cuda"))
    for key in ("input", "target"):
        torch.testing.assert_close(there[key].cpu(), here[key].cpu(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("mode", "first", "second"), [("hf_to_ulf", 10.0, 20.0), ("hf_to_hf", 10.0, 10.0)]
)
def test_the_direction_of_a_pair_moves_the_volume_names_too(tmp_path, mode, first, second):
    root, source = _pairs(tmp_path)
    config = _config(tmp_path, source, f"pairing: {{bidirectional_mode: {mode}}}\n")
    (item,) = _served(_sides(config)[1].dataset)
    folder = root / item["subject_id"] / "T1"
    np.testing.assert_array_equal(item["input"].data[0], made.stored(folder, first))
    np.testing.assert_array_equal(item["target"].data[0], made.stored(folder, second))


def test_slice_mode_cuts_the_last_axis_even_where_two_other_sizes_agree(tmp_path, monkeypatch):
    # Rows and slices are both 8: a depth axis guessed from the sizes would be the column axis.
    root = made.study(tmp_path / "study", slices=8)
    sio.manifest_build(str(root), "dicom_folders", str(tmp_path / "m.json"))
    from spectramr.data.plane.datasets.universal import UniversalMRIDataset

    reads, real = [], UniversalMRIDataset.__getitem__
    monkeypatch.setattr(
        UniversalMRIDataset, "__getitem__", lambda s, i: reads.append(i) or real(s, i)
    )
    source = f"source: {{index_path: {tmp_path / 'm.json'}}}\n"
    config = _config(tmp_path, source, "sampling: {enable_slice_2d: true}", patch=(8, 8, 1))
    _, val = _sides(config)
    assert not reads  # the depth comes from the headers
    assert len(val.dataset) == 2 * 8
    item = val.dataset[3]
    want = made.stored(root / item["subject_id"] / "T1", 10.0 * int(item["dicom_volume"][-1]))
    np.testing.assert_array_equal(item["input"].data[0, ..., 0], want[..., 3])


@pytest.mark.parametrize("when", ["before", "during"])
def test_node_local_staging_serves_what_the_network_path_serves(tmp_path, when):
    root, source = _pairs(tmp_path)
    (root / "sub0" / "T1" / "notes.txt").write_text("beside the slices")
    want = _served(_sides(_config(tmp_path, source))[0].dataset)
    stage = tmp_path / "stage"
    staging = f"staging: {{mode: node_local, root: {stage}, when: {when}, min_free_gb: 0}}\n"
    train, val = _sides(_config(tmp_path, source, staging))
    got = _served(train.dataset)
    for a, b in zip(got, want, strict=True):
        assert a["file_id"] == b["file_id"]
        for key in ("input", "target"):
            np.testing.assert_array_equal(a[key].data, b[key].data)
            np.testing.assert_array_equal(a[key].affine, b[key].affine)
    if when == "before":
        folders = {Path(r["primary_path"]) for r in train.dataset.index + val.dataset.index}
        assert all(stage in f.parents for f in folders)
        assert sum(len(list(f.glob("*.dcm"))) for f in folders) == 4 * 2 * made.SLICES


def _digest(path: Path) -> tuple[list[str], str]:
    items = _served(_sides(TrainingSettings.from_yaml(str(path)))[0].dataset)
    pixels = hashlib.sha256(b"".join(i["input"].data.numpy().tobytes() for i in items))
    return [i["file_id"] for i in items], pixels.hexdigest()


def test_four_processes_build_and_stage_the_same_dataset_at_once(tmp_path):
    _, source = _pairs(tmp_path)
    staging = f"staging: {{mode: node_local, root: {tmp_path / 'stage'}, min_free_gb: 0}}\n"
    _config(tmp_path, source, staging)
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        first, *others = pool.map(_digest, [tmp_path / "arm.yaml"] * 4, chunksize=1)
    assert len(first[0]) == 3 and all(o == first for o in others)
    assert not list((tmp_path / "stage").rglob("*.partial.*"))


def test_nothing_that_names_the_patient_leaves_the_files(tmp_path, caplog):
    _, source = _volumes(tmp_path)
    with caplog.at_level(logging.DEBUG):
        loaders = _sides(_config(tmp_path, source))
        batches = [batch for loader in loaders for batch in loader]
    said = [(tmp_path / "m.json").read_text(), caplog.text, *map(str, batches)]
    said += [str(loader.dataset.index) for loader in loaders]
    assert batches and not {v for v in made.PERSON.values() for text in said if v in text}


def test_a_folder_of_several_volumes_that_names_none_is_refused_with_the_names(tmp_path):
    from spectramr.data.plane.datasets.universal import UniversalMRIDataset

    folder = made.two_echoes(tmp_path / "T1", 1)
    dataset = UniversalMRIDataset(
        [{"primary_path": str(folder), "subject_id": "a"}], io_strategy="nifti", route="dicom"
    )
    with pytest.raises(ValueError, match=r"holds 2 volumes.*echo1.*echo2|echo2.*echo1"):
        dataset[0]


def test_a_directory_is_scanned_by_its_profile(tmp_path):
    root = made.study(tmp_path / "study")
    datasets = f"datasets: [{{name: dicom_folders, path: {root}, split: both}}]\n"
    train, val = _sides(_config(tmp_path, datasets))
    assert (len(train.dataset), len(val.dataset)) == (6, 2)


@pytest.mark.parametrize("person", ["sub9", "sub0"])
def test_split_folders_decide_the_sides_and_nobody_is_on_two(tmp_path, person):
    root = tmp_path / "study"
    made.series(root / "train" / "sub0" / "T1", 0)
    made.series(root / "val" / person / "T1", 1)
    sio.manifest_build(str(root), "dicom_split_folders", str(tmp_path / "m.json"))
    source = f"source: {{index_path: {tmp_path / 'm.json'}}}\nsplit: {{type: manifest}}\n"
    config = _config(tmp_path, source)
    if person == "sub0":
        with pytest.raises(ValueError, match="sub0"):
            _sides(config)
        return
    sides = [[i["subject_id"] for i in _served(loader.dataset)] for loader in _sides(config)]
    assert sides == [["sub0"], ["sub9"]]
