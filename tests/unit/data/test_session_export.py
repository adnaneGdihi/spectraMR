"""A session written to a file and read back is the item it was."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane.datasets.session_files import SessionFileDataset
from spectramr.data.session_export import export_dataset, session_record
from spectramr.data.session_slots import session_slots
from spectramr.infrastructure.builders.directors.data_pipeline_director import DataPipelineDirector
from tests.unit.data._session_files import NAMES, record, scan, tiny_arm


def _validation(config: TrainingSettings):
    director = DataPipelineDirector(config, torch.device("cpu"))
    _, loader = director.build_dataloaders(
        val_only=True, num_workers=0, persistent_workers=False, val_batch_size=1
    )
    return loader.dataset


def test_a_simulated_session_makes_the_round_trip(tmp_path) -> None:
    config = tiny_arm()
    dataset = _validation(config)
    paths = export_dataset(dataset, config.data.scanner_twin, tmp_path, limit=1)
    assert len(paths) == 1
    given = dataset[0]
    back = SessionFileDataset(paths, session_slots(config.data), allow_missing=False)[0]
    for key, value in given.items():
        if key not in back or not isinstance(value, torch.Tensor):
            continue
        assert back[key].shape == value.shape and back[key].dtype == value.dtype, key
        if value.is_floating_point() or value.is_complex():
            assert (back[key] - value).abs().max() <= 1e-5 * value.abs().max(), key
        else:
            assert torch.equal(back[key], value), key
    # What the network and the losses read is all there.
    assert set(given) - set(back) == {"metadata", "contrast", "condition_index", "lesion_cnr"}
    for old, new in zip(given["acquisition_params"], back["acquisition_params"], strict=True):
        assert {k: new[k] for k in old} == pytest.approx(old)


def test_measured_slices_become_one_file(tmp_path) -> None:
    from spectramr.data.session_file import SessionFile, write_session_file

    config = tiny_arm()
    slots = session_slots(config.data)
    first = write_session_file(tmp_path / "in" / "p1.h5", record())
    dataset = SessionFileDataset([first], slots, allow_missing=False)
    (path,) = export_dataset(dataset, config.data.scanner_twin, tmp_path / "out")
    again = SessionFileDataset([path], slots, allow_missing=False)
    assert len(again) == 2 and again.files[0].origin == "measured"
    a, b = dataset[1]["contrast_kspace"], again[1]["contrast_kspace"]
    assert torch.allclose(a, b, atol=1e-6)
    # Its noise was estimated from the k-space, which is not a statement of the scanner.
    assert "noise_sd" not in again.files[0].stated["t1w"]
    noisy = record(contrasts={n: scan(noise_sd=2.0) for n in NAMES})
    dataset = SessionFileDataset(
        [write_session_file(tmp_path / "in" / "p2.h5", noisy)], slots, allow_missing=False
    )
    (path,) = export_dataset(dataset, config.data.scanner_twin, tmp_path / "stated")
    assert SessionFile(path).stated["t1w"]["noise_sd"] == pytest.approx((2.0, 2.0))


def test_the_names_must_be_of_the_contrasts() -> None:
    config = tiny_arm()
    item = _validation(config)[0]
    with pytest.raises(ValueError, match="name 4 contrasts"):
        session_record([item], NAMES[:2])
    with pytest.raises(ValueError, match="has no place in a session file"):
        session_record([item | {"target_acquisition_params": {}}], NAMES)
