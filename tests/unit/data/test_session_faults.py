"""Faults of a session file: their names, one set or one a contrast, and what a batch gets."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.scan_faults import FAULT_NAMES
from spectramr.data.plane.datasets.session_files import SessionFileDataset
from spectramr.data.session_export import export_dataset
from spectramr.data.session_faults import Faults
from spectramr.data.session_file import SessionFile, write_session_file
from spectramr.data.session_slots import session_slots
from tests.unit.data._session_files import NAMES, record, tiny_arm
from tests.unit.data.test_session_export import _validation


@pytest.mark.parametrize(
    "names,strength,says",
    [
        (("motion",), torch.zeros(2), "one strength and one known flag"),
        (("motion", "motion"), torch.zeros(2), "one strength and one known flag"),
        (("ghost",), torch.zeros(1), "ghost"),
    ],
)
def test_a_fault_has_a_known_name_a_strength_and_a_flag(names, strength, says) -> None:
    with pytest.raises(ValueError, match=says):
        Faults(names, strength, torch.ones_like(strength))


def test_faults_of_the_wrong_number_of_contrasts_leave_no_file(tmp_path) -> None:
    faults = Faults(("noise",), torch.zeros(2, 1), torch.ones(2, 1))
    with pytest.raises(ValueError, match="2 contrasts in a file of 4"):
        write_session_file(tmp_path / "a.h5", record(faults=faults))
    assert not list(tmp_path.iterdir())


def test_a_batch_has_the_stated_faults_and_the_others_unknown(tmp_path) -> None:
    whole = Faults(("noise", "motion"), torch.tensor([0.2, 9.0]), torch.tensor([True, False]))
    each = Faults(("b0",), torch.tensor([[5.0], [7.0]]), torch.ones(2, 1))
    paths = [
        write_session_file(tmp_path / f"{i}.h5", record(names, f"p{i}", faults=faults))
        for i, (names, faults) in enumerate([(NAMES, whole), (("t2w", "t1w"), each), (NAMES, None)])
    ]
    data = SessionFileDataset(paths, session_slots(tiny_arm().data), allow_missing=True)
    noise, b0 = FAULT_NAMES.index("noise"), FAULT_NAMES.index("b0")
    first, second, third = data[0], data[2], data[4]
    assert first["fault_known"].sum(0).nonzero().flatten().tolist() == [noise]
    assert first["fault_strength"][:, noise].tolist() == pytest.approx([0.2] * 4)
    assert first["fault_strength"].count_nonzero() == 4  # the unknown 9 mm are not served
    # The arm's order is t1w, pdw, t2w, dwi; the file has t2w first.
    assert second["fault_strength"][:, b0].tolist() == [7.0, 0.0, 5.0, 0.0]
    assert second["fault_known"][:, b0].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert not third["fault_known"].any()


def test_files_that_say_nothing_serve_no_faults(tmp_path) -> None:
    path = write_session_file(tmp_path / "a.h5", record())
    slots = session_slots(tiny_arm().data)
    assert "fault_known" not in SessionFileDataset([path], slots, allow_missing=False)[0]


def test_the_record_of_a_simulated_session_goes_through_a_file(tmp_path) -> None:
    config = tiny_arm(scan_record=True)
    dataset = _validation(config)
    paths = export_dataset(dataset, config.data.scanner_twin, tmp_path, limit=1)
    given = dataset[0]
    back = SessionFileDataset(paths, session_slots(config.data), allow_missing=False)[0]
    assert given["fault_known"].any() and SessionFile(paths[0]).faults.strength.ndim == 2
    for key in ("fault_known", "fault_strength"):
        torch.testing.assert_close(back[key], given[key] * given["fault_known"])
