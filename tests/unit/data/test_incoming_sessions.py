"""What ``serve --save-sessions`` keeps of a streamed session."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spectramr.data.incoming_sessions import IncomingSessions
from spectramr.data.session_file import SessionFile
from tests.unit.data._real_sessions import _header

NY, NX, COILS = 32, 32, 2


def _grids(repetitions: int = 1) -> list[SimpleNamespace]:
    """Two slices a repetition, every second line acquired."""
    rng = np.random.default_rng(0)
    sampled = np.zeros((NY, NX), bool)
    sampled[::2] = True
    return [
        SimpleNamespace(
            counters=(s, 0, 0, r, 0, 0),
            kspace=(rng.standard_normal((COILS, NY, NX)) * (1 + 1j)).astype(np.complex64) * sampled,
            sampled=sampled,
            recon_matrix=(NY, NX),
        )
        for s in range(2)
        for r in range(repetitions)
    ]


def _saved(folder, axis="last", grids=None, header=None) -> list[SessionFile]:
    grids = _grids() if grids is None else grids
    header = _header("FLAIR", True).decode() if header is None else header
    keep = IncomingSessions(folder, "FLAIR", axis, None)
    return [SessionFile(p) for p in keep.save(header, grids)]


def test_a_volume_is_kept_with_what_its_header_states(tmp_path) -> None:
    grids = _grids()
    (file,) = _saved(tmp_path, grids=grids)
    assert file.origin == "measured" and file.coil_maps_policy == "estimate"
    assert file.stated["FLAIR"] == pytest.approx({
        "TR_ms": 7500, "TE_ms": 98, "TI_ms": 1655, "field_t": 0.3, "echo_train": 1,
        "header_flip_deg": 160, "voxel_mm": (7.5, 7.5, 5.0), "phase_encode_axis": -2,
    })  # fmt: skip
    for s, grid in enumerate(grids):
        assert np.array_equal(file.plane("contrasts/FLAIR/kspace", s).numpy(), grid.kspace)
        assert np.array_equal(file.plane("contrasts/FLAIR/mask", s).numpy(), grid.sampled)
    assert file.plane("contrasts/FLAIR/reference", 0) is None and file.faults is None


def test_the_orientation_is_the_arms(tmp_path) -> None:
    grids = _grids()
    (file,) = _saved(tmp_path, axis="first", grids=grids)
    kept = file.plane("contrasts/FLAIR/kspace", 0)
    assert torch.equal(kept, torch.from_numpy(grids[0].kspace).transpose(-1, -2))
    assert file.stated["FLAIR"]["phase_encode_axis"] == -1
    mask = file.plane("contrasts/FLAIR/mask", 0)
    assert torch.equal(mask, mask[:1].expand_as(mask))


def test_every_volume_is_a_subject_of_its_own_and_none_is_written_over(tmp_path) -> None:
    files = _saved(tmp_path, grids=_grids(repetitions=2)) + _saved(tmp_path)
    assert len({f.subject for f in files}) == len(list(tmp_path.iterdir())) == 3
    assert [f.slices for f in files] == [2, 2, 2]


def test_a_value_the_header_lacks_is_left_out(tmp_path) -> None:
    header = _header("FLAIR", True).decode()
    header = header.replace("<TI>1655</TI>", "").replace("<TE>98</TE>", "<TE>20</TE><TE>98</TE>")
    (file,) = _saved(tmp_path, header=header)
    assert "TI_ms" not in file.stated["FLAIR"] and file.stated["FLAIR"]["TE_ms"] == 20


def test_a_zero_in_the_header_is_no_value(tmp_path) -> None:
    header = _header("FLAIR", True).decode().replace("<TE>98</TE>", "<TE>0</TE>")
    (file,) = _saved(tmp_path, header=header)
    assert "TE_ms" not in file.stated["FLAIR"] and file.stated["FLAIR"]["TR_ms"] == 7500
