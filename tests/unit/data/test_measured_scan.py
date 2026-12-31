"""A measured scan is ordered onto the played sequence, and refused when the two disagree."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spectramr.data import measured_scan
from spectramr.data.measured_scan import on_axes, read_measured_scan
from tests.fixtures.scan_folder import FIELD_T, N, numbered, sequence_text, write_folder


def test_samples_land_where_the_sequence_reads_them(tmp_path):
    scan = read_measured_scan(write_folder(tmp_path / "s", numbered(), sequence_text()))
    assert scan.ordered_by == "play order" and scan.read_axis == "x" and scan.notes == ()
    assert scan.field_t == pytest.approx(FIELD_T) and scan.measured_object == "phantom"
    kspace, sampled = on_axes(scan.signal, scan)
    # Rows are played from the lowest ky up.
    assert torch.equal(kspace[0, 0].real, torch.arange(1.0, N * N + 1).reshape(N, N))
    assert sampled.all() and kspace.shape == (1, 1, N, N)


def test_the_rows_of_a_fast_spin_echo_follow_its_events(tmp_path):
    text = sequence_text(train=4)
    scan = read_measured_scan(write_folder(tmp_path / "s", numbered(), text))
    kspace, _ = on_axes(scan.signal, scan)
    rows = np.rint(scan.code.k.reshape(N, N, 3)[:, 0, 1] * 0.2).astype(int) + N // 2
    assert rows.tolist() != list(range(N))
    assert kspace[0, 0, rows, 0].real.tolist() == [1.0 + N * i for i in range(N)]


@pytest.mark.parametrize("cut", [np.s_[:, :-1], np.s_[:, :, :-1]])
def test_another_number_of_readouts_or_samples_raises(tmp_path, cut):
    folder = write_folder(tmp_path / "s", numbered(), sequence_text())
    short = numbered()[cut]
    from tests.fixtures import scan_folder

    k = scan_folder.encode(sequence_text()).k.reshape(N, N, 3)[cut[1:]]
    heads, _, _ = scan_folder.ismrmrd.acquisitions(
        [((), 0, 0)] * short.shape[1], ns=short.shape[2], nc=1, channels=(0,), td=3
    )
    (folder / "data.mrd").unlink()
    scan_folder.ismrmrd.write(
        folder / "data.mrd", heads, list(short.swapaxes(0, 1)), list(k.astype(np.float32))
    )
    with pytest.raises(ValueError, match=rf"plays {N} readouts of \[{N}\] samples"):
        read_measured_scan(folder)


def test_a_missing_file_and_a_missing_frequency_raise(tmp_path):
    folder = write_folder(tmp_path / "s", numbered(), sequence_text())
    (folder / "meta.json").write_text("{}")
    with pytest.raises(ValueError, match="larmor_frequency"):
        read_measured_scan(folder)
    (folder / "meta.json").unlink()
    with pytest.raises(FileNotFoundError, match=r"missing \['meta.json'\]"):
        read_measured_scan(folder)


def test_a_header_field_in_another_unit_is_reported_and_not_used(tmp_path):
    folder = write_folder(tmp_path / "s", numbered(), sequence_text(), stated_t=1e6 * FIELD_T)
    scan = read_measured_scan(folder)
    assert scan.field_t == pytest.approx(FIELD_T)
    assert len(scan.notes) == 1 and scan.notes[0].startswith("field:")


def test_the_source_record_names_the_object(tmp_path):
    folder = write_folder(tmp_path / "extracted" / "s", numbered(), sequence_text())
    (tmp_path / "SOURCE.json").write_text(json.dumps({"anatomy": "brain"}))
    assert read_measured_scan(folder).measured_object == "brain"


def _labelled(names):
    return [SimpleNamespace(labels=dict(zip(("LIN", "ECO"), n, strict=True))) for n in names]


def _counters(names):
    lin, eco = np.array(names).T
    return {"kspace_encode_step_1": lin, "contrast": eco}


def test_labels_match_a_raw_file_in_another_order():
    played = [(0, 0), (0, 1), (1, 0), (1, 1)]
    stored = [(1, 1), (0, 0), (1, 0), (0, 1)]
    order, image, how = measured_scan._order(_labelled(played), _counters(stored))
    assert [stored[i] for i in order] == played
    assert image.tolist() == [0, 1, 0, 1] and how == "labels LIN, ECO"


@pytest.mark.parametrize("stored", [[(0, 0), (0, 2)], [(0, 0), (0, 0)]])
def test_labels_that_name_other_readouts_raise(stored):
    with pytest.raises(ValueError, match="do not name the same readouts"):
        measured_scan._order(_labelled([(0, 0), (0, 1)]), _counters(stored))


def test_without_labels_a_line_read_again_is_the_next_image():
    lines = [0, 1, 0, 1]
    events = [SimpleNamespace(labels={}, k=np.array([[-4, y, 0], [3, y, 0]])) for y in lines]
    order, image, how = measured_scan._order(events, {"scan_counter": np.array([3, 1, 2, 0])})
    assert image.tolist() == [0, 0, 1, 1]
    assert order.tolist() == [3, 1, 2, 0] and how == "play order"
