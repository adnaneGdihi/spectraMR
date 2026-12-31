"""Which contrast of a file is which input of the arm."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from spectramr.data.session_file import ContrastScan, SessionFile, write_session_file
from spectramr.data.session_slots import (
    FileSettings,
    acquisition_row,
    session_slots,
    settled,
    vector_row,
    vector_values,
)
from tests.unit.data._session_files import NAMES, STATED, record, scan, tiny_arm


def _file(tmp_path, contrasts) -> SessionFile:
    return SessionFile(write_session_file(tmp_path / "a.h5", record(contrasts=contrasts)))


def test_contrasts_are_matched_by_name_or_protocol_in_the_order_of_the_arm(tmp_path) -> None:
    slots = session_slots(tiny_arm().data)
    file = _file(tmp_path, {"axial T2": scan(protocol="t2w"), "t1w": scan()})
    matched = slots.match(file)
    assert [(s.protocol, n) for s, n in matched] == [
        ("t1w", "t1w"), ("pdw", None), ("t2w", "axial T2"), ("dwi_b1000", None),
    ]  # fmt: skip
    assert tuple(s.protocol for s, _ in matched) == NAMES


@pytest.mark.parametrize(
    ("contrasts", "reason"),
    [
        ({"t1w": scan(), "swi": scan()}, "are not all inputs of the arm"),
        ({"t1w": scan(), "again": scan(protocol="t1w")}, "are both"),
    ],
)
def test_a_contrast_the_arm_does_not_have_or_has_once_raises(tmp_path, contrasts, reason) -> None:
    with pytest.raises(ValueError, match=reason):
        session_slots(tiny_arm().data).match(_file(tmp_path, contrasts))


def test_a_setting_comes_from_the_file_then_the_arm_and_else_raises(tmp_path) -> None:
    folder = {"folder": "x", "contrasts": [{"contrast": "T1", "protocol": "t1w", "flip_deg": 70}]}
    arm = tiny_arm(mixed={"real_share": 0.5, "session_files": folder})
    stated = {k: v for k, v in STATED.items() if k not in ("FA_deg", "b_s_per_mm2")}
    file = _file(tmp_path, {"T1": dataclasses.replace(scan(), stated=stated)})
    slot, name = session_slots(arm.data).match(file)[0]
    values, sources = settled(file, slot, name)
    assert values["FA_deg"] == 70 and sources["FA_deg"] == "declared"
    assert sources["TR_ms"] == "session file"
    plain = session_slots(tiny_arm().data).of["brain"][0]
    with pytest.raises(ValueError, match="FA_deg"):
        settled(file, plain, name)


def test_the_settings_of_a_contrast_that_was_not_scanned(tmp_path) -> None:
    slots = session_slots(tiny_arm().data)
    file = _file(tmp_path, {"t1w": scan(), "t2w": ContrastScan({"TR_ms": 3000.0})})
    rows = dict(zip(NAMES, slots.match(file), strict=True))
    assert acquisition_row(file, *rows["pdw"])["TR_ms"] == 4000  # the arm's own protocol
    with pytest.raises(ValueError, match="which was not scanned, are unknown"):
        acquisition_row(file, *rows["t2w"])


def test_the_vector_goes_both_ways() -> None:
    row = torch.tensor(vector_row(STATED), dtype=torch.float64)
    assert row.shape == (12,)
    back = vector_values(row)
    for key in ("TR_ms", "TE_ms", "FA_deg", "voxel_mm", "field_t", "echo_train"):
        assert back[key] == pytest.approx(STATED[key])


def test_an_arm_without_sessions_is_refused() -> None:
    from spectramr.config.schemas.data import DataConfigSchema

    with pytest.raises(ValueError, match="read by an arm trained on sessions"):
        session_slots(DataConfigSchema())


def test_the_settings_of_a_file_follow_the_order_of_the_arm(tmp_path) -> None:
    file = _file(tmp_path, {n: scan(noise_sd=0.1 * (i + 1)) for i, n in enumerate(reversed(NAMES))})
    held = FileSettings.of(file, session_slots(tiny_arm().data).match(file))
    assert held.noise == pytest.approx([0.1 * (len(NAMES) - i) for i in range(len(NAMES))])
    assert held.vectors.shape == (len(NAMES), 12) and not held.vectors[:, 10].any()
