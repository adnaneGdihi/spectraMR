"""``read_pt_dict`` equals ``torch.load(mmap=True)`` and refuses what it cannot map."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.readers.pt_dict import read_pt_dict


def test_the_payload_equals_torch_mmap_load(tmp_path) -> None:
    payload = {
        "maps": torch.randn(3, 2, 4, 4, dtype=torch.complex64),
        "lambda_1": torch.rand(3, 4, 4),
        "meta": {"recipe": "all_reps_mean", "acs_size": 24},
    }
    torch.save(payload, tmp_path / "m.pt")
    want = torch.load(tmp_path / "m.pt", weights_only=True, mmap=True)
    got = read_pt_dict(tmp_path / "m.pt")
    assert list(got) == list(want) and got["meta"] == want["meta"]
    for key in ("maps", "lambda_1"):
        assert got[key].dtype == want[key].dtype and torch.equal(got[key], want[key])


def test_a_missing_file_is_file_not_found(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        read_pt_dict(tmp_path / "absent.pt")


def test_a_copied_read_equals_the_mapped_one(tmp_path) -> None:
    torch.save({"a": torch.arange(6.0).reshape(2, 3), "n": 3}, tmp_path / "c.pt")
    mapped, copied = read_pt_dict(tmp_path / "c.pt"), read_pt_dict(tmp_path / "c.pt", mmap=False)
    assert copied["n"] == 3 and torch.equal(copied["a"], mapped["a"])


def test_one_tensor_and_one_entry_are_read_without_the_whole_payload(tmp_path) -> None:
    from spectramr.data.readers.pt_dict import (
        map_pt_tensor,
        pt_tensor_names,
        read_pt_entry,
        read_pt_tensor,
    )

    payload = {"maps": torch.randn(2, 3, dtype=torch.complex64),
               "h": torch.tensor([1.5, -2.0], dtype=torch.bfloat16), "meta": {"v": 2}}  # fmt: skip
    torch.save(payload, tmp_path / "d.pt")
    torch.save(torch.arange(4.0), tmp_path / "r.pt")
    assert pt_tensor_names(tmp_path / "d.pt") == ["maps", "h"]
    assert torch.equal(map_pt_tensor(tmp_path / "d.pt", "maps"), payload["maps"])
    assert torch.equal(map_pt_tensor(tmp_path / "d.pt", "h"), payload["h"])
    assert read_pt_entry(tmp_path / "d.pt", "meta") == {"v": 2}
    assert torch.equal(read_pt_tensor(tmp_path / "r.pt", ("maps",)), torch.arange(4.0))
    copied = read_pt_tensor(tmp_path / "d.pt", ("zz", "maps"))
    copied.zero_()  # a copy, not the read-only mapping
    with pytest.raises(KeyError, match="no root tensor and none of"):
        read_pt_tensor(tmp_path / "d.pt", ("zz",))
    with pytest.raises(ValueError, match="holds a tensor"):
        read_pt_entry(tmp_path / "d.pt", "maps")
