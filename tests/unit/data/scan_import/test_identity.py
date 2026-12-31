"""Numbers in place of names, and the key to them beside the output."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.data.scan_import.identity import KeyFile, key_of, numbered_subjects, numbered_volumes


def test_a_key_lies_beside_its_output_and_only_its_owner_reads_it(tmp_path):
    file = KeyFile(tmp_path / "out", "input")
    path = file.write({"scan-0001": {"source": "/a"}})
    assert path == tmp_path / "out_input_key.json" and path.stat().st_mode & 0o777 == 0o600
    file.write({"scan-0001": {"source": "/a"}})  # the same run again
    with pytest.raises(ValueError, match="names the sources of earlier outputs"):
        file.write({"scan-0001": {"source": "/b"}})
    with pytest.raises(ValueError, match="names the sources of earlier outputs"):
        file.require_new()
    assert "/b" not in path.read_text()


def test_subjects_are_numbered_by_folder_and_volumes_in_order():
    scans = [Path("/r/DOE/a"), Path("/r/ROE/b"), Path("/r/DOE/c")]
    owners, stems, key = numbered_subjects(scans)
    assert list(owners.values()) == ["sub-0001", "sub-0002", "sub-0001"]
    assert list(stems.values()) == ["sub-0001_01", "sub-0002_01", "sub-0001_02"]
    assert key["sub-0001"] == {
        "folder": "DOE", "scans": {"sub-0001_01": "/r/DOE/a", "sub-0001_02": "/r/DOE/c"},
    }  # fmt: skip
    names = numbered_volumes([(Path("/r/a"), "echo1"), (Path("/r/a"), "echo2")])
    assert list(names.values()) == ["scan-0001", "scan-0002"]
    assert key_of(names)["scan-0002"] == {"source": "/r/a", "volume": "echo2"}  # ty: ignore[invalid-argument-type]
