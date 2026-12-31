"""The command line that lists the scans of an external dataset."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[3] / "scripts" / "data" / "scanner_twin"
SPEC = importlib.util.spec_from_file_location(
    "list_external_scans", FOLDER / "list_external_scans.py"
)
assert SPEC is not None and SPEC.loader is not None
script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(script)


def test_the_scan_list_has_a_person_per_row(tmp_path, capsys):
    for person in ("00", "01"):
        path = tmp_path / "db" / f"participant{person}" / "adc_64mT.hdf5"
        path.parent.mkdir(parents=True)
        path.touch()
    out = script.main(
        ["--dataset", "nist_diffusion_64mt", "--kind", "image_64mt", "--root", str(tmp_path),
         "--out", str(tmp_path / "scans.json")]
    )  # fmt: skip
    rows = json.loads(out.read_text())
    assert [(r["person"], r["contrast"]) for r in rows] == [("00", "adc"), ("01", "adc")]
    assert "2 scans of 2 people" in capsys.readouterr().out
