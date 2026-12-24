"""The console side of the dispatch snapshot: the submit CLI and the task-start report."""

from __future__ import annotations

from pathlib import Path

from spectramr.core import dispatch_snapshot as ds
from spectramr.tools import dispatch_snapshot_cli as cli
from tests.unit.core.test_dispatch_snapshot import _verify, array  # noqa: F401 - fixture


def test_the_cli_writes_the_record_or_exits_nonzero(array, tmp_path: Path) -> None:  # noqa: F811
    manifest, _arm, _head = array
    ds.snapshot_path(manifest).unlink()
    assert cli.main(["--manifest", str(manifest), "--repo-root", str(tmp_path)]) == 0
    assert ds.snapshot_path(manifest).is_file()
    manifest.write_text("arms/gone.yaml\n")
    assert cli.main(["--manifest", str(manifest), "--repo-root", str(tmp_path)]) == 1


def test_the_report_is_loud_for_anything_but_verified(array, capsys) -> None:  # noqa: F811
    manifest, arm, _head = array
    arm.write_text("changed\n")
    cli.report_snapshot(_verify(manifest, allow=True))
    assert "DRIFT ALLOWED" in capsys.readouterr().err


def test_a_verified_task_reports_one_stdout_line(array, capsys) -> None:  # noqa: F811
    manifest, _arm, head = array
    cli.report_snapshot(_verify(manifest))
    out = capsys.readouterr().out
    assert out.startswith("[SNAPSHOT] verified") and head in out
