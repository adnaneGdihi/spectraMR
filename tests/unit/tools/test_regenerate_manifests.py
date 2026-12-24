"""``tools/manifest/regenerate_manifests.py`` drives the crate's scan and writes what it reads."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from spectramr.data.index.manifest_v1 import read_v1

pytestmark = pytest.mark.unit

TOOL = Path(__file__).resolve().parents[3] / "tools" / "manifest" / "regenerate_manifests.py"


def _tool():
    spec = importlib.util.spec_from_file_location("regenerate_manifests", TOOL)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tree(root: Path) -> Path:
    for s in ("sub-01", "sub-02"):
        (root / s).mkdir(parents=True)
        np.save(root / s / f"{s}_T1w_0.npy", np.zeros((2, 2), np.float32))
    return root


def test_one_profile_is_written_where_the_loader_reads_it(tmp_path: Path) -> None:
    out = tmp_path / "manifests"
    rc = _tool().main(
        ["--profile", "npy_slices", "--root", str(_tree(tmp_path / "d")), "--out", str(out)]
    )
    assert rc == 0
    assert len(read_v1(out / "npy_slices.json", knob="test").records) == 2


def test_a_profile_without_a_root_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="--root"):
        _tool().main(["--profile", "npy_slices", "--out", str(tmp_path)])


def test_build_all_reports_every_dataset_with_its_reason(tmp_path: Path) -> None:
    out = tmp_path / "manifests"
    assert _tool().main(["--databases", str(tmp_path / "empty"), "--out", str(out)]) == 0
    rows = json.loads((out / "_report.json").read_text())
    assert rows and all(r["status"] == "written" or r["reason"] for r in rows)


def _m4raw(root: Path) -> Path:
    """Session ``...01`` has three T1 repetitions and two T2; ``...02`` has one FLAIR."""
    split = root / "multicoil_train" / "multicoil_train"
    split.mkdir(parents=True)
    for excluded in ("gre_data", "motion"):  # the profile's exclude_dirs must exist
        (root / excluded).mkdir()
    names = ["T101", "T102", "T103", "T201", "T202"]
    for n in names:
        (split / f"2022061001_{n}.h5").write_bytes(b"")
    (split / "2022061002_FLAIR01.h5").write_bytes(b"")
    return root


M4 = "m4raw_data_slicechunked"


def test_min_reps_keeps_only_groups_with_that_many_repetitions(tmp_path: Path) -> None:
    out = tmp_path / "manifests"
    root = str(_m4raw(tmp_path / "d"))
    rc = _tool().main(["--profile", M4, "--root", root, "--out", str(out), "--min-reps", "3"])
    assert rc == 0
    assert not (out / f"{M4}.json").exists()
    records = read_v1(out / f"{M4}_nex3.json", knob="test").records
    kept = sorted((r["subject_id"], r["contrast"], r["repetition"]) for r in records)
    assert kept == [("2022061001", "T1", rep) for rep in ("01", "02", "03")]


def test_min_reps_stamps_the_filter_into_the_manifest_it_produced(tmp_path: Path) -> None:
    out = tmp_path / "manifests"
    root = _m4raw(tmp_path / "d")
    _tool().main(["--profile", M4, "--root", str(root), "--out", str(out), "--min-reps", "2"])
    assert not list(out.glob("*.filter.json"))
    import spectramr_io

    written = spectramr_io.manifest_read(str(out / f"{M4}_nex2.json"), with_records=False)
    stamp = written["generated"]["filter"]
    assert written["generated"]["builder"] == "from_files"
    assert (stamp["name"], stamp["min_reps"]) == ("min_reps", 2)
    assert (stamp["records_scanned"], stamp["records_kept"]) == (6, 5)
    assert stamp["groups_dropped"] == ["multicoil_train/multicoil_train/2022061002/FLAIR"]


def test_the_filter_stamp_reaches_the_loaders_provenance(tmp_path: Path) -> None:
    from spectramr.data.index.manifest_v1 import WHOLE, load_v1

    out = tmp_path / "manifests"
    root = _m4raw(tmp_path / "d")
    _tool().main(["--profile", M4, "--root", str(root), "--out", str(out), "--min-reps", "2"])
    index = load_v1(out / f"{M4}_nex2.json", knob="k", strategy=WHOLE, seed=0, naming="m4raw")
    assert index.provenance["generated_filter"]["min_reps"] == 2


def test_a_filter_the_crate_does_not_accept_is_refused_and_nothing_is_written(
    tmp_path: Path, monkeypatch
) -> None:
    """Planted: a stamp with a key outside the crate's ``generated.filter`` schema."""
    tool = _tool()
    real = tool.extension_for

    def with_bad_key(*a, **k):
        io = real(*a, **k)

        class Planted:
            def __getattr__(self, name):
                return getattr(io, name)

            def manifest_from_files(self, *args, filter, **kw):
                return io.manifest_from_files(*args, filter={**filter, "profile": M4}, **kw)

        return Planted()

    monkeypatch.setattr(tool, "extension_for", with_bad_key)
    out = tmp_path / "manifests"
    root = str(_m4raw(tmp_path / "d"))
    with pytest.raises(ValueError, match="profile"):
        tool.main(["--profile", M4, "--root", root, "--out", str(out), "--min-reps", "2"])
    assert not (out / f"{M4}_nex2.json").exists()


@pytest.mark.parametrize("n", ["1", "0", "-3"])
def test_min_reps_below_two_is_refused(tmp_path: Path, n: str) -> None:
    root = str(_m4raw(tmp_path / "d"))
    with pytest.raises(SystemExit, match="at least 2"):
        _tool().main(["--profile", M4, "--root", root, "--out", str(tmp_path), "--min-reps", n])


def test_min_reps_that_is_not_an_integer_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _tool().main(["--profile", M4, "--root", str(tmp_path), "--min-reps", "three"])


def test_min_reps_without_a_profile_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="--min-reps needs --profile"):
        _tool().main(["--databases", str(tmp_path), "--min-reps", "3"])


def test_min_reps_on_a_profile_without_repetitions_is_refused(tmp_path: Path) -> None:
    argv = ["--profile", "npy_slices", "--root", str(_tree(tmp_path / "d")), "--min-reps", "2"]
    with pytest.raises(SystemExit, match="without a repetition"):
        _tool().main([*argv, "--out", str(tmp_path / "m")])


def test_min_reps_that_no_group_reaches_is_refused(tmp_path: Path) -> None:
    out = tmp_path / "manifests"
    root = str(_m4raw(tmp_path / "d"))
    with pytest.raises(SystemExit, match=r"no NEX group .* \(largest: 3\)"):
        _tool().main(["--profile", M4, "--root", root, "--out", str(out), "--min-reps", "4"])
    assert not list(out.glob("*_nex4*"))


def test_a_build_without_the_manifest_builders_is_named(tmp_path: Path, monkeypatch) -> None:
    import types

    import spectramr.core.native_extension as native

    monkeypatch.setattr(native, "spectramr_io", types.SimpleNamespace(manifest_build=None))
    with pytest.raises(ImportError, match=r"manifest regeneration.*lacks \['manifest_build_all'\]"):
        _tool().main(["--databases", str(tmp_path), "--out", str(tmp_path / "m")])


def test_min_reps_without_the_list_builder_is_named(tmp_path: Path, monkeypatch) -> None:
    import types

    import spectramr.core.native_extension as native

    fake = types.SimpleNamespace(manifest_build=None, manifest_build_all=None)
    monkeypatch.setattr(native, "spectramr_io", fake)
    with pytest.raises(ImportError, match=r"lacks \['manifest_from_files'\]"):
        _tool().main(["--profile", M4, "--root", str(tmp_path), "--min-reps", "3"])
