"""``spectramr import-scans``: scans to a store, a manifest, and the items an arm trains on."""

from __future__ import annotations

import json

import numpy as np
import pytest
from spectramr_io.testing import dicom

from spectramr.cli.app import main
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders import dataset_instantiator as di
from spectramr.data.index.manifest_v1 import read_v1
from tests.unit.data.plane_spec._settings import make_settings
from tests.unit.data.scan_import import _scans as scans


def _items(manifest, dataset_type):
    settings = make_settings(data__dataset_type=dataset_type)
    records = read_v1(manifest, knob="data.source.index_path").records
    train, _ = di.DatasetInstantiator.create_datasets(
        settings.data, records, records, None, None, seed_plan=SeedPlan(master=0)
    )
    return train, records


def test_raw_scans_of_two_people_become_a_kspace_training_set(tmp_path, capsys):
    k = scans.kspace()
    for person in ("p1", "p2"):
        (tmp_path / person).mkdir()
        scans.write_bruker(tmp_path / person, k)
    out = tmp_path / "store"
    people = [str(tmp_path / p) for p in ("p1", "p2")]
    code = main(
        ["import-scans", *people, "-o", str(out), "--contrast", "T1", "--readout-axis", "last"]
    )
    assert code in (0, None)
    assert f"data.source.index_path: {out / 'manifest.json'}" in capsys.readouterr().out
    train, records = _items(out / "manifest.json", "kspace")
    assert sorted(r["subject_id"] for r in records) == ["p1", "p2"]
    served = train[0]["kspace"].data
    assert served.is_complex() and served.shape == (scans.COILS, scans.NY, scans.NX, scans.SLICES)
    np.testing.assert_allclose(served.permute(3, 0, 1, 2).numpy(), k, rtol=1e-4, atol=0.05)


def test_two_scans_of_one_person_stay_one_subject_and_keep_their_order(tmp_path):
    given = [scans.write_image(tmp_path / f"{n}", n) for n in (3, 1, 2, 0, 4, 5)]
    out = tmp_path / "store"
    main(["import-scans", *map(str, given), "--output", str(out)])
    train, records = _items(out / "manifest.json", "nifti")
    # The folder of every 2dseq is named "1", so all of them are one subject.
    assert {r["subject_id"] for r in records} == {"1"} and len(train) == 6
    assert train[0]["input"].data.shape == (1, 5, 6, 3)
    listed = [out / r["path"] for r in json.loads((out / "manifest.json").read_text())["records"]]
    said = [json.loads(p.with_name(p.name.replace(".nii.gz", ".json")).read_text()) for p in listed]
    assert [s["source"] for s in said] == [str(p) for p in given]


def test_images_are_converted_side_by_side_and_raw_scans_one_by_one(tmp_path, monkeypatch):
    from spectramr.data.scan_import.convert import ImportOptions
    from spectramr.pipelines import import_scans as module

    threads, real = [], module.ThreadPoolExecutor
    monkeypatch.setattr(module, "ThreadPoolExecutor", lambda n: threads.append(n) or real(n))
    options = ImportOptions(readout_axis="last")
    images = [scans.write_image(tmp_path / "p1" / f"{n}", n) for n in range(5)]
    one = module.import_scans(images, tmp_path / "o", options)
    monkeypatch.setattr(module, "IMAGES_AT_ONCE", 1)
    two = module.import_scans(images, tmp_path / "p", options)
    assert [p.name for p in one.files] == [p.name for p in two.files]
    (tmp_path / "raw").mkdir()
    raw = scans.write_bruker(tmp_path / "raw", scans.kspace())
    module.import_scans([raw], tmp_path / "q", options, contrast="T1")
    assert threads == [4, 1, 1]


def test_dicom_is_refused_before_anything_is_written(tmp_path):
    from spectramr.data.scan_import.convert import ImportOptions
    from spectramr.pipelines.import_scans import import_scans

    series = dicom.write_series(tmp_path / "a", n=2, shape=(4, 4))
    beside = scans.write_image(tmp_path / "s" / "b", 0)
    with pytest.raises(ValueError, match=r"manifest_build.*dataset_type: dicom"):
        import_scans([beside, series], tmp_path / "o", ImportOptions())
    assert not (tmp_path / "o").exists()


def test_what_cannot_make_one_training_set_is_refused(tmp_path):
    from spectramr.data.scan_import.convert import ImportOptions
    from spectramr.pipelines.import_scans import import_scans

    options, out = ImportOptions(readout_axis="last"), tmp_path / "o"
    raw = scans.write_bruker(tmp_path, scans.kspace())
    series = scans.write_image(tmp_path / "s", 0)
    (tmp_path / "x.txt").write_text("x")
    with pytest.raises(ValueError, match="needs --contrast"):
        import_scans([raw], out, options)
    with pytest.raises(ValueError, match="imported apart"):
        import_scans([raw, series], out, options, contrast="T1")
    with pytest.raises(ValueError, match="no scan at"):
        import_scans([tmp_path / "x.txt"], out, options)
    import_scans([series], out, options)
    with pytest.raises(ValueError, match="import into a new folder"):
        import_scans([series], out, options)
