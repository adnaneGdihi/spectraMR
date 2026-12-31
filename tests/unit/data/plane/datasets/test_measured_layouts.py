"""Published maps as twin patients: the files each layout reads, their axes and units, one person in
one set whichever scanner measured them, and the files it refuses. The volumes are synthetic."""

from typing import Any, cast

import nibabel as nib
import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io.tumour_growth", reason="needs a spectramr_io with the twins")

from pydantic import ValidationError

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_measured import MEASURED_LAYOUTS
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.scanner_twin_route import scanner_twin_datasets
from spectramr.data.plane.datasets import _measured_layouts as layouts
from spectramr.data.plane.datasets._measured_patients import MeasuredPatients
from spectramr.data.plane.datasets._twin_generators import Generators

TAGS = {"3T_SiteA": "3T", "1_5T_SiteA": "1p5T", "1_5T_SiteB": "1p5Tcam", "1_5T_SiteWB": "1p5TcamWB"}
PEOPLE = {
    "cambridge_mrf": {"train": ["Sub1"], "probe": ["Sub2"], "heldout": ["Sub3"]},
    "zenodo_8234101": {"train": ["sub_01"], "probe": ["sub_02"], "heldout": ["sub_03"]},
}


def _head(shape, mm, to_ms):
    """A head of 70 mm radius with CSF towards its right and a dense patch towards its front."""
    n = shape[0]
    c = (np.arange(n) - (n - 1) / 2) * mm
    right, front = np.meshgrid(c, c, indexing="ij")
    head = np.hypot(right, front) < 70
    t1 = np.where(right > 40, 3000.0, 800.0) * head / to_ms
    m0 = head * 1.0
    m0[(abs(right) < 8) & (abs(front - 40) < 8)] = 3.0
    planes = {"T1": t1, "T2": head * 70.0 / to_ms, "M0": m0}
    return {k: np.repeat(v[..., None], shape[2], -1).astype(np.float32) for k, v in planes.items()}


@pytest.fixture
def cambridge(tmp_path):
    maps = _head((128, 128, 4), 2.0, 1e3)
    for i, (scanner, tag) in enumerate(TAGS.items()):
        folder = tmp_path / f"maps{scanner}" / f"maps{scanner}"
        folder.mkdir(parents=True)
        for person in ("Sub1", "Sub2", "Sub3"):
            for name, volume in maps.items():
                scale = 1 + 0.1 * (i - 1) if name == "T2" else 1
                image = nib.Nifti1Image(volume * scale, np.diag([2.0, 2, 2, 1]))
                nib.save(image, folder / f"{person}_rep1_{tag}_P0{name}.nii")
    return tmp_path


@pytest.fixture
def zenodo(tmp_path):
    maps = _head((300, 300, 144), 1.0, 1.0)
    for person in ("sub_01", "sub_02", "sub_03"):
        visit = f"{person}_scanner_1"
        folder = tmp_path / person / visit / f"{visit}_acq_1" / "Unprocessed_NIFTI"
        folder.mkdir(parents=True)
        for name, volume in maps.items():
            image = nib.Nifti1Image(volume[::-1, ::-1], None)  # left, posterior, superior
            image.header.set_zooms((1.0, 1.0, 1.0))
            nib.save(image, folder / f"MRF_{name}.nii.gz")
    return tmp_path


def _config(root, layout="cambridge_mrf", scanners=("1_5T_SiteA",), field_t=1.5, **measured: Any):
    return ScannerTwinConfigSchema(
        matrix=64, fov_mm={"brain": 224.0}, field_t=field_t, patients=["brain/measured"],
        protocols={"t1w": {"tr_ms": 500, "te_ms": 15}}, protocol_of={"brain": ["t1w"]},
        measured={
            "layout": layout, "root": str(root), "scanners": list(scanners), "repeat": 1,
            "field_t": field_t, "slices": (0, 2), **PEOPLE[layout], **measured,
        },
        train_patients=24, probe_patients=4, heldout_patients=4, epoch_items=4,
    )  # fmt: skip


def _patients(config):
    return MeasuredPatients(config, Generators(config))


def _path(root, person="Sub1", scanner="1_5T_SiteA", name="T1"):
    return root / f"maps{scanner}/maps{scanner}/{person}_rep1_{TAGS[scanner]}_P0{name}.nii"


def test_every_layout_of_the_schema_has_its_reader():
    assert set(layouts.READERS) == set(MEASURED_LAYOUTS)
    with pytest.raises(ValueError, match="no row in MEASURED_LAYOUTS"):
        layouts.register_layout("nowhere")(layouts.MeasuredLayout)


@pytest.mark.parametrize("layout", list(PEOPLE))
def test_a_layout_keeps_units_and_puts_front_up_and_right_right(layout, request):
    if layout == "cambridge_mrf":
        config = _config(request.getfixturevalue("cambridge"))
    else:
        config = _config(request.getfixturevalue("zenodo"), layout, ["scanner_1"], 3.0)
    maps = _patients(config).render(None, 3, config.measured.train[0])
    assert float(maps.t1_ms[64, 64]) == pytest.approx(800, rel=1e-3)
    assert float(maps.t2_ms[64, 64]) == pytest.approx(70, rel=1e-3)
    csf = (maps.labels == maps.label_names.index("csf")).nonzero().float().mean(0)
    assert csf[1] > 64 + 40 / 1.75 and csf[0] == pytest.approx(63.5, abs=1)
    front = (maps.pd > 0.9).nonzero().float().mean(0)
    assert front[0] == pytest.approx(63.5 - 40 / 1.75, abs=1.5)


def test_a_person_stays_in_one_set_on_every_scanner(cambridge):
    scanners = ["1_5T_SiteA", "1_5T_SiteB", "1_5T_SiteWB"]
    config = _config(cambridge, scanners=scanners)
    base = DataConfigSchema(
        dataset_type="scanner_twin",
        domain={"output": "kspace"},
        processing={"enable_kspace_normalization": False, "enable_image_normalization": False},
    )
    data = base.model_copy(update={"scanner_twin": config})
    train, probe = scanner_twin_datasets(data, SeedPlan(master=7))
    rows = train.split_records()
    assert {r["subject_id"] for r in rows} == {"Sub1"}
    assert {r["subject_id"] for r in probe.split_records()} == {"Sub2"}
    assert {r["measured_scan"] for r in rows} == set(scanners)
    patients = _patients(config)
    for seed in range(6):  # the maps rendered are those of the scan that is stamped
        scan = patients.scan_of("Sub1", seed)
        t2 = 70 * (1 + 0.1 * scanners.index(scan))
        assert float(patients.render(None, seed, "Sub1").t2_ms[64, 64]) == pytest.approx(t2, 1e-3)


def test_a_scan_numbered_as_another_person_is_read_as_its_own(cambridge):
    layout = _patients(_config(cambridge, scanners=["1_5T_SiteB"])).layout
    names = {who: layout.pattern(who, "1_5T_SiteB", "T1") for who in ("Sub5", "Sub8", "Sub6")}
    assert ["Sub8_rep1" in names["Sub5"], "Sub5_rep1" in names["Sub8"]] == [True, True]
    assert "Sub6_rep1" in names["Sub6"]
    assert "Sub5_rep1" in layout.pattern("Sub5", "1_5T_SiteA", "T1")


def test_the_choice_of_scanner_leaves_the_slice_draw_alone(cambridge):
    one, many = (_config(cambridge, scanners=s) for s in (["1_5T_SiteA"], list(TAGS)[1:]))
    seed = next(s for s in range(50) if _patients(many).scan_of("Sub1", s) == "1_5T_SiteA")
    a, b = (_patients(c).render(None, seed, "Sub1") for c in (one, many))
    assert torch.equal(a.t1_ms, b.t1_ms)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"adc": True}, "no diffusion scan"),
        ({"scanners": ["3T_SiteB"]}, "byte for byte"),
        ({"scanners": ["3T_SiteA"]}, "measured at 3 T"),
        ({"scanners": ["7T"]}, "has no '7T'"),
        ({"train": ["Sub1_rep2"]}, "has no people"),
        ({"probe": ["Sub1"]}, "more than one patient set"),
        ({"repeat": 3}, "is not one of"),
        ({"repeat": None}, "needs"),
        ({"pattern": "{volunteer}{map}"}, "not both"),
        ({"layout": "elsewhere"}, "is not one of"),
        ({"layout": None, "pattern": "{volunteer}{map}"}, "is read with a layout"),
    ],
)
def test_a_layout_refuses_what_it_cannot_read(cambridge, change, match):
    raw = _config(cambridge).model_dump()
    with pytest.raises(ValidationError, match=match):
        ScannerTwinConfigSchema.model_validate(raw | {"measured": raw["measured"] | change})


def test_the_adc_of_zenodo_is_refused_by_name(tmp_path):
    with pytest.raises(ValidationError, match="another grid"):
        _config(tmp_path, "zenodo_8234101", ["scanner_1"], 3.0, adc=True)


def test_a_missing_file_is_named_before_anything_is_scanned(cambridge):
    _path(cambridge, "Sub3", name="M0").unlink()
    with pytest.raises(FileNotFoundError, match="Sub3_rep1_1p5T_"):
        _patients(_config(cambridge))


def _cut(path, image):
    path.write_bytes(path.read_bytes()[:5000])


def _garbage(path, image):
    path.write_bytes(b"not an image" * 50)


def _save(change):
    def write(path, image: nib.Nifti1Image):
        data, affine = change(np.asarray(image.dataobj).copy(), image.affine.copy())
        nib.save(nib.Nifti1Image(data.astype(np.float32), affine), path)

    return write


def _nan(data, affine):
    data[3, 3, 1] = np.nan
    return data, affine


@pytest.mark.parametrize(
    ("damage", "match"),
    [
        (_cut, "cannot be read"),
        (_garbage, "cannot be read"),
        (_save(_nan), "NaN"),
        (_save(lambda d, a: (d * 0, a)), "nothing at all"),
        (_save(lambda d, a: (d * 1e3, a)), "not in the unit stated"),
        (_save(lambda d, a: (d, a @ np.diag([-1, 1, 1, 1]))), "not laid out as"),
        (_save(lambda d, a: (d, a @ np.diag([1.5, 1, 1, 1]))), "not laid out as"),
        (_save(lambda d, a: (d[:100], a)), "not laid out as"),
        (_save(lambda d, a: (d[..., :2], a)), "has 2 slices"),
    ],
)
def test_a_damaged_or_different_file_raises_with_its_name(cambridge, damage, match):
    path = _path(cambridge)
    damage(path, cast(nib.Nifti1Image, nib.load(path)))
    with pytest.raises(ValueError, match=match) as raised:
        _patients(_config(cambridge)).render(None, 3, "Sub1")
    assert path.name in str(raised.value)


def test_a_file_that_states_axes_where_the_layout_states_them_is_refused(zenodo):
    path = next(zenodo.glob("sub_01/**/MRF_T1.nii.gz"))
    image = cast(nib.Nifti1Image, nib.load(path))
    image.set_sform(np.diag([1.0, 1, 1, 1]), 1)
    nib.save(nib.Nifti1Image(np.asarray(image.dataobj), image.affine, image.header), path)
    with pytest.raises(ValueError, match="orientation stated"):
        _patients(_config(zenodo, "zenodo_8234101", ["scanner_1"], 3.0)).render(None, 3, "sub_01")


def test_noise_beside_the_head_is_dropped_by_a_layout(cambridge):
    for name, value in (("T1", 0.9), ("T2", 0.07), ("M0", 1.0)):
        path = _path(cambridge, name=name)
        data = np.asarray(cast(nib.Nifti1Image, nib.load(path)).dataobj).copy()
        data[12:17, 12:17] = value
        nib.save(nib.Nifti1Image(data, np.diag([2.0, 2, 2, 1])), path)
    maps = _patients(_config(cambridge)).render(None, 3, "Sub1")
    assert maps.pd[:, :20].max() == 0 and maps.pd.max() > 0


def test_provenance_states_the_files(cambridge):
    record = _patients(_config(cambridge)).layout.record()
    assert record["layout"] == "cambridge_mrf" and record["stored_unit"] == "s"
    assert record["scanners"] == ["1_5T_SiteA"] and "2 mm" in record["reader"]
