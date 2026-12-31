"""Measured volunteers as twin patients: file matching, geometry, growth and set membership."""

import json
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io.tumour_growth", reason="needs a spectramr_io with the twins")

from pydantic import ValidationError

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.schemas.data.scanner_twin import (
    MeasuredPatientsSchema,
    ScannerTwinConfigSchema,
)
from spectramr.config.schemas.data.scanner_twin_generators import FisherKppGenerator
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.scanner_twin_route import scanner_twin_datasets
from spectramr.data.encodings import read_nifti, write_nifti
from spectramr.data.plane.datasets._measured_patients import MeasuredPatients
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._twin_generators import Generators
from spectramr.infrastructure.physics.signal_models.spin_echo_maps import spin_echo_signal

PEOPLE: dict[str, Any] = {"train": ["A"], "probe": ["B"], "heldout": ["C"]}


@pytest.fixture
def twin(tmp_path):
    """Three volunteers: a white disc of 70 mm radius, CSF towards +x, one bright cell at +y."""
    x, y = np.meshgrid(*(np.arange(64) * 4.0 - 126.0,) * 2, indexing="ij")
    head = np.hypot(x, y) < 70
    t1 = np.where(x > 40, 3.0, 0.8) * head
    m0 = head * 1.0
    m0[(np.abs(x) < 8) & (np.abs(y - 40) < 8)] = 3.0
    for name in "ABC":
        for key, plane in (("T1", t1), ("T2", head * 0.07), ("M0", m0)):
            volume = torch.tensor(np.repeat(plane[None, ..., None], 3, -1), dtype=torch.float32)
            write_nifti(volume, np.diag([4.0, 4.0, 4.0, 1.0]), tmp_path / f"{name}_{key}.nii")

    def build(item="scan", **measured):
        return ScannerTwinConfigSchema(
            item=item,
            matrix=64,
            fov_mm={"brain": 224.0},
            patients=["brain/measured", "brain/measured/tumour"],
            protocols={"t1w": {"tr_ms": 500, "te_ms": 15}},
            protocol_of={"brain": ["t1w"]},
            measured={
                "pattern": str(tmp_path / "{volunteer}_{map}.nii"),
                "field_t": 3.0,
                "slices": (0, 2),
                **PEOPLE,
                **measured,
            },
            train_patients=2,
            probe_patients=2,
            heldout_patients=1,
            epoch_items=4,
        )

    return build


def _measured(config):
    return MeasuredPatients(config, Generators(config))


def _tumour(config, name, **options):
    generators = {"brain/measured/tumour": {"name": name, **options}}
    return ScannerTwinConfigSchema(**config | {"generators": generators})


def test_maps_keep_units_place_and_orientation(twin):
    maps = _measured(twin()).render(None, 3, "A")
    assert maps.t1_ms.shape == (128, 128) and maps.lesion.sum() == 0
    centre = maps.t1_ms[64, 64], maps.t2_ms[64, 64]
    assert centre == (pytest.approx(800, rel=1e-3), pytest.approx(70, rel=1e-3))
    csf = (maps.labels == maps.label_names.index("csf")).nonzero().float().mean(0)
    # CSF at +50 mm in x is to the right of the centre; +y is up, so at a smaller row.
    assert csf[1] > 64 + 40 / 1.75 and csf[0] == pytest.approx(63.5, abs=1)
    bright = (maps.pd > 0.9).nonzero().float().mean(0)
    assert bright[0] == pytest.approx(63.5 - 40 / 1.75, abs=1.5)


def test_a_tumour_is_repeatable_visible_and_only_changes_its_own_tissue(twin):
    patients = _measured(twin())
    healthy, first, again = (patients.render(s, 3, "A") for s in (None, "tumour", "tumour"))
    assert torch.equal(first.t2_ms, again.t2_ms) and first.lesion.sum() > 0
    inside = first.lesion > 0
    assert (first.t2_ms[inside] > healthy.t2_ms[inside]).all()
    csf = healthy.labels == healthy.label_names.index("csf")
    assert torch.equal(first.t2_ms[csf], healthy.t2_ms[csf])


def test_the_route_serves_each_volunteer_in_one_set_and_refuses_a_shared_one(twin, monkeypatch):
    def data(config):
        base = DataConfigSchema(
            dataset_type="scanner_twin",
            domain={"output": "kspace"},
            processing={"enable_kspace_normalization": False, "enable_image_normalization": False},
        )
        return base.model_copy(update={"scanner_twin": config})

    train, probe = scanner_twin_datasets(data(twin()), SeedPlan(master=7))
    assert {r["subject_id"] for r in train.split_records()} == {"A"}
    assert {r["subject_id"] for r in probe.split_records()} == {"B"}
    assert probe[1]["lesion_mask"].sum() > 0
    monkeypatch.setattr(type(probe), "volunteer", lambda self, name, index: "A")
    with pytest.raises(ValueError, match="share 1 identities"):
        scanner_twin_datasets(data(twin()), SeedPlan(master=7))


def test_a_session_holds_every_contrast_on_one_scale_with_its_maps(twin):
    protocols = {
        "t1w": {"tr_ms": 500, "te_ms": 15},
        "pdw": {"tr_ms": 4000, "te_ms": 15},
        "b0": {"tr_ms": 4000, "te_ms": 90},
        "b1000": {"tr_ms": 4000, "te_ms": 90, "b_value": 1000},
    }
    config = twin().model_dump() | {
        "protocols": protocols, "protocol_of": {"brain": list(protocols)}, "item": "session",
    }  # fmt: skip
    config.pop("held_out_as_validation", None)
    config = ScannerTwinConfigSchema(**config)
    session = TwinScanner(config).build(
        "session",
        patient_class="brain/measured/tumour", preset="nominal", patient_seed=3, item_seed=5,
        coil_seed=1, volunteer="A",
    )  # fmt: skip
    assert session["input"].shape == session["target"].shape == (4, 64, 64)
    assert session["contrast_kspace"].shape == (4, config.n_coils, 64, 64)
    masks = session["contrast_mask"]
    assert not torch.equal(masks[0], masks[1])  # each contrast has its own lines
    table = [
        (row["TR_ms"], row["TE_ms"], row["b_s_per_mm2"]) for row in session["acquisition_params"]
    ]
    maps = [session[k][None] for k in ("t1_ms", "t2_ms", "pd", "adc")]
    safe = [m.clamp_min(1e-9) for m in maps]
    inside = session["map_mask"][0] > 0
    inside[:, 40:] = False  # away from the CSF edge, where truncation rings
    rendered = spin_echo_signal(*safe, table)[0]
    centre = inside & (session["lesion_mask"][0] == 0)
    ratio = (rendered[:, centre] / session["target"][:, centre]).median(1).values
    torch.testing.assert_close(ratio, torch.ones(4), atol=0.1, rtol=0)


def _thick(twin, tmp_path, second_slice_t2=0.5, **measured):
    """Volunteer A with another T2 in the middle of three slices, and an ADC map."""
    for key, scale in (("T2", (1.0, second_slice_t2 / 0.07, 1.0)), ("M0", None)):
        volume, affine = read_nifti(tmp_path / f"A_{key}.nii")
        if scale is not None:
            write_nifti(volume * torch.tensor(scale), affine, tmp_path / f"A_{key}.nii")
        else:
            adc = (volume > 0).float() * 1.1e-3
            for name in "ABC":
                write_nifti(adc, affine, tmp_path / f"{name}_ADC.nii")
    return _measured(twin(**measured))


def test_layers_are_scanned_as_signals_and_must_fill_the_slice(twin, tmp_path):
    pytest.importorskip("spectramr_io.digitiser", reason="needs a spectramr_io with slabs")
    patients = _thick(twin, tmp_path, layers=3, slice_mm=12.0)
    slab = patients.render("tumour", 3, "A")
    assert len(slab.layers) == 3 and slab.lesion.sum() > 0
    healthy = patients.render(None, 3, "A")
    assert [round(float(m.t2_ms[64, 64])) for m in healthy.layers] == [70, 500, 70]
    assert float(healthy.t2_ms[64, 64]) == pytest.approx(640 / 3, rel=1e-3)
    with pytest.raises(ValueError, match="do not fill slice_mm 5"):
        _thick(twin, tmp_path, layers=3).render(None, 3, "A")


def test_a_measured_adc_replaces_the_tissue_value_and_its_unit_is_checked(twin, tmp_path):
    assumed = _measured(twin()).render(None, 3, "A")
    maps = _thick(twin, tmp_path, adc=True).render(None, 3, "A")
    tissue = assumed.adc > 0
    assert tissue.any() and float(assumed.adc[64, 64]) != pytest.approx(1.1e-3, rel=0.01)
    assert float(maps.adc[64, 64]) == pytest.approx(1.1e-3, rel=1e-3)
    assert (maps.adc[~tissue] == 0).all()
    volume, affine = read_nifti(tmp_path / "A_ADC.nii")
    write_nifti(volume * 1e6, affine, tmp_path / "A_ADC.nii")
    with pytest.raises(ValueError, match="not in mm"):
        _measured(twin(adc=True)).render(None, 3, "A")


def test_refusals(twin, tmp_path):
    with pytest.raises(ValidationError, match="at least two protocols"):
        twin(item="session")
    with pytest.raises(ValidationError, match="more than one patient set"):
        twin(probe=["A"])
    with pytest.raises(ValidationError, match="differs from measured"):
        twin(field_t=1.5)
    with pytest.raises(ValidationError, match="both or neither"):
        ScannerTwinConfigSchema(measured=twin().measured)
    with pytest.raises(ValidationError, match="peak density"):
        FisherKppGenerator(name="fisher_kpp", days=(10, 200), d_grey_mm2_per_day=0.13)
    with pytest.raises(ValidationError, match="lacks"):
        MeasuredPatientsSchema(pattern="{map}", field_t=3, slices=(0, 1), **PEOPLE)
    with pytest.raises(FileNotFoundError, match="matches 0"):
        _measured(twin(pattern=str(tmp_path / "x{volunteer}{map}")))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("stage", [None, "tumour"])
def test_a_measured_patient_on_cuda_is_the_one_on_the_cpu(twin, stage):
    patients = _measured(twin())
    host, dev = (patients.render(stage, 3, "A", d) for d in ("cpu", "cuda"))
    for name in ("t1_ms", "t2_ms", "pd", "adc"):
        a, b = getattr(host, name), getattr(dev, name)
        assert b.is_cuda
        torch.testing.assert_close(b.cpu(), a, rtol=2e-4, atol=1e-6)
    assert (dev.lesion.cpu() != host.lesion).float().mean() < 1e-3


def test_an_unknown_stage_is_refused_and_not_grown_as_a_tumour(twin):
    with pytest.raises(ValueError, match="no stage 'healthy'"):
        _measured(twin()).render("healthy", 3, "A")


def test_a_heterogeneous_tumour_is_one_per_patient_and_stamped(twin):
    pytest.importorskip("spectramr_io.heterogeneous_growth")

    def build(name, seed=3):
        config = _tumour(twin().model_dump() | {"growth_grid_mm": 1.0}, name)
        patients = _measured(config)
        return patients, patients.render("tumour", seed, "A")

    _, plain = build("fisher_kpp")
    patients, grown = build("heterogeneous")
    assert torch.equal(grown.t2_ms, build("heterogeneous")[1].t2_ms)
    assert grown.lesion.sum() > 0 and not torch.equal(grown.lesion, plain.lesion)
    assert grown.record["generator"] == "heterogeneous"
    assert patients.generators.record()["brain/measured/tumour"][0]["name"] == "heterogeneous"


def test_a_grown_tumour_keeps_its_size_and_place_at_every_matrix(twin):
    def lesion(matrix, grid):
        config = twin().model_dump() | {"matrix": matrix, "growth_grid_mm": grid}
        maps = _measured(ScannerTwinConfigSchema(**config)).render("tumour", 3, "A")
        assert maps.t1_ms.shape == (2 * matrix, 2 * matrix)
        k = 2 * matrix // 64
        return torch.nn.functional.avg_pool2d(maps.lesion[None], k)[0] > 0.5

    def dice(a, b):
        return float(2 * (a & b).sum() / (a.sum() + b.sum()))

    fine, coarse = lesion(128, 1.0), lesion(32, 1.0)
    assert coarse.any() and dice(fine, coarse) > 0.95
    # Without the fixed grid the site is drawn among the scan's own cells.
    assert dice(lesion(128, None), lesion(32, None)) < 0.8


def test_an_invisible_heterogeneous_tumour_is_redrawn_and_counted(twin):
    pytest.importorskip("spectramr_io.heterogeneous_growth")

    def build(seed):
        config = _tumour(twin().model_dump(), "heterogeneous", days=(120, 120))
        return _measured(config).render("tumour", seed, "A")

    planted, visible = build(4), build(0)  # seed 4 is invisible at its first two draws
    assert planted.record["tumour_redraws"] > 0 and planted.lesion.any()
    assert visible.record["tumour_redraws"] == 0
    assert torch.equal(build(4).t2_ms, planted.t2_ms)


def test_a_growth_grid_nothing_grows_on_is_refused(twin):
    base = twin().model_dump()
    with pytest.raises(ValidationError, match="is read by"):
        ScannerTwinConfigSchema(**base | {"patients": ["brain/measured"], "growth_grid_mm": 1.0})


def test_a_tumour_grows_through_the_slices_of_a_measured_volunteer(twin):
    measured = _measured(twin(slice_mm=4.0, slices=(0, 2)))
    layers = measured.partitions("tumour", 3, "A", 3, 4.0, torch.device("cpu"))
    seen = [int((m.lesion >= 0.5).sum()) for m in layers]
    assert seen[1] > 0 and (seen[0] > 0 or seen[2] > 0)
    assert layers is measured.partitions("tumour", 3, "A", 3, 4.0, torch.device("cpu"))


def test_provenance_lists_the_dephasing_of_a_patient_read_from_files(twin, tmp_path):
    dephasing = pytest.importorskip("spectramr_io.tissue_dephasing")
    off = {"enable_kspace_normalization": False, "enable_image_normalization": False}
    data = DataConfigSchema(dataset_type="scanner_twin", processing=off)
    config = twin().model_copy(update={"r2_prime": "published"})
    data = data.model_copy(update={"scanner_twin": config})
    train, _ = scanner_twin_datasets(data, SeedPlan(master=7))
    train.write_provenance(tmp_path)
    record = (tmp_path / "scanner_twin" / "provenance.json").read_text()
    tissues = json.loads(record)["r2_prime"]["tissues"]
    assert set(tissues) == {"brain/measured at 3 T", "brain/measured/tumour at 3 T"}
    white = tissues["brain/measured at 3 T"]["white_matter"]
    star = dephasing.t2_star("white_matter", 3.0).value
    assert white["r2_prime_per_s"] == pytest.approx(1e3 / star - 1e3 / 70, rel=1e-3)
    assert white["status"] == "measured"
