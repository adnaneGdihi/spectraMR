"""The course item over a stand-in disease library: days, treatment and keys."""

import dataclasses
import types

import pytest
import torch

from spectramr.config.schemas.data.scanner_twin_course import ScannerTwinCourseSchema
from spectramr.data.plane.datasets import _scanner_twin_course as module
from spectramr.data.plane.datasets import _scanner_twin_course_diseases as diseases


@dataclasses.dataclass
class _Maps:
    t1_ms: torch.Tensor
    t2_ms: torch.Tensor
    pd: torch.Tensor
    adc: torch.Tensor
    lesion: torch.Tensor
    labels: torch.Tensor
    adc_known: bool = True
    oversample: int = 2


def _maps(t1):
    full = torch.ones(8, 8)
    return _Maps(full * t1, full * 80, full, full * 8e-4, full * 0, full.long())


class _Classes(dict):
    def __missing__(self, name):
        anatomy, pathology, *stage = name.split("/")
        return anatomy, pathology, stage[0] if stage else None


@pytest.fixture
def scanner(monkeypatch):
    seen = {}

    def course(maps, days, *, kind, treatment, seed):
        seen.update(days=days, kind=kind, treatment=treatment)
        return tuple(_maps(500.0 + d) for d in days)

    monkeypatch.setattr(diseases, "part", lambda *a: types.SimpleNamespace(course=course))
    settings = ScannerTwinCourseSchema(treatments=["none"], now_days=(40, 40))
    row = types.SimpleNamespace(tr_ms=500.0, te_ms=15.0, b_value=0.0)
    config = types.SimpleNamespace(
        course=settings, protocols={"t1w": row}, protocol_of={"brain": ["t1w"]},
        growth_grid_mm=None,
    )  # fmt: skip
    none = types.SimpleNamespace(choose=lambda name, seed: None)
    return types.SimpleNamespace(
        config=config,
        render=lambda *a, **k: _maps(500.0),
        seen=seen,
        generators=none,
        classes=_Classes(),
    )


def _item(scanner, patient_class="brain/tumour", seed=3):
    return module.course_item(
        scanner, protocol="course", patient_class=patient_class, preset="nominal",
        patient_seed=1, item_seed=seed, coil_seed=0,
    )  # fmt: skip


def test_the_item_holds_three_visits_and_the_intervals_between_them(scanner):
    item = _item(scanner)
    before, now, later = scanner.seen["days"]
    # The stand-in patient has no lesion, so its tumour starts at seed_start_day.
    assert (before, now) == (300.0, 340) and item["days"].item() == later - now
    assert item["days_before"].item() == 40 and item["treatment"].item() == 0
    assert item["input"].shape == item["target"].shape == (5, 4, 4)
    assert item["maps_now"].shape == (4, 4, 4) and item["maps_now"][0, 0, 0] == 840
    assert item["maps_later"][0, 0, 0] == 500 + later
    assert 30 <= item["days"].item() <= 180
    assert torch.equal(_item(scanner)["days"], item["days"])


def test_a_treatment_starts_when_the_course_says_with_its_own_values(scanner):
    pytest.importorskip("spectramr_io.patient_treatments")
    scanner.config.course = ScannerTwinCourseSchema(
        treatments=["surgery"], treatment_start_days=14, treatment_values={"surgery": {"margin_mm": 5}}
    )
    assert _item(scanner)["treatment"].item() == 3
    given = scanner.seen["treatment"]
    assert (given.day, given.margin_mm) == (scanner.seen["days"][1] + 14, 5.0)


def test_a_healthy_patient_has_no_course(scanner):
    with pytest.raises(ValueError, match="no disease course"):
        _item(scanner, "brain/healthy")


def test_a_real_course_serves_every_disease():
    """With the installed library, on the large seeds the SeedPlan gives."""
    pytest.importorskip("spectramr_io.patient_course")
    from spectramr_io import patient_twin

    row = types.SimpleNamespace(tr_ms=500.0, te_ms=15.0, b_value=0.0)
    config = types.SimpleNamespace(
        course=ScannerTwinCourseSchema(),
        protocols={"t1w": row},
        protocol_of={"brain": ["t1w"]},
        growth_grid_mm=None,
    )
    for name in ("tumour", "stroke/acute", "multiple_sclerosis"):
        pathology, _, stage = name.partition("/")
        spec = patient_twin.PatientSpec("brain", pathology, 2**61 + 5, stage=stage or None)
        maps = patient_twin.render_patient(
            spec, matrix=128, fov_mm=224.0, field_t=3.0, device=torch.device("cpu")
        )
        patient = types.SimpleNamespace(
            config=config,
            render=lambda *a, m=maps, **k: m,
            generators=types.SimpleNamespace(choose=lambda name, seed: None),
            classes=_Classes(),
        )
        item = module.course_item(
            patient, protocol="course", patient_class=f"brain/{name}", preset="nominal",
            patient_seed=2**62 - 7, item_seed=2**62 - 9, coil_seed=0,
        )  # fmt: skip
        assert item["lesion_now"].sum() > 0 and item["maps_later"].shape == (4, 128, 128)


@pytest.mark.parametrize("generator", ["fisher_kpp", "heterogeneous", "kan"])
def test_a_course_on_the_growth_grid_is_the_same_at_every_matrix(generator):
    pytest.importorskip("spectramr_io.growth_grid")
    pytest.importorskip("spectramr_io.heterogeneous_growth")
    from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
    from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
    from spectramr.models.init_registry import populate_model_registry

    populate_model_registry()

    def later(matrix):
        scanner = TwinScanner(
            ScannerTwinConfigSchema(
                item="course",
                course={},
                generators={"brain/tumour": {"name": generator}},
                growth_grid_mm=1.0,
                matrix=matrix,
                patients=["brain/tumour"],
                protocols={"t1w": {"tr_ms": 500, "te_ms": 15}, "pdw": {"tr_ms": 4000, "te_ms": 15}},
                protocol_of={"brain": ["t1w", "pdw"]},
            )
        )
        item = module.course_item(
            scanner, protocol="course", patient_class="brain/tumour", preset="nominal",
            patient_seed=11, item_seed=12, coil_seed=0,
        )  # fmt: skip
        assert item["maps_later"].shape == (4, matrix, matrix)
        return torch.nn.functional.avg_pool2d(item["lesion_later"], matrix // 64)[0] > 0.5

    fine, coarse = later(128), later(64)
    assert coarse.any() and 2 * (fine & coarse).sum() / (fine.sum() + coarse.sum()) > 0.95


def test_the_course_passes_its_generator_to_the_library(scanner, monkeypatch):
    given = []

    def course(maps, days, *, kind, treatment, seed, **growth):
        given.append(growth)
        return tuple(_maps(500.0) for _ in days)

    monkeypatch.setattr(diseases, "part", lambda *a: types.SimpleNamespace(course=course))
    _item(scanner)
    grower = types.SimpleNamespace(course_args=lambda maps, seed: {"law": "tables"})
    scanner.generators = types.SimpleNamespace(choose=lambda name, seed: grower)
    _item(scanner)
    _item(scanner, "brain/stroke/acute")
    assert given == [{}, {"law": "tables"}, {}]
