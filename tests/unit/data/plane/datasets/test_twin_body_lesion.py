"""A grown lesion as a body in three dimensions: connected slices, motion, the growth grid and the
3-D prior. All data is SIMULATED."""

from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.lesion_carry", reason="needs a spectramr_io with lesion_carry")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.core.frozen_weights_port import bind_frozen_loader
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_body import healthy_twin
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane.datasets._scanner_twin_library import twin_library
from spectramr.infrastructure.checkpointing.frozen import load_frozen, write_training_record
from spectramr.models.init_registry import populate_model_registry
from spectramr.models.registry import get_model_class
from tests.fixtures.frozen_checkpoint import write_checkpoint

SCAN = {"tr_ms": 500, "te_ms": 15}


@pytest.fixture(scope="module", autouse=True)
def ready():
    populate_model_registry()
    bind_frozen_loader(load_frozen)


def config(patient_class, name="fisher_kpp", matrix=64, **more):
    rows: dict[str, Any] = {
        "protocols": {"t1w": SCAN},
        "protocol_of": {patient_class.split("/")[0]: ["t1w"]},
    }
    return ScannerTwinConfigSchema(
        patients=[patient_class],
        generators={patient_class: {"name": name}},
        matrix=matrix,
        **(rows | more),
    )


def _dice(a, b):
    return float(2 * (a & b).sum() / (a.sum() + b.sum()))


def test_the_slices_of_a_stack_are_cuts_of_one_lesion():
    cfg = config(
        "brain/tumour", item="stack", neighbor_slices=2, growth_grid_mm=2.0,
        protocols={"a": SCAN, "b": SCAN}, protocol_of={"brain": ["a", "b"]},
    )  # fmt: skip
    scanner = TwinScanner(cfg)
    slices = scanner.lesions.slices(
        scanner, "brain/tumour", 11, scanner.field_t("nominal"), count=5, slice_mm=4.0
    )
    masks = [m.lesion >= 0.5 for m in slices]
    assert masks[2].any() and all(m.record["lesion_volume"] for m in slices)
    assert min(_dice(masks[i], masks[i + 1]) for i in (1, 2)) > 0.6
    assert torch.equal(
        scanner.render("brain/tumour", 11).lesion, scanner.render("brain/tumour", 11).lesion
    )


def test_a_volume_item_holds_the_grown_lesion():
    gre = {
        "family": "gradient_echo",
        "tr_ms": 10,
        "te_ms": 4.6,
        "flip_deg": 15,
        "ideal_spoiling": True,
    }
    cfg = config(
        "brain/tumour", item="volume", matrix=32, volume={"partitions": 8, "slice_mm": 4.0},
        protocols={"t1w": gre},
        scanners={"a": {"snr0": {"brain": 1e7}, "acceleration": 1.0, "b0_hz_max": 0.0}},
    )  # fmt: skip
    item = item_kind("volume").build(
        TwinScanner.for_item(cfg, serves_kspace=False), protocol="t1w",
        patient_class="brain/tumour", preset="a", patient_seed=3, item_seed=5, coil_seed=1,
    )  # fmt: skip
    present = item["lesion_mask"][0].sum((0, 1)) > 0
    assert int(present.sum()) >= 2


def test_a_moving_organ_carries_its_lesion():
    cfg = config("abdomen/liver_lesion", matrix=128, physiology={"heartbeat": False})
    scanner = TwinScanner(cfg)
    rest = scanner.render("abdomen/liver_lesion", 7)
    patients = twin_library()[2]
    plain = patients.render_patient(
        patients.PatientSpec("abdomen", "healthy", 7),
        matrix=128,
        fov_mm=cfg.fov_mm["abdomen"],
        field_t=rest.field_t,
    )
    assert rest.slice_mm == plain.slice_mm  # the one slice has the anatomy's own thickness
    assert torch.equal(scanner.lesions.redraw(rest, (0.0, 0.0)).lesion, rest.lesion)
    moved = scanner.lesions.redraw(rest, (0.3, 0.0))
    assert moved.lesion.any() and not torch.equal(moved.lesion, rest.lesion)


def test_the_healthy_reference_of_a_body_lesion_is_on_the_growth_grid():
    scanner = TwinScanner(config("prostate/cancer", matrix=128, growth_grid_mm=2.0))
    maps = scanner.render("prostate/cancer", 7)
    healthy = healthy_twin(maps)
    outside = maps.lesion == 0
    assert maps.lesion.any()
    torch.testing.assert_close(maps.t2_ms[outside], healthy.t2_ms[outside])


def test_a_3d_prior_grows_the_lesion_of_its_anatomy_alone(tmp_path):
    path = write_checkpoint(tmp_path / "prior.pt", get_model_class("lesion_growth_prior_3d")())
    write_training_record(path, "simulated", ["body-0"], anatomy="abdomen")
    choice = {"name": "learned", "checkpoint": str(path), "dimensions": 3}
    for patient_class, refused in (("abdomen/liver_lesion", False), ("prostate/cancer", True)):
        cfg = config(patient_class, matrix=128, growth_grid_mm=2.0).model_dump()
        cfg["generators"] = {patient_class: choice}
        scanner = TwinScanner(ScannerTwinConfigSchema(**cfg))
        if refused:
            with pytest.raises(ValueError, match="a prior of 'abdomen' cannot shape 'prostate'"):
                scanner.render(patient_class, 7)
        else:
            assert scanner.render(patient_class, 7).lesion.any()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_the_body_on_cuda_is_the_one_on_the_cpu():
    cfg = config(
        "abdomen/liver_lesion", matrix=128, growth_grid_mm=2.0, physiology={"heartbeat": False}
    )
    found = []
    for device in ("cpu", "cuda"):
        scanner = TwinScanner(cfg)
        scanner.device = torch.device(device)
        found.append(scanner.render("abdomen/liver_lesion", 7).lesion.cpu() >= 0.5)
    assert _dice(*found) > 0.98


def test_a_moving_volume_carries_its_grown_lesion():
    gre = {
        "family": "gradient_echo",
        "tr_ms": 10,
        "te_ms": 4.6,
        "flip_deg": 15,
        "ideal_spoiling": True,
    }
    cfg = config(
        "abdomen/liver_lesion", item="volume", matrix=32, volume={"partitions": 8, "slice_mm": 4.0},
        protocols={"t1w": gre}, physiology={"heartbeat": False},
    )  # fmt: skip
    scanner = TwinScanner(cfg)
    layers = scanner.lesions.slices(
        scanner, "abdomen/liver_lesion", 7, scanner.field_t("nominal"), count=8, slice_mm=4.0
    )
    rest = scanner.lesions.redraw_slab(layers, (0.0, 0.0))
    moved = scanner.lesions.redraw_slab(layers, (0.3, 0.0))
    assert all(torch.equal(a.lesion, b.lesion) for a, b in zip(rest, layers, strict=True))
    assert not all(torch.equal(a.lesion, b.lesion) for a, b in zip(moved, layers, strict=True))
    item = item_kind("volume").build(
        TwinScanner.for_item(cfg, serves_kspace=False), protocol="t1w",
        patient_class="abdomen/liver_lesion", preset="nominal" if not cfg.scanners else next(iter(cfg.scanners)),
        patient_seed=7, item_seed=5, coil_seed=1,
    )  # fmt: skip
    assert item["lesion_mask"].any()
