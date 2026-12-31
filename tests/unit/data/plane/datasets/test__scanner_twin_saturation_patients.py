"""Grown lesions and several diseases in ``item: saturation``. SIMULATED."""

from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.saturation_scan", reason="needs a spectramr_io with saturation")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.core.frozen_weights_port import bind_frozen_loader
from spectramr.core.saturation_scan import GROWTH, pools_of
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.infrastructure.checkpointing.frozen import load_frozen, write_training_record
from spectramr.models.init_registry import populate_model_registry
from spectramr.models.registry import get_model_class
from tests.fixtures.frozen_checkpoint import write_checkpoint

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
GRE = {"family": "gradient_echo", "tr_ms": 40, "te_ms": 8, "flip_deg": 8, "dummies": 60}
QUIET = {"snr0": {"brain": 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}
MT = {"scan": {"kind": "magnetisation_transfer", "offset_hz": 2000.0},
      "train": {"b1_ut": 5.0, "pulse_ms": 10.0}, "solutes": [], "target": "bound_fraction"}  # fmt: skip


@pytest.fixture(scope="module", autouse=True)
def ready():
    populate_model_registry()
    bind_frozen_loader(load_frozen)


def _scanner(patient: str, generator: Any = None, device="cpu", matrix=64, **more):
    config = ScannerTwinConfigSchema(
        item="saturation", matrix=matrix, fov_mm={"brain": 224.0}, patients=[patient],
        protocols={"p": GRE}, protocol_of={"brain": ["p"]}, scanners={"a": QUIET}, saturation=MT,
        corrects=["noise"], generators={patient: generator} if generator else {}, **more,
    )  # fmt: skip
    scanner: Any = TwinScanner.for_item(config, serves_kspace=False)
    scanner.device = torch.device(device)
    return scanner


def _item(scanner, patient):
    return scanner.build(
        "p", preset="a", patient_class=patient, patient_seed=3, item_seed=5, coil_seed=1
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("name", "grid"),
    [("fisher_kpp", None), ("fisher_kpp", 1.0), ("heterogeneous", 1.0), ("kan", None)],
)
def test_a_grown_tumour_has_pools_that_blend(name, grid, device):
    scanner = _scanner("brain/tumour", {"name": name}, device, growth_grid_mm=grid)
    maps = scanner.render("brain/tumour", 3)
    density, host = maps.record[GROWTH]
    assert density.shape == host.shape == maps.pd.shape and density.device.type == device
    pools = pools_of(maps, scanner.config.saturation)
    grown = density > 0
    assert grown.any() and not grown.all()
    # Labels alone would give the lesion the two bound ratios of the table.
    assert len(pools.values[0, grown].unique()) > 20
    item = _item(scanner, "brain/tumour")
    assert item["lesion_mask"].any() and item["target"].isfinite().all()
    assert torch.equal(item["target"], _item(scanner, "brain/tumour")["target"])


def test_a_tumour_grown_in_three_dimensions_blends_too(tmp_path):
    path = write_checkpoint(tmp_path / "prior.pt", get_model_class("lesion_growth_prior_3d")())
    write_training_record(path, "simulated", ["body-0"], anatomy="brain")
    choice = {"name": "learned", "checkpoint": str(path), "dimensions": 3}
    for grid in (None, 2.0):
        scanner = _scanner("brain/tumour", choice, growth_grid_mm=grid)
        maps = scanner.render("brain/tumour", 3)
        assert maps.record["lesion_volume"]
        density, _ = maps.record[GROWTH]
        assert density.shape == maps.pd.shape and (density > 0).any()
        assert _item(scanner, "brain/tumour")["target"].isfinite().all()


@pytest.mark.parametrize("patient", ["brain/tumour", "brain/stroke/acute"])
def test_a_cell_of_the_growth_grid_is_named_after_what_gives_its_signal(patient):
    """An averaged cell can have protons and be mostly bone, for which no pool is known."""
    scanner = _scanner(patient, {"name": "fisher_kpp"}, growth_grid_mm=1.0)
    maps = scanner.render(patient, 3)
    named = {maps.label_names[i] for i in maps.labels[maps.pd > 0].unique().tolist()}
    assert not named & {"background", "bone", "air"}
    assert _item(scanner, patient)["target"].isfinite().all()


def test_a_focal_lesion_is_filled_so_its_label_is_enough():
    scanner = _scanner("brain/stroke/acute", {"name": "fisher_kpp"})
    maps = scanner.render("brain/stroke/acute", 3)
    assert "generator" in maps.record and GROWTH not in maps.record
    assert (maps.labels == maps.label_names.index("stroke")).any()
    assert _item(scanner, "brain/stroke/acute")["lesion_mask"].any()


def test_only_a_saturation_item_keeps_the_density():
    scanner = TwinScanner.for_item(
        ScannerTwinConfigSchema(
            matrix=64, patients=["brain/tumour"], protocols={"p": {"tr_ms": 500, "te_ms": 15}},
            protocol_of={"brain": ["p"]}, generators={"brain/tumour": {"name": "fisher_kpp"}},
        ),
        serves_kspace=False,
    )  # fmt: skip
    assert GROWTH not in scanner.render("brain/tumour", 3).record


def test_a_patient_of_several_diseases_has_the_pools_of_each():
    patient = "brain/tumour+multiple_sclerosis"
    scanner = _scanner(patient, matrix=128)
    maps = scanner.render(patient, 3)
    pools = pools_of(maps, scanner.config.saturation)
    ratios = {
        n: float(pools.values[0, maps.labels == maps.label_names.index(n)].mean())
        for n in ("white_matter", "tumour_core", "ms_lesion")
    }
    assert ratios["tumour_core"] < ratios["ms_lesion"] < ratios["white_matter"]
    assert _item(scanner, patient)["target"].isfinite().all()
