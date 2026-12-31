"""The mice and rats of ``data.scanner_twin.rodent`` in the items of the scanner twin. All SIMULATED."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_rodent import RODENTS
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_record import optional_facts
from spectramr.data.plane.datasets._scanner_twin_rodent import is_rodent, rodent_slices

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
_LIMITS = {"max_grad_mt_m": 400.0, "max_slew_t_m_s": 3000.0}
_SE = {"tr_ms": 2000, "te_ms": 15} | _LIMITS
_GRE = {"family": "gradient_echo", "tr_ms": 40, "te_ms": 4, "flip_deg": 20, "ideal_spoiling": True,
        "dummies": 200} | _LIMITS  # fmt: skip
_TWO = {"a": _SE, "b": _SE | {"te_ms": 40}}
ITEMS: dict[str, tuple[str, dict[str, Any]]] = {
    "scan": ("a", {"protocols": {"a": _SE}}),
    "session": ("session", {"protocols": _TWO}),
    "stack": ("stack", {"protocols": _TWO, "neighbor_slices": 1}),
    "volume": ("g", {"protocols": {"g": _GRE}, "volume": {"partitions": 8, "slice_mm": 0.5}}),
}


def scanner_of(
    item: str = "scan", anatomy: str = "mouse_brain", device: str = "cpu", **over: Any
) -> Any:
    more = ITEMS[item][1] | over
    config = ScannerTwinConfigSchema(
        **{
            "item": item, "patients": [f"{anatomy}/healthy"], "matrix": 32, "field_t": 9.4,
            "protocol_of": {anatomy: list(more["protocols"])}, "corrects": ["noise", "undersampling"],
            "rodent": {"size_cv": 0.1, "z_mm": [-1.0, 1.0]},
            "scanners": {"s": {"snr0": {anatomy: 240.0}, "acceleration": 2.0, "b0_hz_max": 0.0,
                               "b1_range": [1, 1]}},
        } | more
    )  # fmt: skip
    out = TwinScanner.for_item(config, serves_kspace=False)
    out.device = torch.device(device)
    return out


def served(scanner: Any, seed: int = 3) -> dict[str, Any]:
    return scanner.build(
        ITEMS[scanner.config.item][0], patient_class=scanner.config.patients[0], preset="s",
        patient_seed=seed, item_seed=5, coil_seed=1,
    )  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("item", ITEMS)
def test_an_animal_reaches_the_item_and_no_two_are_alike(item, device):
    scanner = scanner_of(item, device=device)
    one, again, other = served(scanner), served(scanner), served(scanner, seed=4)
    assert one["target"].device.type == device
    assert float(one["target"].abs().max()) > 0
    assert torch.equal(one["target"], again["target"])
    assert not torch.equal(one["target"], other["target"])
    assert not bool(one["lesion_mask"].any())


@pytest.mark.parametrize("anatomy", RODENTS)
def test_the_maps_are_those_of_the_library(anatomy):
    library = pytest.importorskip("spectramr_io.rodent")
    scanner = scanner_of(anatomy=anatomy, rodent={"size_cv": 0.1, "z_mm": 0.5})
    maps = scanner.render(f"{anatomy}/healthy", 3)
    species, region = RODENTS[anatomy]
    want = library.render_rodent(
        library.RodentSpec(species, region, 3, 0.1), matrix=32, fov_mm=scanner.config.fov_mm[anatomy],
        field_t=9.4, z_mm=0.5,
    )  # fmt: skip
    assert torch.equal(maps.labels, want.labels)
    assert torch.equal(maps.t1_ms, want.t1_ms)
    assert maps.record == want.record


def test_the_slices_of_a_slab_lie_around_that_of_the_item():
    scanner = scanner_of("stack")
    name = scanner.config.patients[0]
    slab = rodent_slices(scanner.config, name, 3, field_t=9.4, device="cpu", count=3)
    middle = scanner.render(name, 3)
    assert torch.equal(slab[1].labels, middle.labels)
    steps = [m.record["z_mm"] - middle.record["z_mm"] for m in slab]
    assert steps == pytest.approx([-0.8, 0.0, 0.8])


def test_a_session_serves_the_relaxation_times_of_the_animal():
    item = served(scanner_of("session"))
    inside = item["map_mask"].bool()
    assert item["t1_ms"][inside].unique().numel() > 3
    assert item["reference_contrasts"].shape[0] == 2


def test_provenance_says_what_the_animals_are():
    scanner = scanner_of()
    facts = optional_facts(scanner.config, scanner)["rodent"]
    assert (facts["size_cv"], facts["z_mm"]) == (0.1, [-1.0, 1.0])
    assert "heartbeat" in facts["not_modelled"]
    plain = TwinScanner(ScannerTwinConfigSchema(patients=["brain/healthy"]))
    assert "rodent" not in optional_facts(plain.config, plain)


def test_only_the_animals_are_rodents():
    assert is_rodent("rat_trunk/healthy")
    assert not is_rodent("brain/tumour+multiple_sclerosis")
