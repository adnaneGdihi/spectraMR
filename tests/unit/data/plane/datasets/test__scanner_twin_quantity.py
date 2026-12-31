"""``data.scanner_twin.item: quantity``: the served item of every scan that gives images. SIMULATED."""

import json

import pytest
import torch

pytest.importorskip("spectramr_io.lung_xenon", reason="needs a spectramr_io with these scans")

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.schemas.data.scanner_twin_quantity import QUANTITIES
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.scanner_twin_route import scanner_twin_datasets
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from tests.unit.data.plane.datasets._quantity_items import (
    DEVICES,
    SCANS,
    quantity_of,
    quantity_row,
    quantity_scanner,
)

IMAGES = [n for n, (block, _, _) in SCANS.items() if block["scan"]["kind"] != "spectra"]
SERIES = {"target": "series"}
NAMED = ["noise", "undersampling"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", IMAGES)
def test_the_keys_of_an_item(name, device):
    scanner = quantity_scanner(name, device=device)
    row, n = scanner.config.quantity, scanner.config.matrix
    item, images, plane = quantity_of(scanner), row.scan.images, (1, n, n)
    maps = QUANTITIES[row.scan.kind].maps
    many = (images - 1, n, n) if name == "thermometry" else plane
    shapes = dict.fromkeys(("target", "input_estimate", *maps), many) | {
        "contrast_kspace": (images, 4, n, n), "contrast_mask": (images, n, n),
        "sensitivity_complex": (4, n, n), "map_mask": plane, "b0_hz": plane, "lesion_mask": plane,
        "image_axis": (images,), "b_values": (), "scale": (),
    }  # fmt: skip
    seen = {"elastography": images // 2, "thermometry": images - 1, "xenon": 3}
    shapes["input"] = (seen.get(name, images), n, n)
    held = {k: v for k, v in item.items() if isinstance(v, torch.Tensor) and k != "slice_index"}
    assert set(held) == set(shapes)
    for key, value in held.items():
        assert value.shape == shapes[key], key
        assert value.device.type == device, key
        assert value.dtype in (torch.float32, torch.complex64), key
        assert torch.isfinite(value).all(), key
    assert torch.equal(item["target"], item[row.target])
    assert json.loads(item["metadata"]["quantity"])
    fitted = {"elastography", "thermometry", "carbon", "xenon"}
    assert bool(item["input_estimate"].any()) == (name in fitted)


@pytest.mark.parametrize("name", IMAGES)
def test_a_series_is_the_images_without_the_noise(name):
    loud = {"snr0": {SCANS[name][2].get("patients", ["brain/x"])[0].split("/")[0]: 2000.0}}
    item = quantity_of(quantity_scanner(name, block=SERIES, scanner=loud))
    clean = quantity_of(quantity_scanner(name, block=SERIES))
    assert "input_estimate" not in item
    seen, wanted = (i["target"] * i["scale"] for i in (item, clean))
    torch.testing.assert_close(seen, wanted)
    assert not torch.equal(item["input"], item["target"])
    torch.testing.assert_close(clean["input"], clean["target"], atol=1e-2, rtol=1e-2)
    coils = item["sensitivity_complex"]
    again = (coils.conj() * ifft2c(item["contrast_kspace"])).sum(1).abs()
    torch.testing.assert_close(again, item["input"])


@pytest.mark.parametrize("sampling", ["same", "per_image"])
def test_the_lines_are_shared_or_drawn_per_image(sampling):
    block = SERIES | {"line_sampling": sampling}
    fast = {"acceleration": 3.0}
    scanner = quantity_scanner("t1rho", block=block, scanner=fast, corrects=NAMED)
    item = quantity_of(scanner)
    lines = item["contrast_mask"][..., 0]
    assert torch.equal(lines[0], lines[1]) == (sampling == "same")
    _, [(_, _, played)] = scanner.plays("brain", "p", "a", 5)
    assert played == lines.flatten().nonzero().flatten().tolist()
    left_out = (item["contrast_mask"] == 0)[:, None].expand(-1, 4, -1, -1)
    assert left_out.any() and not item["contrast_kspace"][left_out].any()


def test_a_series_as_kspace_is_a_volume_of_its_images():
    fast = {"acceleration": 2.0}
    image, volume = (
        quantity_of(
            quantity_scanner("t1rho", block=SERIES, scanner=fast, corrects=NAMED, serves_kspace=k)
        )
        for k in (False, True)
    )
    assert volume["input"].shape == volume["target"].shape == (4, 32, 32, 3)
    assert volume["mask"].shape == volume["lesion_mask"].shape == (1, 32, 32, 3)
    assert torch.equal(volume["input"].movedim(-1, 0), image["contrast_kspace"])
    coils = volume["sensitivity_complex"]
    assert coils.shape == (4, 32, 32, 3)
    full = (coils.conj() * ifft2c(volume["target"].movedim(-1, 0)).movedim(0, -1)).sum(0).abs()
    torch.testing.assert_close(full.movedim(-1, 0), image["target"])
    shown = fft2c((coils * full).movedim(-1, 0))
    assert shown.shape == (3, 4, 32, 32)


def test_the_field_errors_and_the_averages_reach_the_images_and_not_the_map():
    plain = quantity_of(quantity_scanner("sodium"))
    off = {"b0_hz_max": 60.0, "b1_range": [0.7, 0.7]}
    bent = quantity_of(quantity_scanner("sodium", scanner=off, corrects=["noise", "b0", "b1"]))
    assert torch.equal(plain["target"], bent["target"])
    assert bent["b0_hz"].any()
    assert (bent["input"] * bent["scale"] - plain["input"] * plain["scale"]).abs().amax() > 1e-5
    with pytest.raises(ValueError, match="b1"):
        quantity_scanner("sodium", scanner=off, corrects=["noise", "b0"])
    clean = plain["contrast_kspace"] * plain["scale"]
    spread = []
    for averages in (1, 4):
        noisy = quantity_scanner(
            "sodium", scanner={"snr0": {"brain": 500.0}}, protocol={"averages": averages}
        )
        item = quantity_of(noisy)
        spread.append(float((item["contrast_kspace"] * item["scale"] - clean).abs().std()))
    assert spread[0] / spread[1] == pytest.approx(2.0, rel=0.03)


def test_the_seeds_decide_the_item():
    scan = {"concentrations": {"white_matter": [20.0, 60.0]}}
    scanner = quantity_scanner("sodium", scan=scan, scanner={"snr0": {"brain": 100.0}})
    one, again = quantity_of(scanner), quantity_of(scanner)
    for key, value in one.items():
        assert torch.equal(value, again[key]) if torch.is_tensor(value) else value == again[key]
    noise, patient = quantity_of(scanner, item_seed=6), quantity_of(scanner, seed=4)
    assert torch.equal(one["target"], noise["target"])
    assert not torch.equal(one["input"], noise["input"])
    assert one["metadata"] == noise["metadata"] != patient["metadata"]


@pytest.mark.parametrize("name", ["xenon", "press"])
def test_a_run_records_the_scan_and_its_sequence(name, tmp_path):
    data = DataConfigSchema(dataset_type="scanner_twin", scanner_twin=quantity_row(name))
    train, probe = scanner_twin_datasets(data, SeedPlan(master=7))
    assert probe[0]["target"].any()
    train.write_provenance(tmp_path)
    record = json.loads((tmp_path / "scanner_twin/provenance.json").read_text())
    assert record["quantity"]["scan"]["kind"] == SCANS[name][0]["scan"]["kind"]
    assert "ASSUMPTIONS" in record["quantity"]["values"]
    [text] = (tmp_path / "scanner_twin").rglob("*.seq")
    assert ("# No Pulseq file" in text.read_text()) == (name == "press")
