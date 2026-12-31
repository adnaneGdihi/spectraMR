"""Coil maps of a field solver's file, and what is kept of maps. SIMULATED."""

import hashlib

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io.solver_maps", reason="needs a spectramr_io with solver maps")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_coil_maps import CoilMaps
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_record import optional_facts

SEEDS = {"protocol": "p", "patient_class": "brain/healthy", "preset": "a", "patient_seed": 3,
         "item_seed": 5, "coil_seed": 1}  # fmt: skip


def _file(path, coils=2, reach=150.0, mhz=127.7, transmit=True):
    at = np.linspace(-reach, reach, 13)
    _, y, x = np.meshgrid(at, at, at, indexing="ij")
    turn = 2 * np.pi * np.arange(coils) / coils
    minus = [
        np.exp(-((x - 90 * np.cos(a)) ** 2 + (y - 90 * np.sin(a)) ** 2) / 2e4 + 1j * a)
        for a in turn
    ]
    plus = {"b1_plus": (1 + x / 500).astype(complex)} if transmit else {}
    np.savez(path, frequency_mhz=mhz, x_mm=at, y_mm=at, z_mm=at, b1_minus=np.stack(minus), **plus)
    return str(path)


def _twin(file, field_t=3.0, **solver):
    scanner = {
        "snr0": {"brain": 1e7},
        "acceleration": 1.0,
        "b0_hz_max": 0.0,
        "b1_range": (1.0, 1.0),
    }
    if file is not None:
        scanner["coils"] = {"kind": "solver", "solver": {"file": file, **solver}}
    config = ScannerTwinConfigSchema(
        matrix=32, field_t=field_t, n_coils=2, patients=["brain/healthy"],
        protocols={"p": {"tr_ms": 500, "te_ms": 15}}, protocol_of={"brain": ["p"]},
        scanners={"a": scanner},
    )  # fmt: skip
    return TwinScanner.for_item(config, serves_kspace=False)


def _scanner(twin):
    maps = twin.render("brain/healthy", 3, None, "a")
    return twin.condition(torch.Generator().manual_seed(0), maps, "a", "brain", 1).scanner


def test_an_item_has_the_coils_and_the_transmit_field_of_the_file(tmp_path):
    file = _file(tmp_path / "head.npz")
    receive, both = _scanner(_twin(file)), _scanner(_twin(file, transmit=True))
    assert torch.equal(receive.coil_maps, both.coil_maps) and receive.b1_scale == 1.0
    left, right = both.b1_scale[:, 0].mean(), both.b1_scale[:, -1].mean()
    assert right > left and both.b1_scale.mean() == pytest.approx(1.0, rel=1e-4)
    turned = _scanner(_twin(file, conjugate=True))
    torch.testing.assert_close(turned.coil_maps, receive.coil_maps.conj().resolve_conj())
    item, plain = _twin(file).build(**SEEDS)["input"], _twin(None).build(**SEEDS)["input"]
    assert item.isfinite().all() and (item - plain).norm() > 0.01 * plain.norm()


@pytest.mark.parametrize(
    ("made", "row", "message"),
    [
        ({"coils": 3}, {}, "has 3 coils, the scanner 2"),
        ({"reach": 60.0}, {}, "beyond the solved volume"),
        ({"mhz": 64.0}, {}, "the file is of 64.0 MHz"),
        ({"transmit": False}, {"transmit": True}, "has no b1_plus"),
    ],
)
def test_a_file_that_is_not_of_this_scanner_is_refused_before_any_scan(
    tmp_path, made, row, message
):
    with pytest.raises(ValueError, match=message):
        _twin(_file(tmp_path / "head.npz", **made), **row)


def test_a_missing_file_is_refused_with_its_key(tmp_path):
    with pytest.raises(ValueError, match=r"scanners\.a\.coils\.solver.*none\.npz"):
        _twin(str(tmp_path / "none.npz"))


def test_the_record_holds_the_sha256_of_the_file(tmp_path):
    file = _file(tmp_path / "head.npz")
    twin = _twin(file)
    digest = hashlib.sha256((tmp_path / "head.npz").read_bytes()).hexdigest()
    assert optional_facts(twin.config, twin)["solver_maps"] == {
        "a": {"file": file, "sha256": digest}
    }
    plain = _twin(None)
    assert "solver_maps" not in optional_facts(plain.config, plain)


def test_the_last_maps_are_kept():
    kept, made = CoilMaps(), []
    maps = _twin(None).render("brain/healthy", 3, None, "a")
    for i in (0, 0, *range(CoilMaps.SIZE), 0, 1):
        kept.take(("x", i), maps, lambda i=i: made.append(i) or i)
    assert made == [*range(CoilMaps.SIZE)]
    kept.take(("x", CoilMaps.SIZE), maps, lambda: 0)
    kept.take(("x", 2), maps, lambda: made.append("again"))
    assert made[-1] == "again"
