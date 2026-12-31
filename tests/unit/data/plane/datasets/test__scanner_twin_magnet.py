"""The Halbach magnet and the prescan of a scanner twin. SIMULATED."""

import pytest
import torch

pytest.importorskip(
    "spectramr_io.halbach_magnet", reason="needs a spectramr_io with Halbach magnets"
)
pytest.importorskip("spectramr_io.prescan", reason="needs a spectramr_io with a prescan")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

GRE = {"family": "gradient_echo", "tr_ms": 100, "te_ms": 5, "flip_deg": 30, "dummies": 100,
       "ideal_spoiling": True}  # fmt: skip
SE = {"family": "spin_echo", "tr_ms": 500, "te_ms": 15}
SLAB = {"item": "volume", "volume": {"partitions": 4, "slice_mm": 20.0}}
MAGNET = {"strength_spread": 0.01, "angle_spread_deg": 0.5}


def _twin(scanner=None, protocol=SE, device="cpu", **twin):
    preset = {"snr0": {"brain": 1e7}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": (1.0, 1.0)}
    config = ScannerTwinConfigSchema(
        matrix=32, field_t=0.05, patients=["brain/healthy"], protocols={"p": protocol},
        protocol_of={"brain": ["p"]}, scanners={"a": preset | (scanner or {})}, **twin,
    )  # fmt: skip
    found = TwinScanner.for_item(config, serves_kspace=False)
    found.device = torch.device(device)
    return found


def _condition(twin, item_seed=5, coil_seed=1):
    if twin.config.volume is not None:
        layers = twin.volume("brain/healthy", 3, None, "a")
        maps, extra = layers[len(layers) // 2], {"layers": layers}
    else:
        layers = maps = twin.render("brain/healthy", 3, None, "a")
        extra = {}
    gen = twin.plays("brain", "p", "a", item_seed)[0]
    return layers, twin.condition(gen, maps, "a", "brain", coil_seed, **extra)


def _halbach(**row):
    return {"b0_axis": "x", "magnet": MAGNET | row}


def test_the_magnet_makes_the_field_map_of_every_item():
    _, plain = _condition(_twin({"b0_axis": "x"}))
    twin = _twin(_halbach())
    _, first = _condition(twin)
    _, other = _condition(twin, item_seed=6)
    assert not plain.scanner.b0_hz.any() and first.scanner.b0_hz.std() > 1.0
    assert torch.equal(first.scanner.b0_hz, other.scanner.b0_hz)
    _, redrawn = _condition(twin, coil_seed=2)
    assert not torch.equal(first.scanner.b0_hz, redrawn.scanner.b0_hz)


def test_a_tray_of_shim_magnets_takes_field_off_the_head():
    pytest.importorskip("spectramr_io.passive_shim")
    _, bare = _condition(_twin(_halbach()))
    _, shimmed = _condition(_twin(_halbach(shim={})))
    # Outside the fitted sphere, in the corners of the grid, the tray makes the field worse.
    size = bare.scanner.b0_hz.shape[-1]
    within = slice(3 * size // 8, 5 * size // 8)
    bare, shimmed = (c.scanner.b0_hz[within, within].std() for c in (bare, shimmed))
    assert shimmed < 0.1 * bare


def test_a_warmer_magnet_has_a_lower_field():
    _, cold = _condition(_twin(_halbach()))
    _, warm = _condition(_twin(_halbach(warmer_c=0.1)))
    shift = (warm.scanner.b0_hz - cold.scanner.b0_hz).mean()
    assert shift == pytest.approx(-42.577e6 * 0.05 * 1400e-6 * 0.1, rel=0.03)


def test_a_slab_has_a_map_per_partition_with_the_central_one_at_the_isocentre():
    _, slab = _condition(_twin(_halbach(), GRE, **SLAB))
    field = slab.scanner.b0_hz
    assert field.shape[0] == 4 and not torch.allclose(field[0], field[2], atol=0.1)
    _, one = _condition(_twin(_halbach()))
    torch.testing.assert_close(field[2], one.scanner.b0_hz, atol=1e-2, rtol=1e-4)


@pytest.mark.parametrize("slab", [False, True], ids=["slice", "slab"])
def test_a_shim_narrows_the_field_over_the_patient(slab):
    how = {"protocol": GRE, **SLAB} if slab else {}
    layers, off = _condition(_twin(_halbach(), **how))
    _, on = _condition(_twin(_halbach() | {"prescan": {"shim_order": 2}}, **how))
    pd = torch.stack([m.pd for m in layers]) if slab else layers.pd
    before, after = (c.scanner.b0_hz[pd > 0] for c in (off, on))
    assert after.std() < 0.7 * before.std() and abs(after.mean()) < 0.5


def test_the_shim_sees_the_field_that_the_tissue_carries():
    air = {"susceptibility": True, "susceptibility_shim": 0, "patient_field": "tissue"}
    twin = _twin({"prescan": {"shim_order": 0}}, **air)
    maps, condition = _condition(twin)
    total = condition.scanner.b0_hz + condition.carried
    assert condition.carried.any() and abs(total[maps.pd > 0].mean()) < 0.01


def test_the_flip_angle_and_the_gain_are_set_with_their_errors():
    low = {"b1_range": (0.8, 0.8), "digitiser": {"bits": 12}}
    maps, on = _condition(_twin(low | {"prescan": {"calibrate_flip": True}}))
    assert torch.as_tensor(on.scanner.b1_scale)[..., maps.pd > 0].mean() == pytest.approx(1.0)
    row = {"calibrate_flip": True, "flip_error": 0.1, "gain_error": 0.1}
    twin = _twin(low | {"prescan": row})
    (_, a), (_, b) = _condition(twin), _condition(twin, item_seed=6)
    assert a.digitiser.fill != b.digitiser.fill and a.scanner.digitiser is None
    assert not torch.equal(a.scanner.b1_scale, b.scanner.b1_scale)


@pytest.mark.parametrize("slab", [False, True], ids=["slice", "slab"])
def test_an_item_is_scanned_with_them(slab):
    how = {"protocol": GRE, **SLAB} if slab else {}
    seeds = {"protocol": "p", "patient_class": "brain/healthy", "preset": "a", "patient_seed": 3,
             "item_seed": 5, "coil_seed": 1}  # fmt: skip
    plain = _twin({"b0_axis": "x"}, **how).build(**seeds)["input"]
    item = _twin(_halbach() | {"prescan": {"shim_order": 1}}, **how).build(**seeds)["input"]
    assert item.shape == plain.shape and item.isfinite().all()
    assert (item - plain).norm() > 1e-3 * plain.norm()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_field_stays_on_the_device():
    scanner = _halbach() | {"prescan": {"shim_order": 2, "calibrate_flip": True}}
    host, device = (_condition(_twin(scanner, device=d))[1].scanner for d in ("cpu", "cuda"))
    assert device.b0_hz.is_cuda
    torch.testing.assert_close(device.b0_hz.cpu(), host.b0_hz, atol=1e-2, rtol=1e-3)
