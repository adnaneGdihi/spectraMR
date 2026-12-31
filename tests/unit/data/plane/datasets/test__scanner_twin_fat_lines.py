"""Fat with the lines of its spectrum in an item. SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.fat_spectrum", reason="needs a spectramr_io with the fat lines")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_record import optional_facts

SE = {"tr_ms": 500, "te_ms": 20, "ideal_spoiling": True}
GRE = {"family": "gradient_echo", "tr_ms": 100, "te_ms": 8, "flip_deg": 20, "ideal_spoiling": True}
PULSE = {"flip_deg": 90, "pulse_ms": 10}
SLAB = {"item": "volume", "volume": {"partitions": 4, "slice_mm": 6.0}}


def _twin(protocol, on, device="cpu", item=None, **twin):
    preset = {"snr0": {"brain": 1e7}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": (1.0, 1.0)}
    config = ScannerTwinConfigSchema(
        matrix=32, patients=["brain/healthy"], protocols={"p": protocol}, protocol_of={"brain": ["p"]},
        scanners={"a": preset}, fat_spectrum=on, **(item or {}), **twin,
    )  # fmt: skip
    found = TwinScanner.for_item(config, serves_kspace=False)
    found.device = torch.device(device)
    return found


def _scan(twin):
    if twin.config.volume is None:
        maps, layers = twin.render("brain/healthy", 3, None, "a"), None
    else:
        maps = twin.volume("brain/healthy", 3, None, "a")
        layers = maps
    gen, [(_, noise, lines)] = twin.plays("brain", "p", "a", 5)
    middle = maps if layers is None else layers[2]
    condition = twin.condition(gen, middle, "a", "brain", 1, layers=layers)
    return twin.acquire("brain", "p", maps, condition, lines, noise)


def _off(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize(
    ("protocol", "item"),
    [(SE, None), (GRE, None), (GRE | {"dummies": 200}, SLAB), (GRE, SLAB | {"volume": SLAB["volume"] | {"imaging": "engine"}})],
)  # fmt: skip
def test_the_lines_move_the_fat_of_input_and_target(protocol, item):
    one, six = (_scan(_twin(protocol, on, item=item)) for on in (False, True))
    assert _off(six.measured, six.reference) < 1e-3
    assert 0.02 < _off(six.reference, one.reference) < 0.6
    # The lines share the signal of fat, so the centre of a spin echo, where they agree, holds.
    if protocol is SE:
        k = tuple(n // 2 for n in one.reference.shape[1:])
        assert _off(six.reference[(slice(None), *k)], one.reference[(slice(None), *k)]) < 0.05


def test_a_fat_pulse_leaves_the_line_beside_water():
    def fat(on, suppress):
        row = GRE | ({"fat_suppression": PULSE} if suppress else {})
        return _scan(_twin(row, on)).reference

    lost = [(fat(on, True) - fat(on, False)).norm() for on in (False, True)]
    assert lost[1] < 0.98 * lost[0]


def test_the_record_lists_the_lines_only_when_they_are_played():
    on, off = (_twin(SE, v) for v in (True, False))
    rows = optional_facts(on.config, on)["fat_spectrum"]
    assert len(rows) == 6 and sum(row[1] for row in rows.values()) == pytest.approx(1)
    assert "fat_spectrum" not in optional_facts(off.config, off)


@pytest.mark.parametrize(
    ("more", "message"),
    [
        ({"item": "volume", "volume": {}, "blood_flow": {}}, "blood_flow"),
        ({"physiology": {"heartbeat": False}}, "physiology"),
    ],
)
def test_what_draws_the_patient_again_is_refused(more, message):
    base = {"patients": ["abdomen/healthy"], "protocols": {"p": GRE}, "protocol_of": {"abdomen": ["p"]},
            "scanners": {"a": {"snr0": {"abdomen": 9}}}, "fat_spectrum": True}  # fmt: skip
    with pytest.raises(ValueError, match=f"fat_spectrum is not simulated with {message}"):
        ScannerTwinConfigSchema.model_validate(base | more)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_serves_the_same_scan():
    want, got = (_scan(_twin(GRE, True, device=d)).reference.cpu() for d in ("cpu", "cuda"))
    assert _off(got, want) < 1e-3
