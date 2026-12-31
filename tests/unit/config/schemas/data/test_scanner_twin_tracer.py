"""``data.scanner_twin.tracer``: what ``item: tracer`` takes and refuses. SIMULATED."""

import copy
from typing import Any

import pytest

pytest.importorskip("spectramr_io.perfusion_kinetics", reason="needs a spectramr_io with a bolus")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_task import degradations
from spectramr.config.schemas.data.scanner_twin_tracer import TRACER_MAPS, image_times_s

EPI = {"family": "echo_planar", "tr_ms": 1500, "te_ms": 40, "flip_deg": 60}
BOLUS = {"kind": "bolus", "images": 20}
DELAYS = {"kind": "labelled_blood", "delays_s": [0.5, 1.5]}


def twin(agent, *, protocol=None, scanner=None, patients=("brain/healthy",), block=None, **over):
    anatomies = {p.split("/")[0] for p in patients}
    row: dict[str, Any] = {
        "item": "tracer", "matrix": 32, "patients": list(patients),
        "protocols": {"p": EPI | (protocol or {})}, "protocol_of": {a: ["p"] for a in anatomies},
        "scanners": {"a": {"snr0": dict.fromkeys(anatomies, 100.0)} | (scanner or {})},
        "tracer": {"agent": agent} | (block or {}), **over,
    }  # fmt: skip
    return ScannerTwinConfigSchema(**copy.deepcopy(row))


def test_an_agent_gives_the_images():
    assert twin(BOLUS).tracer.agent.images == 20
    assert twin(DELAYS, protocol={"tr_ms": 4500}).tracer.agent.images == 4


def test_the_images_of_a_bolus_follow_each_other():
    config = twin(BOLUS)
    times = image_times_s(config, config.protocols["p"])
    assert times[0] == pytest.approx(0.04)
    assert times[1] - times[0] == pytest.approx(1.5)
    lines = {"family": "gradient_echo", "tr_ms": 50, "te_ms": 20}
    slow = twin(BOLUS, protocol=lines)
    times = image_times_s(slow, slow.protocols["p"])
    assert times[1] - times[0] == pytest.approx(32 * 0.05)


def test_a_map_has_none_of_the_errors_of_the_scanner():
    for target, held in (("series", ["b0"]), ("cbf", [])):
        config = twin(
            BOLUS, block={"target": target}, scanner={"b0_hz_max": 20.0, "b1_range": [1, 1]}
        )
        found = degradations(config, config.scanners["a"])
        assert [n for n in found["input_and_target"] if n == "b0"] == held


@pytest.mark.parametrize(
    ("message", "given"),
    [
        ("known in a brain only", {"patients": ("knee/healthy",)}),
        ("cbv is defined by agent.kind: bolus",
         {"agent": DELAYS, "block": {"target": "cbv"}, "protocol": {"tr_ms": 4500}}),
        ("before the bolus peaks", {"agent": BOLUS | {"images": 5}}),
        ("does not hold the label", {"agent": DELAYS}),
        ("starts anew in each scan", {"scanner": {"errors": {"motion": {"kind": "drift"}}}}),
        ("are no tissues", {"agent": BOLUS | {"cbf": {"liver_of_a_dog": 3.0}}}),
        ("a blood T1 is held for", {"agent": DELAYS, "protocol": {"tr_ms": 4500}, "field_t": 0.55}),
        ("file|averages is read by item", {"protocol": {"averages": 2}}),
    ],
)  # fmt: skip
def test_what_the_images_do_not_hold_is_refused(message, given):
    given = {"agent": BOLUS} | given
    with pytest.raises(ValueError, match=message):
        twin(given.pop("agent"), **given)


def test_every_map_loads_with_each_agent_that_defines_it():
    agents = {"bolus": BOLUS, "labelled_blood": DELAYS}
    timing = {"bolus": {}, "labelled_blood": {"tr_ms": 5000}}
    for name, row in TRACER_MAPS.items():
        for kind in row.kinds:
            config = twin(agents[kind], protocol=timing[kind], block={"target": name})
            assert config.tracer.target == name
