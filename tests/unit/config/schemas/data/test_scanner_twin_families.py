"""The table of the further sequence families and what ``protocols.*.sequence`` refuses."""

from typing import get_args

import pytest

pytest.importorskip(
    "spectramr_io.sequence_sampling", reason="needs a spectramr_io with the further families"
)

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_families import FAMILY_ROWS, UNSERVED, thinned
from spectramr.config.schemas.data.scanner_twin_options import options_set, stated
from spectramr.config.schemas.data.scanner_twin_protocol import ScannerTwinProtocolSchema

GRE = {"family": "gradient_echo", "tr_ms": 100, "te_ms": 8, "flip_deg": 20}
STEAM = {"family": "steam", "tr_ms": 900, "te_ms": 50, "sequence": {"tm_ms": 90}}
MOLLI = {"family": "molli", "tr_ms": 6, "sequence": {"rr_ms": 900, "trigger_delay_ms": 600}}


def _config(protocol, scanner=None, **twin):
    base = {
        "matrix": 32, "field_t": 3.0, "patients": ["brain/healthy"], "protocols": {"p": protocol},
        "protocol_of": {"brain": ["p"]},
        "scanners": {"a": {"snr0": {"brain": 9}, "acceleration": 1.0} | (scanner or {})},
    }  # fmt: skip
    return ScannerTwinConfigSchema.model_validate(base | twin)


def test_every_family_of_the_library_is_offered_or_refused_with_a_reason():
    from spectramr_io.sequence_library import families

    offered = set(get_args(ScannerTwinProtocolSchema.model_fields["family"].annotation))
    left = set(families()) - offered - set(UNSERVED)
    assert not {name for name in left if not name.startswith("multislice")}
    assert set(FAMILY_ROWS) <= offered and not offered & set(UNSERVED)


@pytest.mark.parametrize(
    ("protocol", "more", "message"),
    [
        ({"family": "vessel_encoded_labelling"}, {}, "not of single vessels"),
        ({"family": "velocity_selective_labelling"}, {}, "not one of velocity"),
        (GRE | {"image": 1}, {}, "has one image"),
        (GRE | {"sequence": {"partitions": 8}}, {}, "set by volume.partitions"),
        (GRE | {"sequence": {"bends": 8}}, {}, r"no option \['bends'\]"),
        (GRE | {"sequence": {"dummies": 8}}, {}, "settings of the protocol itself"),
        (STEAM | {"sequence": {"tm_ms": 90, "te_ms": 9}}, {}, "stand in the protocol too"),
        ({"file": "a.seq", "sequence": {"acceleration": 2}}, {}, "own sequence"),
        (STEAM | {"flip_deg": 30}, {}, r"does not read \['flip_deg'\]"),
        (STEAM, {"ivim": {}}, "not the stimulated echo"),
        (STEAM, {"item": "volume", "volume": {"imaging": "engine"}}, "not by volume"),
        ({"family": "ultrashort_echo", "tr_ms": 9, "flip_deg": 9}, {}, "needs pulses"),
        ({"family": "pseudo_continuous_labelling", "te_ms": 40, "pulses": {}}, {}, "needs asl"),
        (MOLLI | {"ideal_spoiling": True}, {}, "does not read"),
        (MOLLI, {"patients": ["heart/healthy"], "protocol_of": {"heart": ["p"]}, "physiology": {},
                 "scanners": {"a": {"snr0": {"heart": 9}}}}, "beats every rr_ms"),
        (GRE | {"sequence": {"acceleration": 2}}, {"scanner": {"acceleration": 2.0}}, "undersamples by its own"),
    ],
)  # fmt: skip
def test_what_has_no_item_is_refused(protocol, more, message):
    with pytest.raises(ValueError, match=message):
        _config(protocol, **more)


def test_the_thinned_input_is_an_undersampling_to_correct():
    row = GRE | {"sequence": {"partial_fourier": 0.75, "acceleration": 2}}
    with pytest.raises(ValueError, match="undersampling"):
        _config(row, corrects=["noise"])
    config = _config(row, corrects=["noise", "undersampling"])
    protocol = config.protocols["p"]
    assert thinned(protocol) == ["partial_fourier", "acceleration"]
    assert options_set(protocol, "sequence") == {"sequence": row["sequence"]}
    assert protocol.options(whole=True) == ScannerTwinProtocolSchema(**GRE).options()


def test_an_option_left_off_is_not_stated():
    row = stated(_config(GRE))["protocols"]["p"]
    assert not {"sequence", "image", "pulses"} & set(row)
