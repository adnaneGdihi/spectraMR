"""What ``scanner_twin.phase_encode_axis: -1`` refuses."""

from typing import Any

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema

ECHO = {"tr_ms": 500, "te_ms": 15}
BENT = {"snr0": {"brain": 9.0}, "errors": {"gradient_nonlinearity": {"x": {"x3-3xy2": 0.01}}}}


def _config(axis: int, **given: Any) -> ScannerTwinConfigSchema:
    block = {"patients": ["brain/healthy"], "protocols": {"t1w": ECHO}, "protocol_of": {"brain": ["t1w"]}}  # fmt: skip
    return ScannerTwinConfigSchema.model_validate({**block, "phase_encode_axis": axis, **given})


@pytest.mark.parametrize(
    "name, given",
    [
        ("diffusion_tensor", {"diffusion_tensor": True, "protocols": {"t1w": ECHO | {"te_ms": 90, "b_value": 800}}}),
        ("protocols.t1w.file", {"protocols": {"t1w": {"file": "some.seq"}}}),
        ("scanners.a.errors.gradient_nonlinearity", {"scanners": {"a": BENT}}),
        ("physiology", {"patients": ["heart/healthy"], "protocol_of": {"heart": ["t1w"]}, "physiology": {}}),
        ("blood_flow", {"patients": ["heart/healthy"], "protocol_of": {"heart": ["t1w"]}, "blood_flow": {}}),
    ],
)  # fmt: skip
def test_what_has_a_direction_of_its_own_is_refused(name, given):
    _config(-2, **given)
    with pytest.raises(ValueError, match=rf"phase_encode_axis: -1 .* scanner_twin\.{name}"):
        _config(-1, **given)
