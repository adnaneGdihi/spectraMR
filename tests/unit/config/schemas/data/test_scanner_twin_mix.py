"""Which item kinds one run can mix."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema


def _config(item, mix, **extra):
    return ScannerTwinConfigSchema.model_validate(
        {
            "item": item, "item_mix": mix, "patients": ["brain/healthy"],
            "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}, "pdw": {"tr_ms": 4000, "te_ms": 15}},
            "protocol_of": {"brain": ["t1w", "pdw"]}, **extra,
        }
    )  # fmt: skip


def test_sessions_can_join_stacks():
    assert _config("stack", {"session": 0.5}, neighbor_slices=1).item_mix == {"session": 0.5}


@pytest.mark.parametrize(
    "item,mix,match",
    [
        ("session", {"scan": 0.5}, "a session run cannot read scan batches"),
        ("session", {"stack": 0.5}, "a session run cannot read stack batches"),
        ("scan", {"session": 0.5}, "a scan run cannot read session batches"),
        ("stack", {"volume": 0.5}, "a stack run cannot read volume batches"),
        ("stack", {}, "is not readable"),
        ("stack", {"session": 1.0}, "between 0 and 1"),
        ("stack", {"sessions": 0.5}, "Input should be"),
    ],
)
def test_other_mixes_are_refused_by_name(item, mix, match):
    extra = {"neighbor_slices": 1} if item == "stack" else {}
    with pytest.raises(ValueError, match=match):
        _config(item, mix, **extra)


def test_the_side_flag_is_not_a_config_knob():
    with pytest.raises(ValueError, match="drawn_side is set by item_mix"):
        _config("session", None, drawn_side=True)
