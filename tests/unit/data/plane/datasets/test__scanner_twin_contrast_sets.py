"""Sessions whose contrasts differ from patient to patient: the drawn ones are the scans of the
complete session, the others are never simulated. SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_contrast_sets import kept_plays
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

SEEDS = {"patient_class": "brain/tumour", "preset": "nominal", "patient_seed": 7, "coil_seed": 9}
NAMES = ["t1w", "pdw", "t2w", "dwi"]
PROTOCOLS = {
    "t1w": {"tr_ms": 500, "te_ms": 15}, "pdw": {"tr_ms": 4000, "te_ms": 15},
    "t2w": {"tr_ms": 4000, "te_ms": 90, "matrix": 32},
    "dwi": {"tr_ms": 4000, "te_ms": 90, "b_value": 1000},
}  # fmt: skip
SETS = {"required": ["t1w"], "count": [1, 3]}


def _config(sets=SETS, **extra):
    block = {} if sets is None else {"contrast_sets": sets}
    return ScannerTwinConfigSchema.model_validate(
        {"item": "session", "matrix": 64, "patients": ["brain/tumour"], "protocols": PROTOCOLS,
         "protocol_of": {"brain": NAMES}, **block, **extra}
    )  # fmt: skip


def _plays():
    return [(name, 0, []) for name in NAMES]


def test_the_sets_follow_the_seed_and_keep_the_required():
    config = _config()
    drawn = [tuple(p[0] for p in kept_plays(config, "brain", s, _plays())) for s in range(200)]
    assert all("t1w" in d and 1 <= len(d) <= 3 for d in drawn)
    assert {len(d) for d in drawn} == {1, 2, 3} and len(set(drawn)) == 7
    assert drawn == [tuple(p[0] for p in kept_plays(config, "brain", s, _plays())) for s in range(200)]  # fmt: skip
    assert kept_plays(_config(sets=None), "brain", 3, _plays()) == _plays()


def test_a_drawn_contrast_is_the_scan_of_the_complete_session(monkeypatch):
    every = TwinScanner(_config(sets=None)).build("session", item_seed=2, **SEEDS)
    twin = TwinScanner(_config())
    scanned = []
    acquire = TwinScanner.acquire

    def spy(self, anatomy, protocol, *args, **kwargs):
        scanned.append(protocol)
        return acquire(self, anatomy, protocol, *args, **kwargs)

    monkeypatch.setattr(TwinScanner, "acquire", spy)
    some = next(
        item
        for seed in range(2, 40)
        if 0 < (item := twin.build("session", item_seed=2, **SEEDS))["contrast_present"].sum() < 4
    )
    held = some["contrast_present"].bool()
    assert sorted(scanned) == sorted(n for n, on in zip(NAMES, held.tolist(), strict=True) if on)
    ratio = every["scale"] / some["scale"]
    for key in ("observed_contrasts", "reference_contrasts", "contrast_kspace"):
        assert some[key].shape == every[key].shape and not some[key][~held].any(), key
        torch.testing.assert_close(some[key][held], every[key][held] * ratio)
    assert torch.equal(some["contrast_mask"][held], every["contrast_mask"][held])
    for name in ("t1_ms", "t2_ms", "adc", "lesion_mask"):
        assert torch.equal(some[name], every[name]), name
    # The protocol table does not depend on what was drawn: the samples of a batch share it.
    assert some["acquisition_params"] == every["acquisition_params"]


def test_the_table_of_a_played_session_does_not_depend_on_the_draw():
    scanners = {"nominal": {"snr0": {"brain": 12.0}, "concomitant": True}}
    every = TwinScanner(_config(sets=None, scanners=scanners)).build(
        "session", item_seed=2, **SEEDS
    )
    one = TwinScanner(_config({"count": [1, 1]}, scanners=scanners))
    some = one.build("session", item_seed=2, **SEEDS)
    assert int(some["contrast_present"].sum()) == 1
    assert some["acquisition_params"] == every["acquisition_params"]


def test_a_complete_session_has_no_presence_flag():
    assert "contrast_present" not in TwinScanner(_config(sets=None)).build(
        "session", item_seed=2, **SEEDS
    )


@pytest.mark.parametrize(
    "block,match",
    [
        ({"count": [3, 2]}, "needs 1 <= low"),
        ({"count": [1, 9]}, "above the 4 input"),
        ({"count": [1, 2], "required": ["flair"]}, "not input protocols"),
    ],
)
def test_what_no_session_can_hold_is_refused(block, match):
    with pytest.raises(ValueError, match=match):
        _config(sets=block)


def test_another_item_kind_does_not_read_it():
    with pytest.raises(ValueError, match="read by item: session"):
        _config(item="scan")
