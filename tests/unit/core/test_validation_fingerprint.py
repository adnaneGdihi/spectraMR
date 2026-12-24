"""Exact validation-input fingerprints (``core.validation_fingerprint``).

Planted violations (non-negotiable 15): one changed coefficient, a changed mask, a changed
shape and a reordered pass must each change the fingerprint; a changed recorded value must be
reported and a missing reference must not.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.core.validation_fingerprint import (
    FINGERPRINT_KEY,
    changed_fingerprints,
    combine_fingerprints,
    input_fingerprint,
    recorded_fingerprints,
)

pytestmark = pytest.mark.unit


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 8, 16, 16, generator=g)
    mask = (torch.rand(1, 1, 1, 16, generator=g) > 0.5).float()
    return x * mask, mask


def test_identical_inputs_give_identical_fingerprints() -> None:
    x, mask = _batch()
    assert input_fingerprint(x, mask) == input_fingerprint(x.clone(), mask.clone())


def test_one_changed_coefficient_changes_the_fingerprint() -> None:
    x, mask = _batch()
    y = x.clone()
    y[1, 3, 7, 2] = torch.nextafter(y[1, 3, 7, 2], torch.tensor(1e9))
    assert input_fingerprint(x, mask) != input_fingerprint(y, mask)


def test_a_changed_mask_changes_the_fingerprint() -> None:
    x, mask = _batch()
    other = mask.clone()
    other[..., 0] = 1.0 - other[..., 0]
    assert input_fingerprint(x, mask) != input_fingerprint(x, other)


def test_a_reshaped_input_changes_the_fingerprint() -> None:
    x, mask = _batch()
    assert input_fingerprint(x, mask) != input_fingerprint(x.reshape(4, 4, 16, 16), mask)


def test_complex_and_absent_tensors_are_fingerprinted() -> None:
    z = torch.randn(2, 4, 8, 8, dtype=torch.complex64)
    assert input_fingerprint(z, None) == input_fingerprint(z.clone(), None)
    assert input_fingerprint(z, None) != input_fingerprint(z * 1j, None)


def test_a_pass_fingerprint_follows_batch_order() -> None:
    assert combine_fingerprints(["a", "b"]) != combine_fingerprints(["b", "a"])


def _write_csv(path, rows) -> None:
    import csv

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["iteration", "acceleration_level", "heldout", FINGERPRINT_KEY]
        )
        writer.writeheader()
        writer.writerows(rows)


def test_the_last_recorded_pass_is_the_reference(tmp_path) -> None:
    csv_path = tmp_path / "cascade.csv"
    _write_csv(
        csv_path,
        [
            {
                "iteration": 7500,
                "acceleration_level": 8.0,
                "heldout": False,
                FINGERPRINT_KEY: "old",
            },
            {
                "iteration": 15000,
                "acceleration_level": 8.0,
                "heldout": False,
                FINGERPRINT_KEY: "new",
            },
            {
                "iteration": 15000,
                "acceleration_level": 8.0,
                "heldout": True,
                FINGERPRINT_KEY: "held",
            },
        ],
    )
    assert recorded_fingerprints(csv_path) == {(8.0, False): "new", (8.0, True): "held"}
    assert recorded_fingerprints(tmp_path / "absent.csv") == {}


def test_a_changed_rung_is_reported_and_a_missing_reference_is_not() -> None:
    recorded = {(8.0, False): "aaaa"}
    rows = [
        {"acceleration_level": 8.0, "heldout": False, FINGERPRINT_KEY: "bbbb"},
        {"acceleration_level": 32.0, "heldout": False, FINGERPRINT_KEY: "cccc"},
    ]
    assert changed_fingerprints(rows, recorded) == ["R=8: aaaa -> bbbb"]
    assert changed_fingerprints(rows[:1], {(8.0, False): "bbbb"}) == []


def test_a_legacy_csv_without_the_column_records_nothing(tmp_path) -> None:
    import csv

    csv_path = tmp_path / "legacy.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["iteration", "acceleration_level", "heldout"])
        writer.writeheader()
        writer.writerow({"iteration": 1, "acceleration_level": 8.0, "heldout": False})
    assert recorded_fingerprints(csv_path) == {}


def test_stamping_a_rung_costs_no_host_transfer(monkeypatch) -> None:
    """The checksum stays on the device; the pass pays one transfer when it is folded."""
    from spectramr.core.validation_fingerprint import input_checksum

    x, mask = _batch()
    calls = []
    for name in ("item", "tolist", "cpu", "__bool__", "__int__", "__index__"):
        original = getattr(torch.Tensor, name)

        def counted(self, *a, _o=original, _n=name, **k):
            calls.append(_n)
            return _o(self, *a, **k)

        monkeypatch.setattr(torch.Tensor, name, counted)
    input_checksum(x, mask)
    assert calls == []


def test_device_checksums_fold_like_their_hex_form() -> None:
    from spectramr.core.validation_fingerprint import input_checksum

    x, mask = _batch()
    sums = [input_checksum(x, mask), input_checksum(x * 2, mask)]
    assert combine_fingerprints(sums) == combine_fingerprints([f"{int(s):08x}" for s in sums])


def test_a_changed_scope_is_not_a_changed_input() -> None:
    from spectramr.core.validation_fingerprint import rescoped_fingerprints, scoped_fingerprint

    before = scoped_fingerprint("aaaa", world_size=1, n_batches=15)
    rows = [
        {
            "acceleration_level": 8.0,
            "heldout": False,
            FINGERPRINT_KEY: scoped_fingerprint("bbbb", world_size=2, n_batches=8),
        }
    ]
    assert changed_fingerprints(rows, {(8.0, False): before}) == []
    assert rescoped_fingerprints(rows, {(8.0, False): before}) == ["R=8: w1.b15 -> w2.b8"]
