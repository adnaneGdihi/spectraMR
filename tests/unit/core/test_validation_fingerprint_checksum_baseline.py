"""Characterization (SPEC-LIFECYCLE-001 X5): ``_checksum`` reads float32 bit patterns."""

import torch

from spectramr.core.validation_fingerprint import _checksum


def test_a_float32_change_is_seen() -> None:
    x = torch.zeros(8)
    y = x.clone()
    y[3] = 1e-3
    assert int(_checksum(x)) != int(_checksum(y))


def test_a_float64_change_below_float32_resolution_is_unseen() -> None:
    """Documented limit (rev2 X5 caveat): the downcast hides a 1e-12 float64 edit."""
    x = torch.ones(8, dtype=torch.float64)
    y = x.clone()
    y[3] += 1e-12
    assert not torch.equal(x, y)
    assert int(_checksum(x)) == int(_checksum(y))


def test_complex_tensors_are_checksummed_through_their_real_view() -> None:
    z = torch.complex(torch.ones(4), torch.zeros(4))
    assert int(_checksum(z)) == int(_checksum(torch.view_as_real(z)))
