"""Host-to-device copy and the per-seed shuffle of the dynamic-mask step."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.seeding import seeded_randperm
from spectramr.models.diffusion.kspace_process import process_forward


def test_a_cpu_target_takes_a_plain_copy_without_pinning(monkeypatch):
    def _no_pin(self):
        raise AssertionError("a CPU target must not pin")

    monkeypatch.setattr(torch.Tensor, "pin_memory", _no_pin)
    host = torch.arange(6)
    assert torch.equal(process_forward._to_device(host, torch.device("cpu")), host)


def test_an_unknown_device_type_raises_rather_than_copying():
    with pytest.raises(ValueError, match="no device backend"):
        process_forward._to_device(torch.arange(3), torch.device("meta"))


@pytest.mark.parametrize(("n", "seed"), [(17, 0), (256, 12345), (368, 2**31 - 2)])
def test_the_per_seed_shuffle_matches_torch_randperm_bitwise(n, seed):
    reference = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    drawn = seeded_randperm(n, seed)
    assert drawn.dtype == reference.dtype
    assert torch.equal(drawn, reference)
