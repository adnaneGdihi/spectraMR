"""Unit tests for bidirectional ContrastAwarePairedDataset.

Tests the swap mechanism in ContrastAwareSubjectBuilder.build() and
the bidirectional_mode / allow_unpaired flags in ContrastAwarePairedDataset.
All tests run without real NIfTI files by mocking the IO layer.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from spectramr.data.index.contrast_records import ContrastConfig
from spectramr.data.plane.datasets.contrast_aware import ContrastAwarePairedDataset

# The IOStrategyFactory is imported inside ContrastAwareSubjectBuilder.__init__
# from spectramr.data.io_strategies, so we must patch it at the *source* location.
_IO_FACTORY_PATCH = "spectramr.data.io_strategies.IOStrategyFactory.get"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ulf_config():
    return ContrastConfig(name="ULF_64mT", normalization="percentile", percentile=99.5)


@pytest.fixture
def hf_config():
    return ContrastConfig(name="HF_3T", normalization="percentile", percentile=99.5)


def _fake_loader(path: str) -> torch.Tensor:
    """Return deterministic fake tensor whose values encode the path."""
    seed = hash(path) % 1000
    torch.manual_seed(seed)
    return torch.rand(1, 16, 16, 8)


def _mock_io():
    """Create a mock IO strategy whose .load() calls _fake_loader."""
    io = MagicMock()
    io.load.side_effect = _fake_loader
    return io


# ---------------------------------------------------------------------------
# ContrastAwareSubjectBuilder.build() — swap param
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# ContrastAwarePairedDataset — bidirectional_mode / allow_unpaired
# ---------------------------------------------------------------------------


def _make_index(n_paired: int, n_unpaired: int) -> list[dict]:
    idx = []
    for i in range(n_paired):
        idx.append(
            {
                "primary_path": f"/data/ulf_{i}.nii.gz",
                "target_path": f"/data/hf_{i}.nii.gz",
                "file_id": f"paired_{i}",
                "pairing_status": "paired",
            }
        )
    for j in range(n_unpaired):
        idx.append(
            {
                "primary_path": f"/data/ulf_un_{j}.nii.gz",
                "target_path": None,
                "file_id": f"unpaired_{j}",
                "pairing_status": "unpaired_ulf",
            }
        )
    return idx


class TestContrastAwarePairedDataset:
    @patch(_IO_FACTORY_PATCH)
    def test_default_mode_is_ulf_to_hf(self, mock_get, ulf_config, hf_config):
        mock_get.return_value = _mock_io()

        ds = ContrastAwarePairedDataset(
            index=_make_index(2, 0),
            input_contrast=ulf_config,
            target_contrast=hf_config,
            bidirectional_mode="ulf_to_hf",
            allow_unpaired=False,
        )
        assert ds._swap is False

    @patch(_IO_FACTORY_PATCH)
    def test_hf_to_ulf_sets_swap_flag(self, mock_get, ulf_config, hf_config):
        mock_get.return_value = _mock_io()

        ds = ContrastAwarePairedDataset(
            index=_make_index(2, 0),
            input_contrast=ulf_config,
            target_contrast=hf_config,
            bidirectional_mode="hf_to_ulf",
            allow_unpaired=False,
        )
        assert ds._swap is True

    @patch(_IO_FACTORY_PATCH)
    def test_unknown_bidirectional_mode_raises_value_error(self, mock_get, ulf_config, hf_config):
        """A mis-typed bidirectional_mode must raise (NN#3, pitfall #9).

        Previously any unknown value (e.g. 'bad_mode', 'auto') silently mapped
        to swap=False — the ulf_to_hf direction — corrupting training pairs.
        """
        mock_get.return_value = _mock_io()

        with pytest.raises(ValueError, match="bidirectional_mode"):
            ContrastAwarePairedDataset(
                index=_make_index(2, 0),
                input_contrast=ulf_config,
                target_contrast=hf_config,
                bidirectional_mode="bad_mode",
                allow_unpaired=False,
            )

    @pytest.mark.parametrize("mode", ["hf_to_hf", "ulf_to_ulf"])
    @patch(_IO_FACTORY_PATCH)
    def test_autoencode_modes_raise_not_implemented(self, mock_get, ulf_config, hf_config, mode):
        """Single-field autoencode modes are honored only on the nifti_paired
        path; this two-file dataset has no self-supervised branch, so it must
        raise NotImplementedError rather than silently run as ulf_to_hf."""
        mock_get.return_value = _mock_io()

        with pytest.raises(NotImplementedError, match="nifti_paired"):
            ContrastAwarePairedDataset(
                index=_make_index(2, 0),
                input_contrast=ulf_config,
                target_contrast=hf_config,
                bidirectional_mode=mode,
                allow_unpaired=False,
            )

    @patch(_IO_FACTORY_PATCH)
    def test_len_includes_unpaired_when_allowed(self, mock_get, ulf_config, hf_config):
        mock_get.return_value = _mock_io()

        index = _make_index(n_paired=3, n_unpaired=2)
        ds = ContrastAwarePairedDataset(
            index=index,
            input_contrast=ulf_config,
            target_contrast=hf_config,
            allow_unpaired=True,
        )
        assert len(ds) == 5
