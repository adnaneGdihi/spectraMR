"""UniversalMRIDataset must not silently drop k-space normalization.

``data.normalize_kspace`` is honoured by ``KSpaceNormalizationTransform`` (built
by ``chain_plan.build_transform_chain``), not by the dataset or its subject builder --
both used to normalize as well, giving a double percentile divide and a double
log1p. See ``docs/kspace_normalization_ssot.rst``.
"""

from __future__ import annotations

import pytest

from spectramr.data.plane.datasets.universal import UniversalMRIDataset


def test_normalize_kspace_without_a_transform_raises() -> None:
    """No silent skip: nothing would apply the requested normalization."""
    with pytest.raises(ValueError, match="normalize_kspace=True but no transform"):
        UniversalMRIDataset(index=[], normalize_kspace=True, transform=None)


def test_normalize_kspace_with_a_transform_is_accepted() -> None:
    """A transform is present to apply it, so construction proceeds."""
    ds = UniversalMRIDataset(
        index=[], normalize_kspace=True, transform=lambda subject: subject
    )
    assert ds.normalize_kspace is True


def test_no_normalization_requested_needs_no_transform() -> None:
    ds = UniversalMRIDataset(index=[], normalize_kspace=False, transform=None)
    assert ds.normalize_kspace is False
