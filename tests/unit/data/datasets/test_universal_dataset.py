"""UniversalMRIDataset sample metadata."""

from __future__ import annotations

import pytest

from spectramr.data.plane.datasets.universal import UniversalMRIDataset


class TestRefuseUnbuilt:
    """A one-sided build refuses the split it does not serve with the constructor's own check."""

    def test_raises_the_unapplied_normalization_refusal(self) -> None:
        with pytest.raises(ValueError, match="normalize_kspace=True but no transform"):
            UniversalMRIDataset.refuse_unbuilt(index=[], normalize_kspace=True, transform=None)

    def test_passes_what_the_constructor_accepts(self) -> None:
        assert UniversalMRIDataset.refuse_unbuilt(index=[], transform=object()) is None

    def test_an_argument_the_constructor_does_not_take_is_refused(self) -> None:
        with pytest.raises(TypeError):
            UniversalMRIDataset.refuse_unbuilt(index=[], not_a_knob=1)
