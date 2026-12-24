"""Helpers of the dispersion Bloch autoencoder."""

import pytest
import torch

from spectramr.models.physics_ae.disp_bloch_ae_helpers import (
    _as_channel,
    _per_field_times,
    _softplus_positive,
)


def test_softplus_is_strictly_positive() -> None:
    assert bool((_softplus_positive(torch.tensor([-50.0, 0.0, 5.0])) > 0).all())


def test_per_field_times_validates_count_and_sign() -> None:
    assert _per_field_times("tr_s", [0.5, 1.0], 2) == (0.5, 1.0)
    with pytest.raises(ValueError, match="one positive time"):
        _per_field_times("tr_s", [0.5, -1.0], 2)
    with pytest.raises(ValueError, match=r"requires model_kwargs\.te_s"):
        _per_field_times("te_s", None, 2)


def test_as_channel_views_a_vector_as_bchw() -> None:
    like = torch.zeros(2, 3, 4, 4)
    assert _as_channel(torch.tensor([1.0, 2.0, 3.0]), like).shape == (1, 3, 1, 1)
