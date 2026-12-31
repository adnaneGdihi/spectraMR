import pytest
import torch

from spectramr.models.multi_param.acquisition_embedding import AcquisitionEmbedding


def test_an_absent_contrast_has_a_zero_code_and_flag():
    emb = AcquisitionEmbedding(width=3)
    out = emb(torch.rand(2, 2, 12), torch.tensor([[1.0, 0.0], [0.0, 1.0]]), (4, 5))
    assert out.shape == (2, 8, 4, 5)
    assert out[0, 4:].abs().sum() == 0 and out[1, :4].abs().sum() == 0
    assert (out[0, 3] == 1).all() and (out[1, 7] == 1).all()


def test_each_contrast_is_coded_from_its_own_vector_only():
    emb = AcquisitionEmbedding()
    vec = torch.rand(1, 3, 12)
    other = vec.clone()
    other[0, 1] += 0.5
    a, b = emb(vec, None, (1, 1))[0, :, 0, 0], emb(other, None, (1, 1))[0, :, 0, 0]
    assert torch.equal(a[:5], b[:5]) and torch.equal(a[10:], b[10:])
    assert not torch.equal(a[5:10], b[5:10])


def test_a_wrong_width_raises():
    with pytest.raises(ValueError, match="12"):
        AcquisitionEmbedding()(torch.rand(1, 2, 11), None, (2, 2))


def test_extras_widen_the_vector_and_the_old_width_is_then_refused():
    embed = AcquisitionEmbedding(extras=2)
    out = embed(torch.ones(1, 3, 14), None, (4, 4))
    assert out.shape == (1, 3 * (embed.width + 1), 4, 4)
    with pytest.raises(ValueError, match="14"):
        embed(torch.ones(1, 3, 12), None, (4, 4))
