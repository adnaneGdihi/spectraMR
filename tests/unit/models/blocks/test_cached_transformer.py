"""Reading a sequence in parts, with the cache, equals reading it at once with a causal mask."""

import pytest
import torch

from spectramr.models.blocks.cached_transformer import CachedDecoder


def test_parts_with_a_cache_equal_one_masked_pass():
    torch.manual_seed(0)
    net, x = CachedDecoder(16, 2, 4), torch.randn(2, 6, 16)
    part = torch.tensor([0, 0, 0, 1, 1, 2])
    whole, _ = net(x, part[None] <= part[:, None])
    cache, found = None, []
    for piece in x.split([3, 2, 1], dim=1):
        out, cache = net(piece, None, cache)
        found.append(out)
    torch.testing.assert_close(torch.cat(found, dim=1), whole)
    with pytest.raises(ValueError, match="multiple of heads"):
        CachedDecoder(10, 1, 4)
