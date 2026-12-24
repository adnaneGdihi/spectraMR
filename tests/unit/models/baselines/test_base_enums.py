"""The baseline-adapter declaration enums and metaclass live in their own modules."""

from spectramr.models.baselines._base import BaselineAdapter
from spectramr.models.baselines._base_enums import (
    CoilHandling,
    FFTNorm,
    UpstreamLossFamily,
    ValidationMaskSource,
)
from spectramr.models.baselines._base_meta import _BaselineAdapterMeta


def test_enum_values_are_the_declared_strings() -> None:
    assert FFTNorm.ORTHO == "ortho"
    assert UpstreamLossFamily("l1") is UpstreamLossFamily.L1
    assert CoilHandling.RSS == "rss"
    assert ValidationMaskSource.OWN_LADDER == "own_ladder"


def test_the_adapter_base_uses_the_metaclass() -> None:
    assert type(BaselineAdapter) is _BaselineAdapterMeta
