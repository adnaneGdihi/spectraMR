"""SPEC-LIFECYCLE-001 C1-C4, F5: the consolidation config blocks (frozen, closed, bounded)."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.checkpoint_ops import consolidation as c

SEL = c.SelectionSchema(metric="psnr")


def test_blocks_are_frozen_and_forbid_extras():
    for cls, kw in (
        (c.SelectionSchema, {"metric": "psnr"}),
        (c.BarrierSchema, {}),
        (c.EmaSelectSchema, {"selection": SEL}),
        (c.SwaSchema, {"last_k": 2, "selection": SEL}),
        (c.SoupSchema, {"selection": SEL}),
        (c.ModeConnectivitySchema, {"selection": SEL}),
        (c.FisherSchema, {"num_samples": 1}),
    ):
        obj = cls(**kw)
        with pytest.raises(ValidationError):
            setattr(obj, next(iter(cls.model_fields)), None)
        with pytest.raises(ValidationError):
            cls(**kw, unknown_knob=1)


@pytest.mark.parametrize(
    ("cls", "kw"),
    [
        (c.SwaSchema, {"last_k": 1, "selection": SEL}),
        (c.SoupSchema, {"selection": SEL, "last_k": 1}),
        (c.BarrierSchema, {"grid_points": 2}),
        (c.BarrierSchema, {"max_relative": 0.0}),
        (c.FisherSchema, {"num_samples": 0}),
        (c.FisherSchema, {"num_samples": 1, "likelihood": "poisson"}),
        (c.SwaSchema, {"last_k": 3, "selection": SEL, "bn_recompute_batches": 0}),
    ],
)
def test_out_of_range_values_raise(cls, kw):
    with pytest.raises(ValidationError):
        cls(**kw)


def test_defaults_match_the_design():
    barrier = c.BarrierSchema()
    assert (barrier.grid_points, barrier.max_relative, barrier.num_batches) == (5, 0.1, None)
    soup = c.SoupSchema(selection=SEL)
    assert soup.extra_checkpoints == () and soup.last_k is None
