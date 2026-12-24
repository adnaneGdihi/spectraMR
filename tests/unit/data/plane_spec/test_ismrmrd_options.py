"""The ``ismrmrd_kspace`` route's options from config alone: the source reads ``include``,
``im_size`` (only when declared), ``trajectory_scale`` (each a value or ``reconspace``) and
``paired_trajectory``; the density compensation goes to the adjoint head; a disabled block is
refused as the owner refuses it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data import IsmrmrdConfigSchema
from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.plane_spec.ismrmrd_options import (
    FAMILY,
    enabled,
    ismrmrd_block,
    ismrmrd_options,
    ismrmrd_split,
)
from spectramr.data.precision import PrecisionPlan, precision_options

SINGLE = PrecisionPlan(mode="single")


def test_the_options_carry_the_source_and_head_knobs_in_order():
    block = IsmrmrdConfigSchema(
        enabled=True,
        im_size=[190, 230],
        density_compensation="radial",
        trajectory_scale=3.0,
        emit_paired_trajectory=True,
        nominal_file_glob="*nominal*",
        include=["noise"],
    )
    assert ismrmrd_options(block, SINGLE) == [
        ("include", ["noise"]),
        ("im_size", [190, 230]),
        ("trajectory_scale", 3.0),
        ("paired_trajectory", True),
        ("head.NufftAdjointRecon.density_compensation", "radial"),
        *precision_options(SINGLE),
    ]


def test_reconspace_reaches_the_source_as_text_and_an_unknown_word_is_refused_by_the_schema():
    block = IsmrmrdConfigSchema(enabled=True, im_size="reconspace", trajectory_scale="reconspace")
    options = dict(ismrmrd_options(block, SINGLE))
    assert (options["im_size"], options["trajectory_scale"]) == ("reconspace", "reconspace")
    for bad in ({"im_size": "encoded"}, {"trajectory_scale": "radians"}):
        with pytest.raises(ValueError):
            IsmrmrdConfigSchema(enabled=True, **bad)


def test_an_undeclared_im_size_is_not_sent():
    names = [k for k, _ in ismrmrd_options(IsmrmrdConfigSchema(enabled=True), SINGLE)]
    assert "im_size" not in names


def test_the_split_gives_every_role_the_same_options():
    block = IsmrmrdConfigSchema(enabled=True, im_size="reconspace", trajectory_scale="reconspace")
    data = SimpleNamespace(ismrmrd=block)
    train = ismrmrd_split(data, validation=False, precision=SINGLE)
    assert train == ismrmrd_split(data, validation=True, precision=SINGLE)
    assert train[0] == FAMILY == "ismrmrd"


@pytest.mark.parametrize("scale", [6.2831853, None])
def test_a_numeric_trajectory_scale_is_refused_at_plan_time_naming_reconspace(scale):
    # The vf_35 arms' 2*pi, and the schema default an arm gets by not declaring one.
    kw = {} if scale is None else {"trajectory_scale": scale}
    data = SimpleNamespace(ismrmrd=IsmrmrdConfigSchema(enabled=True, im_size=[190, 230], **kw))
    with pytest.raises(PlaneRefused, match="declare trajectory_scale: reconspace and im_size: reconspace"):
        ismrmrd_split(data, validation=False, precision=SINGLE)


def test_a_disabled_or_absent_block_is_refused():
    with pytest.raises(ValueError, match="enabled=true"):
        ismrmrd_block(SimpleNamespace(ismrmrd=IsmrmrdConfigSchema()))
    with pytest.raises(ValueError, match="enabled=true"):
        ismrmrd_block(SimpleNamespace())
    with pytest.raises(ValueError, match="enabled=true"):
        enabled(None)
