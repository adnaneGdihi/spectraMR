"""Tests for ``spectramr.data.plane_spec.coil_plan``: one decider for loader and chain coils."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.physics import CoilProcessingConfig
from spectramr.data.plane_spec.coil_plan import (
    coil_mode_of,
    coil_plan_of,
    resolve_coil_plan,
    unknown_coil_mode_error,
)


def _block(combine="none", domain="kspace", channels="complex", compression="none"):
    return CoilProcessingConfig(
        compression={"method": compression},
        combine={"method": combine},
        output={"domain": domain, "channels": channels},
    )


def _plan(mode="none", block=None, *, acceleration=1, keep="off", twin=False):
    return resolve_coil_plan(
        mode=mode,
        block=block,
        num_virtual_coils=4,
        calibration_lines=None,
        acceleration=acceleration,
        trajectory_type="cartesian",
        digital_twin_on=twin,
        keep_measurement=keep,
    )


def test_the_unknown_mode_error_names_the_schema_set() -> None:
    message = str(unknown_coil_mode_error("bogus"))
    assert "Unknown coil_processing_mode: 'bogus'" in message and "'rss_image'" in message


def test_a_mode_the_block_does_not_derive_is_refused() -> None:
    with pytest.raises(ValueError, match=r"disagrees with physics\.coil_processing"):
        _plan("none", _block(channels="real_interleaved"))


def test_the_block_derives_the_mode_the_loader_obeys() -> None:
    block = _block(channels="real_interleaved")
    plan = _plan("flatten", block)
    assert (plan.block_mode, plan.loader_mode("kspace")) == ("flatten", "flatten")
    assert plan.loader_reads_block("kspace")
    assert plan.acting("kspace") == "loader"


@pytest.mark.parametrize(
    ("route", "acceleration", "keep", "served", "handed", "acting"),
    [
        ("kspace", 1, "off", "rss_image", True, "loader"),
        ("kspace", 4, "off", "flatten", False, "both"),
        ("kspace", 1, "acquired", "flatten", False, "both"),
        ("m4raw", 1, "off", "none", False, "chain"),
        ("m4raw", 4, "off", "none", False, "chain"),
        ("nifti_paired", 4, "off", None, False, "chain"),
    ],
)
def test_rss_image_is_handed_to_the_chain_when_it_combines_after_the_mask(
    route, acceleration, keep, served, handed, acting
) -> None:
    plan = _plan(
        "rss_image", _block("rss", "image", "magnitude"), acceleration=acceleration, keep=keep
    )
    assert plan.loader_mode(route) == served
    assert plan.loader_reads_block(route) == handed
    assert plan.acting(route) == acting


def test_a_twin_takes_the_mask_slot_so_the_combine_does_not_wait() -> None:
    assert not _plan("rss_image", acceleration=4, twin=True).combine_after_mask


def test_m4raw_is_never_resolved_to_flatten() -> None:
    with pytest.raises(ValueError, match="'flatten' on the M4Raw route"):
        _plan("flatten").loader_mode("m4raw")


def test_svd_is_chain_owned_and_a_complex_svd_block_is_refused_by_the_loader() -> None:
    assert _plan("svd").chain_compresses
    plan = _plan("svd", _block(compression="svd"))
    assert plan.block_mode is None and plan.loader_mode("kspace") == "svd"
    assert plan.acting("kspace") == "loader_refuses"


def test_a_block_with_no_mode_off_the_loader_routes_is_a_description() -> None:
    plan = _plan("none", _block(domain="image", channels="real_interleaved"))
    assert plan.description_only("oracle_bssfp") and not plan.description_only("kspace")
    assert plan.acting("oracle_bssfp") == "neither"


def test_a_mode_only_arm_reports_the_mode_as_its_source() -> None:
    record = _plan("rss").provenance("nifti_paired")
    assert record["source"] == "data.coils.processing_mode"
    assert record["block"] == {
        "compression": "none",
        "combine": "rss",
        "domain": "kspace",
        "channels": "real_interleaved",
    }
    assert (record["loader_mode"], record["acting"]) == (None, "neither")


def test_provenance_states_declared_against_derived() -> None:
    record = _plan("magnitude", _block("rss", "source", "magnitude")).provenance("mrixfields")
    assert record["source"] == "physics.coil_processing"
    assert (record["derived_mode"], record["block_mode"]) == ("magnitude", "magnitude")
    assert not record["description_only"] and not record["loader_reads_block"]


def test_a_loaded_run_carries_its_mode_and_block_axes() -> None:
    data = SimpleNamespace(coils=SimpleNamespace(processing_mode="rss_image"))
    plan = coil_plan_of(data, SimpleNamespace(coil_processing=_block("rss", "image", "magnitude")))
    assert (plan.mode, plan.axes, plan.block_declared) == (
        "rss_image",
        ("none", "rss", "image", "magnitude"),
        True,
    )
    assert plan.output_domain_declared


def test_a_plan_read_from_settings_refuses_the_rss_image_hand_off_question() -> None:
    plan = coil_plan_of({"coils": {"processing_mode": "rss_image"}})
    assert plan.loader_mode("m4raw") == "none"
    with pytest.raises(ValueError, match=r"TransformChainConfig\.coil_plan"):
        plan.loader_mode("kspace")


def test_the_svd_leaves_come_from_the_block() -> None:
    block = CoilProcessingConfig(
        compression={"method": "svd", "num_virtual_coils": 6, "calibration_lines": 24},
        output={"channels": "real_interleaved"},
    )
    data = SimpleNamespace(coils=SimpleNamespace(processing_mode="svd", num_virtual_coils=4))
    plan = coil_plan_of(data, SimpleNamespace(coil_processing=block))
    assert (plan.num_virtual_coils, plan.calibration_lines) == (6, 24)


def test_the_mode_reader_keeps_the_callers_default() -> None:
    assert coil_mode_of(SimpleNamespace(), "none") == "none"
    assert coil_mode_of(None) is None
    assert coil_mode_of({"coil_processing_mode": "rss"}) == "rss"  # a dumped legacy config
