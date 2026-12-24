"""A loader chain lifts held data to compute once at entry and narrows it once at exit."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.batch_fields import PAIR_MARKER
from spectramr.data.chain.chain_compose import _compose_copying_once
from spectramr.data.collation.precision_guard import check_batch_precision
from spectramr.data.precision import PrecisionPlan, configure_precision

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _reset():
    yield
    configure_precision(PrecisionPlan())


class _Seen(tio.Transform):
    """Records the dtype of every entry, and writes a ``target`` made at compute."""

    def __init__(self, seen: dict, make_target: bool = False) -> None:
        super().__init__()
        self.seen, self.make_target = seen, make_target

    def apply_transform(self, subject):
        for key, value in subject.items():
            data = value.data if isinstance(value, tio.Image) else value
            if isinstance(data, torch.Tensor):
                self.seen[key] = data.dtype
        if self.make_target:
            subject["target"] = tio.ScalarImage(tensor=subject["input"].data * 2)
        return subject


def _subject(dtype: torch.dtype) -> tio.Subject:
    g = torch.Generator().manual_seed(0)
    image = torch.rand((1, 8, 8, 2), generator=g)
    return tio.Subject(
        input=tio.ScalarImage(tensor=image.to(dtype)),
        kspace=tio.ScalarImage(tensor=torch.complex(image, image.flip(1))),
        mask=tio.LabelMap(tensor=(image > 0.5).float()),
    )


def _run(plan: PrecisionPlan, dtype: torch.dtype, make_target: bool = False):
    configure_precision(plan)
    seen: dict = {}
    out = _compose_copying_once([_Seen(seen, make_target)])(_subject(dtype))
    return seen, out


def test_default_plan_casts_nothing_and_is_bit_identical() -> None:
    seen, out = _run(PrecisionPlan(), torch.float32)
    reference = _subject(torch.float32)
    assert seen == {"input": torch.float32, "kspace": torch.complex64, "mask": torch.float32}
    for key in ("input", "kspace", "mask"):
        assert torch.equal(out[key].data, reference[key].data)
        assert out[key].data.dtype == reference[key].data.dtype


def test_half_is_lifted_to_compute_inside_and_held_at_exit() -> None:
    seen, out = _run(PrecisionPlan("half", kspace_normalized=True), torch.float16, make_target=True)
    assert seen["input"] == torch.float32  # the member computes in float32
    assert out["input"].data.dtype == torch.float16
    assert out["target"].data.dtype == torch.float16  # a payload the chain made, narrowed once
    kspace = _subject(torch.float16)["kspace"].data
    assert out["kspace"].data.dtype == torch.float16  # held complex: a float16 channel pair
    assert out["kspace"].data.shape[0] == 2 * kspace.shape[0] and out[PAIR_MARKER] == "kspace"
    assert out["mask"].data.dtype == torch.float32  # not a payload: left alone
    assert torch.equal(out["input"].data, _subject(torch.float16)["input"].data)
    check_batch_precision(
        {k: out[k].data for k in ("input", "target", "kspace")}, PrecisionPlan("half")
    )


def test_half_refuses_served_kspace_that_is_not_normalized() -> None:
    with pytest.raises(ValueError, match="without k-space normalization"):
        _run(PrecisionPlan("half"), torch.float16)


def test_header_restores_each_lifted_entry_to_its_own_dtype() -> None:
    seen, out = _run(PrecisionPlan("header"), torch.bfloat16)
    assert seen["input"] == torch.float32
    assert out["input"].data.dtype == torch.bfloat16
    _, wide = _run(PrecisionPlan("header"), torch.float64)
    assert wide["input"].data.dtype == torch.float64  # held wider than compute: not cast


def test_double_read_for_a_float32_run_is_cast_once_at_entry_and_served_at_compute() -> None:
    configure_precision(PrecisionPlan("double", torch.float32))
    seen: dict = {}
    subject = _subject(torch.float64)
    subject["kspace"].set_data(subject["kspace"].data.to(torch.complex128))
    out = _compose_copying_once([_Seen(seen)])(subject)
    assert seen["input"] == out["input"].data.dtype == torch.float32
    assert seen["kspace"] == out["kspace"].data.dtype == torch.complex64
    assert torch.equal(out["input"].data, _subject(torch.float64)["input"].data.float())
    check_batch_precision(
        {"input": out["input"].data, "kspace": out["kspace"].data},
        PrecisionPlan("double", torch.float32),
    )


def test_data_only_double_runs_end_to_end_in_float64() -> None:
    seen, out = _run(PrecisionPlan("double", torch.float64), torch.float64)
    assert seen["input"] == out["input"].data.dtype == torch.float64


def test_a_nested_compose_does_not_narrow_mid_chain() -> None:
    from spectramr.data.plane.project.traced_compose import TracedCompose

    assert TracedCompose([]).precision_boundary is False
    assert _compose_copying_once([]).precision_boundary is True
