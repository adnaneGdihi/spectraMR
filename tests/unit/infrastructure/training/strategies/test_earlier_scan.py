"""Training pairs of a new and an earlier scan: where the change goes, and what the control sees."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.training.earlier_scan import EarlierScanConfigSchema
from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.infrastructure.training.strategies.earlier_scan import (
    EarlierScanMixin,
    earlier_scan_defect,
    training_pair,
)
from spectramr.infrastructure.training.strategies.mixins.validation_context import earlier_visit
from spectramr.infrastructure.training.strategies.robust_ssdu import image_of
from tests.unit.core.metrics.change_phantom import maps, repetitions

STILL = {"max_shift_px": 0.0, "max_rotation_deg": 0.0, "drop_probability": 0.0}


def _pair(**options):
    new, earlier, _ = repetitions(2)
    mask = torch.zeros(new.shape[-1])
    mask[::4] = 1
    smaps = maps().expand(2, -1, -1, -1)
    out = training_pair(
        EarlierScanConfigSchema(**options),
        new * mask,
        mask.expand(2, 1, *new.shape[-2:]),
        as_interleaved(earlier),
        smaps,
        torch.Generator().manual_seed(0),
    )
    return new * mask, mask, image_of(earlier, smaps, None), out


def test_the_change_enters_the_measured_lines_of_the_new_scan_only() -> None:
    new, mask, earlier_image, (changed, image) = _pair(**STILL)
    delta = changed - new
    assert delta.abs().sum() > 0
    assert torch.count_nonzero(delta * (1 - mask)) == 0
    torch.testing.assert_close(image, earlier_image, atol=1e-5, rtol=1e-4)


def test_no_change_probability_leaves_the_new_scan_alone() -> None:
    new, _, _, (changed, _) = _pair(**STILL, change_probability=0.0)
    torch.testing.assert_close(changed, new)


def test_the_control_gets_an_empty_earlier_scan_and_the_same_new_scan() -> None:
    given, control = _pair()[3], _pair(use=False)[3]
    assert torch.equal(given[0], control[0])
    assert torch.count_nonzero(control[1]) == 0


def test_mixed_precision_does_not_change_the_pair() -> None:
    plain = _pair()[3]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = _pair()[3]
    for a, b in zip(plain, mixed, strict=True):
        torch.testing.assert_close(a, b)


def test_the_earlier_scan_moves() -> None:
    _, _, still, (_, image) = _pair(drop_probability=0.0)
    assert (image - still).norm() > 0.01 * still.norm()


@pytest.mark.parametrize(("takes", "options"), [(True, None), (False, EarlierScanConfigSchema())])
def test_a_network_and_the_block_have_to_match(takes, options) -> None:
    network = type("Network", (), {"takes_earlier_scan": takes})
    assert "earlier scan" in str(earlier_scan_defect(network, options))
    assert (
        earlier_scan_defect(type("Other", (), {"takes_earlier_scan": not takes}), options) is None
    )


def test_two_earlier_scans_are_averaged() -> None:
    like, a, b = (as_interleaved(v) for v in repetitions(2))
    batch = {"heldout_a": a, "heldout_b": b, "heldout_b_present": torch.ones(2, dtype=torch.bool)}
    torch.testing.assert_close(earlier_visit(batch, like, 1), b)
    torch.testing.assert_close(earlier_visit(batch, like, 2), (a + b) / 2)


class _Parent:
    def _prepare_generator_inputs(self, batch_context, input_batch, *, validation=False):
        return input_batch, {}


class _Reader(EarlierScanMixin, _Parent):
    earlier_scan = EarlierScanConfigSchema()


def test_the_network_input_can_be_passed_by_name_as_in_the_parent_class() -> None:
    x, image = torch.ones(1), torch.zeros(1)
    out, kwargs = _Reader()._prepare_generator_inputs(
        batch_context={"earlier_image": image}, input_batch=x
    )
    assert out is x and kwargs["earlier_image"] is image
