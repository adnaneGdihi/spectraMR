"""The placebo-guide forwards behind ``ring_guide_gain_*``: when they run and how they score.

The generator stand-in proposes ``A * y + B * guide`` and hard-DCs the measured bins.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from spectramr.core.metrics.guide_gain import GUIDE_GAIN_METRICS, guide_gain_statistics
from spectramr.core.metrics.nr_consistency import _as_complex_image
from spectramr.core.metrics.sample_scores import per_sample_scores
from spectramr.infrastructure.training.strategies import guide_gain_seam as seam
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.input_noise_gain_seam import (
    refuse_unscorable_gain,
)

from .test_input_noise_gain_seam import (
    A,
    _compressed,
    _consumer_host,
    _data,
    _generate,
    _interleaved,
    _rows_mask,
    _strategy,
)

NAMES = tuple(GUIDE_GAIN_METRICS)


def _guided_strategy(mask: torch.Tensor, *, names=NAMES, b: float = 0.5):
    mock = _strategy(names=names, mask=mask)

    def _forward(model_input, timesteps=None, is_latent_diffusion=False, gen_kwargs=None):
        mock.seen.append((model_input, gen_kwargs))
        measured = gen_kwargs["kspace_measured"]
        proposal = A * model_input[:, : measured.shape[1]]
        if "reference" in gen_kwargs:
            proposal = proposal + b * gen_kwargs["reference"]
        m = gen_kwargs["mask"].expand_as(measured)
        out = m * measured + (1 - m) * proposal
        return (out, proposal) if gen_kwargs.get("return_pre_dc") else out

    mock._forward_through_model.side_effect = _forward
    return mock


def _batch(rows: int = 2, size: int = 16):
    target, guide = _data(batch=rows, size=size)
    batch = {"kspace_source": _interleaved(guide), "kspace_normalized": torch.tensor(True)}
    return _interleaved(target), batch


@pytest.mark.parametrize(("rows", "shift"), [(2, 1), (3, 1), (18, 9)])
def test_the_placebo_is_the_guide_half_the_batch_away(rows, shift) -> None:
    guide = torch.arange(float(rows))[:, None]
    assert torch.equal(seam.placebo_reference(guide), guide.roll(shift, 0))


def test_declared_runs_two_pre_dc_forwards_on_the_guide_and_on_another_rows_guide() -> None:
    inp, batch = _batch(rows=3)
    mock = _guided_strategy(_rows_mask(3, 16))
    _generate(mock, inp, batch)
    assert len(mock.seen) == 3
    (scored_in, scored_kw), (first_in, first_kw), (null_in, null_kw) = mock.seen
    assert torch.equal(first_in, scored_in) and torch.equal(null_in, scored_in)
    assert torch.equal(first_kw["reference"], scored_kw["reference"])
    assert torch.equal(null_kw["reference"], batch["kspace_source"].roll(1, 0))
    assert first_kw["mask"] is null_kw["mask"] is scored_kw["mask"]
    first, null = mock._rung_guide_proposals
    torch.testing.assert_close(first - null, 0.5 * (first_kw["reference"] - null_kw["reference"]))


@pytest.mark.parametrize(
    ("names", "second"), [(("psnr",), True), (NAMES, False)], ids=["undeclared", "unscored-call"]
)
def test_no_proposal_forward_unless_declared_and_scored(names, second) -> None:
    inp, batch = _batch()
    mock = _guided_strategy(_rows_mask(2, 16), names=names)
    _generate(mock, inp, batch, second=second)
    assert len(mock.seen) == 1
    assert mock._rung_guide_proposals is None


@pytest.mark.parametrize(
    ("batch_of", "match"),
    [(lambda: (_batch()[0], {}), "source_layout"), (lambda: _batch(rows=1), "two slices")],
    ids=["no-reference", "one-row"],
)
def test_a_batch_without_a_usable_placebo_raises(batch_of, match) -> None:
    inp, batch = batch_of()
    with pytest.raises(ValueError, match=match):
        _generate(_guided_strategy(_rows_mask(inp.shape[0], 16)), inp, batch)


def test_a_lone_slice_of_a_cut_volume_reads_nan() -> None:
    """The held-out test pass scores a volume one slice at a time."""
    inp, batch = _batch(rows=1)
    mask = _rows_mask(1, 16)
    gen = _guided_strategy(mask)
    host = _consumer_host(None, _compressed(_as_complex_image(inp) * mask), mask)
    host.validation_metrics_computer = gen.validation_metrics_computer
    scored = _compressed(_as_complex_image(inp))
    with per_sample_scores():
        _generate(gen, inp, batch)
        assert len(gen.seen) == 2
        host._rung_guide_proposals = gen._rung_guide_proposals
        out = DiffusionTrainingStrategy._compute_validation_metrics(
            host, scored, scored, scored, torch.zeros(1, dtype=torch.long), batch, torch.ones(1)
        )
    assert all(math.isnan(out[f"val_{name}"]) for name in NAMES)


@pytest.mark.parametrize("b", [0.5, 0.0], ids=["reads-guide", "ignores-guide"])
def test_a_validation_pass_emits_the_value_and_its_pooling_sums(b: float) -> None:
    inp, batch = _batch(rows=3)
    mask = _rows_mask(3, 16)
    gen = _guided_strategy(mask, b=b)
    _generate(gen, inp, batch)
    first, null = (_as_complex_image(p) for p in gen._rung_guide_proposals)
    target = _as_complex_image(inp)
    scored = _compressed(target)  # the host is log-scaled
    host = _consumer_host(None, _compressed(target * mask), mask)
    host.validation_metrics_computer = gen.validation_metrics_computer
    host._rung_guide_proposals = (_compressed(first), _compressed(null))
    out = DiffusionTrainingStrategy._compute_validation_metrics(
        host, scored, scored, scored, torch.zeros(3, dtype=torch.long), batch, torch.full((3,), 3.0)
    )
    name = "val_ring_guide_gain_high_unmeasured"
    assert f"val_zf_{name.removeprefix('val_')}" not in out
    if b == 0.0:
        assert math.isnan(out[name])
        assert out[f"{name}_den"] == 0.0
    else:
        assert math.isfinite(out[name])
        assert out[f"{name}_den"] > 0
        assert out[name] == pytest.approx(out[f"{name}_num"] / out[f"{name}_den"], rel=1e-4)
        # From the proposals themselves: a swapped pair or a second scale gives another value.
        cross, energy, error = guide_gain_statistics(first, null, target, mask)[:, 2]
        assert out[name] == pytest.approx(float(cross / energy), rel=1e-3)
        gap = out["val_ring_guide_error_gap_high_unmeasured"]
        assert gap == pytest.approx(float((2 * cross - energy) / error), rel=1e-3)
    assert host._rung_guide_proposals is None


def test_the_consumer_refuses_a_declared_gain_without_proposals() -> None:
    inp, batch = _batch()
    mask = _rows_mask(2, 16)
    host = _consumer_host(None, inp * mask, mask)
    host.validation_metrics_computer = _guided_strategy(mask).validation_metrics_computer
    host._rung_guide_proposals = None
    with pytest.raises(RuntimeError, match="placebo-guide"):
        DiffusionTrainingStrategy._compute_validation_metrics(
            host, inp, inp, inp, torch.zeros(2, dtype=torch.long), batch, torch.ones(2)
        )


def test_only_the_model_references_carry_the_guide_pair() -> None:
    refs = {"heldout_a": torch.ones(1)}
    pair = (torch.full((1,), 3.0), torch.full((1,), 2.0))
    model = seam.guide_references(refs, pair)
    assert model["guide_first"] is pair[0] and model["pred_null_guide"] is pair[1]
    assert "guide_first" not in refs
    assert seam.guide_references(refs, None) is refs


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"exposes_pre_dc": False}, "pre-DC"),
        ({"owns_validation": True}, "score-SDE"),
        ({"own_validation_path": True}, "overrides"),
    ],
)
def test_an_unscorable_gain_is_refused_at_strategy_build(kwargs, match) -> None:
    base = {"exposes_pre_dc": True, "owns_validation": False, "own_validation_path": False}
    refuse_unscorable_gain(names="ring_guide_*", declared=True, **base)
    refuse_unscorable_gain(names="ring_guide_*", declared=False, **{**base, **kwargs})
    with pytest.raises(ValueError, match=rf"ring_guide_.*{match}"):
        refuse_unscorable_gain(names="ring_guide_*", declared=True, **{**base, **kwargs})


def test_the_build_gate_reads_the_scoring_list() -> None:
    declared = SimpleNamespace(
        validation=SimpleNamespace(scoring=SimpleNamespace(compute=[NAMES[0]]))
    )
    other = SimpleNamespace(validation=SimpleNamespace(scoring=SimpleNamespace(compute=["psnr"])))
    assert seam.guide_declared_in(declared) and not seam.guide_declared_in(other)
