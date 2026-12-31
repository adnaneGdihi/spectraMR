"""``data.mixed.simulated_input``: which inputs are replaced, by what, and that it repeats."""

from dataclasses import replace

import pytest
import torch

from spectramr.config.schemas.data.simulated_input import SimulatedInputSchema
from spectramr.core.seeding import SeedPlan
from spectramr.data.plane.simulated_input import SimulatedInput
from tests.unit.infrastructure.physics.low_field.test_brightness import _head

RECORDS = [{"file_id": "a", "contrast": "T1w_64mT"}, {"file_id": "b", "contrast": "FLAIR_64mT"}]


def _step(records=RECORDS, **options):
    config = SimulatedInputSchema(
        **{"protocol": "hyperfine_rc8_axial", "share": 1.0,
           "contrast_fit": {"T1w": "T1w", "FLAIR": "T2w"}, **options}
    )  # fmt: skip
    return SimulatedInput.of(config, (1.5, 1.5), SeedPlan(master=7), records)


def _batch(size=2):
    target = _head()[None, None].repeat(size, 1, 1, 1)
    measured = _head(tissues=(0.5, 0.55, 0.8))[None, None].repeat(size, 1, 1, 1)
    return {"input": measured, "target": target, "file_id": ["a", "b"] * (size // 2)}


def test_the_input_is_simulated_and_the_measured_target_is_not():
    batch = _batch()
    kept = {k: batch[k].clone() for k in ("input", "target")}
    out = _step()(batch, 0)
    assert out["target"] is batch["target"] and out["input_is_simulated"] == [True, True]
    assert all(torch.equal(batch[k], v) for k, v in kept.items())
    assert out["input"].shape == kept["input"].shape
    assert not torch.allclose(out["input"], kept["input"], atol=0.05)
    centre = out["input"][:, 0, 56:72, 56:72].mean((1, 2))
    assert torch.allclose(centre, torch.full((2,), 0.8), atol=0.08)


def test_draws_follow_the_batch_number_and_the_rank():
    step, batch = _step(noise_scale=(0.5, 1.0)), _batch()
    first = step(batch, 3)["input"]
    assert torch.equal(first, step(batch, 3)["input"])
    assert not torch.equal(first, step(batch, 4)["input"])
    assert not torch.equal(first, replace(step, rank=1)(batch, 3)["input"])


def test_the_share_is_kept_and_the_other_inputs_stay_measured():
    step, batch = _step(share=0.25), _batch(8)
    flags = []
    for number in range(25):
        out = step(batch, number)
        for i, simulated in enumerate(out["input_is_simulated"]):
            flags.append(simulated)
            assert simulated != torch.equal(out["input"][i], batch["input"][i])
    assert 0.15 < sum(flags) / len(flags) < 0.35


@pytest.mark.parametrize(
    ("records", "options", "message"),
    [
        (RECORDS, {"protocol": "unknown"}, "unknown low-field protocol"),
        (RECORDS, {"contrast_fit": {"T1w": "PDw"}}, "has no 'PDw'"),
        (RECORDS, {"contrast_fit": {"T1w": "T1w"}}, "b is FLAIR"),
        ([*RECORDS, {"file_id": "a", "contrast": "FLAIR"}], {}, "two contrasts are called 'a'"),
    ],
)
def test_what_cannot_be_simulated_is_refused_when_the_loader_is_built(records, options, message):
    with pytest.raises(ValueError, match=message):
        _step(records, **options)


def test_images_of_another_layout_are_refused():
    batch = _batch()
    with pytest.raises(ValueError, match="one channel on one grid"):
        _step()({**batch, "target": batch["target"][..., :64]}, 0)
