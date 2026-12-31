"""The blocks of a session batch, the objective of every direction and the scores of the answers.
Batches are made up; one short fit only shows that the objective can go down."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.training.scan_world import ScanWorldTrainingConfigSchema
from spectramr.core import seeding
from spectramr.core.metrics.outcome import NotApplicableSample
from spectramr.core.scan_blocks import (
    BLOCKS,
    DIRECTIONS,
    block_order,
    instances_of,
    setting_column,
)
from spectramr.core.scan_faults import FAULT_NAMES, MOTION_STEPS
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.required_losses import required_losses_for
from spectramr.infrastructure.training.strategies.scan_world_batch import session_blocks
from spectramr.infrastructure.training.strategies.scan_world_scoring import SCORES, score_directions
from spectramr.infrastructure.training.strategies.scan_world_strategy import ScanWorldStrategy
from spectramr.models.generators.scan_world_model import ScanWorldModel
from tests.utils.weight_table_stub import declare

B, S, C, N = 2, 2, 2, 16
LOSSES = {"laplace_likelihood": 1.0, "mixture_likelihood": 0.1, "masked_bce_with_logits": 0.1}


def batch() -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)

    def rand(*shape: int) -> torch.Tensor:
        return 0.1 + torch.rand(shape, generator=gen)

    image = (N, N)
    return {
        "t1_ms": 1000 * rand(B, 1, *image),
        "t2_ms": 100 * rand(B, 1, *image),
        "pd": rand(B, 1, *image),
        "adc": 1e-3 * rand(B, 1, *image),
        "map_mask": torch.ones(B, 1, *image),
        "error_b0_hz": 30 * rand(B, 1, *image),
        "error_b1": rand(B, 1, *image),
        "sensitivity_complex": torch.complex(rand(B, C, *image), rand(B, C, *image)),
        "acquisition_vector": rand(B, S, 12),
        "fault_strength": rand(B, S, len(FAULT_NAMES)).round(),
        "fault_known": torch.ones(B, S, len(FAULT_NAMES)),
        "motion_path": rand(B, S, 6, MOTION_STEPS),
        "observed_contrasts": rand(B, S, *image),
        "reference_contrasts": rand(B, S, *image),
    }


def network() -> ScanWorldModel:
    torch.manual_seed(0)
    return ScanWorldModel(S, S, C, (N, N), patch_size=8, width=32, depth=2, heads=4, mixtures=2)


def strategy(net: torch.nn.Module, **knobs) -> ScanWorldStrategy:
    from spectramr.infrastructure.training.loop_state import LoopState

    out = object.__new__(ScanWorldStrategy)
    out.config = SimpleNamespace(losses=None, training=None)
    out.device, out.loop_state = torch.device("cpu"), LoopState()
    out.amp_helper = SimpleNamespace(
        get_autocast_context=lambda: torch.autocast("cpu", enabled=False)
    )
    out.env = SimpleNamespace(generator=net, losses={})
    out._cfg = ScanWorldTrainingConfigSchema(**knobs)
    out._names, shares = zip(*out._cfg.directions.items(), strict=True)
    out._shares, out._loss_of = torch.tensor(shares), {}
    return declare(out, **LOSSES)


def test_a_scan_the_patient_did_not_get_is_unknown():
    data = batch() | {"contrast_present": torch.tensor([[1.0, 0.0], [1.0, 1.0]])}
    data["has_t2_ms"] = torch.tensor([True, False])
    data["fault_known"][:, :, FAULT_NAMES.index("motion")] = 0.0
    blocks = session_blocks(data, list(BLOCKS), torch.device("cpu"))
    for name in ("settings", "faults", "scan", "clean"):
        assert blocks[name][1][0, 1].sum() == 0, name
        assert blocks[name][1][1].sum() > 0, name
    assert blocks["motion"][1].sum() == 0
    assert blocks["object"][1][1, 0, 1].sum() == 0 and blocks["object"][1][0].all()
    assert blocks["coils"][0].shape == (B, 1, 2 * C, N, N)


def test_a_batch_without_the_record_is_refused():
    data = batch()
    del data["fault_strength"]
    with pytest.raises(ValueError, match="scan_record"):
        session_blocks(data, ["faults"], torch.device("cpu"))


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_every_direction_trains_every_head(direction):
    net = network()
    losses, _ = strategy(net, directions={direction: 1.0})._compute_losses(
        None, None, batch=batch(), epoch=0
    )
    losses["g_total_loss"].backward()
    assert math.isfinite(losses["g_total_loss"].item())
    for name, head in net.heads.items():
        assert head.project.weight.grad.abs().sum() > 0, name
    assert {"loss_blocks", "loss_answers", "loss_faults"} <= set(losses)


def test_every_rank_reads_the_same_order_and_steps_differ(monkeypatch):
    run = strategy(network())

    def order(rank: int, iteration: int) -> list:
        # Training keys the plan by rank once the model is built.
        monkeypatch.setattr(seeding, "_ACTIVE", replace(seeding.require_plan(), data_rank=rank))
        torch.manual_seed(rank)
        run.loop_state.iteration = iteration
        return run._step_inputs(TrainingStepInput(input_batch=batch())).forward_kwargs["order"]

    steps = [order(0, i) for i in range(4)]
    assert steps == [order(1, i) for i in range(4)]
    assert len({tuple(s) for s in steps}) == 4


def test_the_objective_goes_down_on_one_batch():
    net, data = network(), batch()
    run = strategy(net)
    adam = torch.optim.Adam(net.parameters(), 3e-3)
    values = []
    for _ in range(40):
        loss = run._compute_losses(None, None, batch=data, epoch=0)[0]["g_total_loss"]
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()
        values.append(loss.item())
    assert sum(values[-5:]) < 0.7 * sum(values[:5])


def test_scores_cover_both_ways_and_are_zero_for_the_truth(monkeypatch):
    blocks = session_blocks(batch(), list(BLOCKS), torch.device("cpu"))
    scores = score_directions(network(), blocks)
    assert set(scores) == SCORES and all(torch.isfinite(v) for v in scores.values())

    truth = blocks

    class Oracle:
        def __call__(self, scans, blocks, ask):
            assert not set(blocks) & {a for a in ask if isinstance(a, str)}
            sign = truth["faults"][0] - 0.5
            named = [a if isinstance(a, str) else a[0] for a in ask]
            return {n: {"value": truth[n][0][:, -1:] if n not in ask else truth[n][0],
                        "logits": sign, "mean": BLOCKS[n].encode(truth[n][0])} for n in named}

    exact = score_directions(Oracle(), blocks)
    assert exact.pop("val_fault_accuracy") == 1.0
    assert all(v == 0 for v in exact.values())


@pytest.mark.parametrize(
    "bad",
    [{"blocks": ["scan"]}, {"blocks": ["scan", "clean", "x"]}, {"directions": {"up": 1.0}},
     {"directions": {"forward": 0.0}}],
)  # fmt: skip
def test_the_schema_refuses_what_it_cannot_read(bad):
    with pytest.raises(ValueError):
        ScanWorldTrainingConfigSchema(**bad)


def test_directions_order_only_the_blocks_given():
    names = ["scan", "clean", "settings"]
    instances = instances_of(names, S)
    for direction in DIRECTIONS:
        assert sorted(block_order(direction, instances)) == sorted(instances)


def test_only_a_scan_with_a_formula_is_said_to_follow_one():
    rows = [{"family": "fast_spin_echo"}, {"family": "fast_spin_echo", "minutes": 2.0}]
    value, known = session_blocks(
        batch() | {"acquisition_params": rows}, ["settings"], torch.device("cpu")
    )["settings"]
    column = setting_column("formula")
    assert value[0, :, column].tolist() == [1.0, 0.0] and known[..., column].all()
    known = session_blocks(batch(), ["settings"], torch.device("cpu"))["settings"][1]
    assert not known[..., column].any() and known[..., :column].all()


def test_a_batch_without_a_truth_has_no_score_for_it():
    blocks = session_blocks(
        batch() | {"has_t1_ms": torch.zeros(B)}, list(BLOCKS), torch.device("cpu")
    )
    scores = score_directions(network(), blocks)
    assert isinstance(scores["val_t1_error"], NotApplicableSample)
    assert not isinstance(scores["val_t2_error"], NotApplicableSample)


def test_an_arm_declares_the_losses_of_the_blocks_it_reads():
    def needed(*blocks: str) -> set[str]:
        cfg = ScanWorldTrainingConfigSchema(blocks=["scan", "clean", *blocks])
        return set(
            required_losses_for(
                ScanWorldStrategy, SimpleNamespace(training=SimpleNamespace(scan_world=cfg))
            )
        )

    assert needed() == {"laplace_likelihood"}
    assert needed("settings", "faults") == set(LOSSES)


def test_its_scans_reach_the_condition_probe_as_images_and_its_terms_have_columns():
    run, seen = strategy(network()), []
    run._condition_probe = SimpleNamespace(observe=lambda **given: seen.append(given["maps"]))
    image = torch.rand(B, S, N, N)
    run._observe_condition(image, image, image, {}, 0)
    assert seen == [{}]
    assert {"loss_blocks", "loss_answers", "loss_faults"} <= run.declared_metric_keys()


def test_infer_is_told_what_the_model_needs():
    assert ScanWorldStrategy.inference_family is None
    assert "asked for" in str(ScanWorldStrategy.inference_requires)


def test_one_answer_for_every_item_scores_a_half_on_the_faults():
    blocks = session_blocks(batch(), list(BLOCKS), torch.device("cpu"))
    varied = (blocks["faults"][0] > 0).float().std(0) > 0
    assert varied.any()

    class Constant:
        def __call__(self, scans, blocks, ask):
            if ask == [("scan", S - 1)]:
                return {"scan": {"value": torch.zeros_like(blocks["scan"][0][:, -1:])}}
            one = lambda n: torch.zeros_like(  # noqa: E731
                session_blocks(batch(), [n], torch.device("cpu"))[n][0]
            )
            logits = (torch.arange(len(FAULT_NAMES)) % 2 - 0.5).expand(B, S, -1)
            return {n: {"value": one(n), "logits": logits, "mean": one(n)} for n in ask}

    assert score_directions(Constant(), blocks)["val_fault_accuracy"] == 0.5


def test_a_truth_that_a_measured_batch_says_it_lacks_is_unknown_and_not_an_error():
    data = {k: v for k, v in batch().items() if k not in ("t1_ms", "motion_path", "error_b1")}
    data |= {f"has_{k}": torch.tensor([False] * B) for k in ("t1_ms", "error_b1", "motion_path")}
    blocks = session_blocks(data, list(BLOCKS), torch.device("cpu"))
    assert blocks["object"][1][:, :, 0].sum() == 0 and blocks["object"][1][:, :, 1].all()
    assert blocks["field"][1][:, :, 1].sum() == 0
    assert blocks["motion"][0].shape == (B, S, 6 * MOTION_STEPS) and blocks["motion"][1].sum() == 0


def test_validation_asks_every_direction_the_same_way_at_every_iteration():
    run, data = strategy(network()), batch()
    with torch.no_grad():
        first = run._validation_loss(None, None, None, {}, data)
        named = dict(run._loss_of)
        run.loop_state.iteration = 7
        again = run._validation_loss(None, None, None, {}, data)
    assert first == again and run._asked is None
    assert set(named) == {f"val_loss_{n}" for n in DIRECTIONS}
    torch.testing.assert_close(first, torch.stack(list(named.values())).mean())
