"""A scan policy on a small real universal mapping network: its further outputs enter the state,
and a jointly trained network gets every term the episode can feed. SIMULATED data."""

from __future__ import annotations

from types import MethodType, SimpleNamespace
from typing import Any

import pytest
import torch

from spectramr.config.schemas.training.base import MultiParameterTrainingConfigSchema
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.strategies import scan_agent_objective as module
from spectramr.infrastructure.training.strategies.multi_param_mapping_strategy import (
    OneShotMultiParameterStrategy,
)
from spectramr.infrastructure.training.strategies.scan_agent_universal import refuse_joint
from spectramr.models.generators.multi_contrast_unrolled_mapping import (
    MultiContrastUnrolledMapping,
)
from tests.unit.infrastructure.training._scan_harness import agent_block, twin_data

pytest.importorskip("spectramr_io.pulseq")

OUTPUTS = ["lesion", "anomaly", "b0_hz", "b1", "delay_us", "motion"]
TERMS = {
    "synthesis": {"contrasts": [0, 1]},
    "sharpening": {},
    "errors": {},
    "healthy": {},
    "replay": {"contrasts": [0, 1]},
}


def _network(**over) -> MultiContrastUnrolledMapping:
    kwargs: dict[str, Any] = {
        "in_channels": 3, "out_channels": 3, "num_coils": 4, "image_size": (32, 32),
        "num_cascades": 1, "features": 8, "base_channels": 8, "depth": 2, "num_seg_classes": 1,
        "adc_scale": 0.001, "contrast_fusion": "set", "acquisition_conditioning": True,
        "uncertainty": True, "acquisition_extras": ("nex", "contrast_dose", "contrast_minutes"),
        "synthesis": True, "error_outputs": ("b0_hz", "b1", "delay_us", "motion"),
        "healthy": True, "sharpening": "learned_prior",
    }  # fmt: skip
    torch.manual_seed(0)
    return MultiContrastUnrolledMapping(**{**kwargs, **over})


FROZEN = SimpleNamespace(stamp=dict, people=None, refuse_people=lambda people, use: None)


def _objective(monkeypatch, tmp_path, network=None, terms=TERMS, **agent):
    network = network or _network()
    agent = agent_block(**{"state_outputs": OUTPUTS, "baselines": ["random", "fixed"], **agent})
    cfg = MultiParameterTrainingConfigSchema(
        parameters=["t1", "t2", "pd", "adc", "segmentation"],
        likelihood="laplace",
        contrast_weight=0.0,
        uncertainty_weighting=False,
        scan_agent=agent,
        universal=terms,
    )
    monkeypatch.setattr(module.SeedPlan, "from_settings", lambda config: SeedPlan(master=0))
    data = twin_data()
    strategy = SimpleNamespace(
        device=torch.device("cpu"),
        config=SimpleNamespace(
            data=SimpleNamespace(scanner_twin=data),
            model=SimpleNamespace(in_channels=3),
            training=SimpleNamespace(output_dir=str(tmp_path)),
        ),
        env=SimpleNamespace(
            generator=network,
            opt_g=torch.optim.Adam(network.parameters()),
            generator_weights=FROZEN,
        ),
        register_owned_module=lambda name, value, own_optimizer: value,
        _mp_cfg=cfg,
        _log_sigmas=None,
    )
    for name in ("_supervised", "_losses_of", "_contrast_inputs"):
        setattr(strategy, name, MethodType(getattr(OneShotMultiParameterStrategy, name), strategy))
    strategy.call_owned = lambda name, *args: strategy._agent_nets(*args)
    return module.ScanAgentObjective(strategy, cfg)


def _batch() -> dict:
    return {"subject_id": ["train_brain/tumour_0000"], "condition_index": torch.tensor([0])}


def _train(objective) -> dict[str, list]:
    objective.patients_of = lambda batch: ([("train", "brain/tumour", 0)], [None])
    seen: dict[str, list] = {}
    for step in objective.step_configs({}):
        step["optimizer"].zero_grad(set_to_none=True)
        loss = step["closure"]()
        assert torch.isfinite(loss)
        loss.backward()
        step["optimizer"].step()
        seen.setdefault(step["name"], []).append(float(loss.detach()))
    return seen


def test_the_state_holds_the_further_outputs_and_without_them_is_as_before(
    monkeypatch, tmp_path
) -> None:
    with_them = _objective(monkeypatch, tmp_path)
    without = _objective(monkeypatch, tmp_path, state_outputs=[])
    episode = with_them.env.reset([("train", "brain/tumour", 0)], ["nominal"])
    observation = with_them.env.observe(episode)
    maps = module.mapped(with_them, observation)
    full = module.planes_of(with_them, maps, episode, observation)[0]
    plain = module.planes_of(without, maps, episode, observation)[0]
    extra = 1 + 1 + 1 + 1 + 3 + 2
    assert full.shape[1] == plain.shape[1] + extra
    assert torch.equal(full[:, :8], plain[:, :8])
    assert torch.equal(full[:, 8 + extra :], plain[:, 8:])
    assert list(_train(with_them)) == ["policy"]


def test_a_network_without_the_output_is_refused(monkeypatch, tmp_path) -> None:
    with pytest.raises(ValueError, match=r"\['anomaly'\]"):
        _objective(
            monkeypatch, tmp_path, _network(healthy=False), state_outputs=["anomaly"],
            terms={k: v for k, v in TERMS.items() if k != "healthy"},
        )  # fmt: skip


def test_joint_training_feeds_every_term_of_the_universal_network(monkeypatch, tmp_path) -> None:
    objective = _objective(monkeypatch, tmp_path, joint=True)
    found: dict = {}
    losses_of = objective.strategy._losses_of

    def spy(pred, observed, batch, present=None):
        out = losses_of(pred, observed, batch, present)
        found.update(out)
        return out

    objective.strategy._losses_of = spy
    assert set(_train(objective)) == {"policy", "generator"}
    terms = {f"loss_{name}" for name in TERMS}
    assert terms <= set(found)
    assert all(torch.isfinite(found[name]) for name in terms)


def test_a_contrast_that_was_not_measured_is_not_replayed() -> None:
    from spectramr.infrastructure.training.strategies.multi_param_replay import replay_loss

    b, n = 1, 16
    ones = torch.ones((b, 1, n, n))
    pred = {"t1_ms": 800.0 * ones, "t2_ms": 80.0 * ones, "pd": ones}
    kspace = torch.zeros((b, 2, 1, n, n), dtype=torch.complex64)
    kspace[:, 0, 0, n // 2, n // 2] = 5.0
    batch = {
        "contrast_kspace": kspace,
        "contrast_mask": torch.ones((b, 2, n, n)),
        "sensitivity_complex": torch.ones((b, 1, n, n), dtype=torch.complex64),
    }
    request = (("spin_echo",) * 2, torch.tensor([[[500.0, 15.0, 0.0, 0.0]] * 2]), [0, 1])
    held = replay_loss(pred, batch, request, torch.tensor([[1.0, 0.0]]))
    alone = replay_loss(pred, batch, (request[0][:1], request[1][:, :1], [0]))
    torch.testing.assert_close(held, alone)


@pytest.mark.parametrize(
    "terms, over, match",
    [
        ({"replay": {}}, {"actions": "settings"}, "replay"),
        ({"synthesis": {}}, {}, "signal formula"),
        ({"synthesis": {"contrasts": [7]}}, {}, "no row 7"),
    ],
)
def test_what_an_episode_cannot_feed_is_refused(terms, over, match) -> None:
    agent = SimpleNamespace(
        joint=True,
        actions=over.get("actions", "menu"),
        menu=agent_block().menu,
    )
    block = dict.fromkeys(("synthesis", "replay"))
    for name, v in terms.items():
        block[name] = SimpleNamespace(**{"contrasts": None, "verify": "none", **v})
    cfg = SimpleNamespace(universal=SimpleNamespace(**block))
    with pytest.raises(ValueError, match=match):
        refuse_joint(cfg, agent)
