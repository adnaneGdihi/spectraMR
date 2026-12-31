"""What a scan policy refuses at start."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.infrastructure.training.strategies.scan_agent_state import refuse_config


def _args(**over: object):
    agent = SimpleNamespace(
        reward=SimpleNamespace(uncertainty_weight=0.25, kspace_weight=0.0), baselines=["random"],
        menu={"a": 1, "b": 2}, joint=False, state_outputs=[], episodes=None, faults=None,
    )  # fmt: skip
    cfg = SimpleNamespace(
        scan_agent=agent, scan_policy=None, likelihood="laplace", contrast_weight=0.0,
        uncertainty_weighting=False,
    )  # fmt: skip
    for key, value in over.items():
        setattr(agent if hasattr(agent, key) else cfg, key, value)
    config = SimpleNamespace(model=SimpleNamespace(in_channels=2))
    return config, cfg, SimpleNamespace(predicts_variance=True), object()


def test_a_fitting_arm_passes() -> None:
    refuse_config(*_args())


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"scan_policy": object()}, "not both"),
        ({"likelihood": "none"}, "uncertainty"),
        ({"menu": {"a": 1}}, "stacks 2"),
        ({"joint": True, "contrast_weight": 1.0}, "joint"),
    ],
)
def test_refuses(over: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        refuse_config(*_args(**over))


def test_refuses_data_that_is_not_simulated() -> None:
    config, cfg, network, _ = _args()
    with pytest.raises(ValueError, match="simulated"):
        refuse_config(config, cfg, network, None)


def test_refuses_a_declared_adapter_chain() -> None:
    with pytest.raises(ValueError, match="adapter chains"):
        refuse_config(*_args(), {"pre_model": ["x"]})


@pytest.mark.parametrize(
    ("network", "match"),
    [
        ({"mapper": None}, "contrast_fusion"),
        ({"fusion": 1, "reads_acquisition": True, "reads_protocols": True}, "adc_from_diffusion"),
        ({"reads_neighbors": True}, "one slice"),
    ],
)
def test_free_settings_need_a_network_that_reads_each_scans_setting(network, match) -> None:
    config, cfg, _, data = _args(actions="settings")
    cfg.scan_agent.actions = "settings"
    with pytest.raises(ValueError, match=match):
        refuse_config(config, cfg, SimpleNamespace(predicts_variance=True, **network), data)


@pytest.mark.parametrize(
    "backend, dtype, refused",
    [("deepspeed", None, True), ("deepspeed", "bfloat16", False), ("fsdp", None, False)],
)
def test_a_policy_beside_an_engine_is_not_trained_in_unscaled_fp16(backend, dtype, refused) -> None:
    config, *rest = _args()
    config.parallel = SimpleNamespace(strategy=backend)
    config.optimization = SimpleNamespace(precision=SimpleNamespace(enabled=True, dtype=dtype))
    if not refused:
        return refuse_config(config, *rest)
    with pytest.raises(ValueError, match="without loss scaling"):
        refuse_config(config, *rest)
