"""A small simulated brain and a three-row menu, shared by the scan-agent tests."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.training.scan_agent import ScanAgentSchema
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.optimizer_registry import create_optimizer
from spectramr.infrastructure.training.scan_policy_net import AgentNets
from spectramr.infrastructure.training.strategies.scan_agent_objective import ScanAgentObjective
from spectramr.infrastructure.training.strategies.scan_agent_replay import MapperReplay


def twin_data() -> ScannerTwinConfigSchema:
    protocols = {"t1w": {"tr_ms": 500, "te_ms": 15}, "t2w": {"tr_ms": 4000, "te_ms": 90}}
    scanner = {"snr0": {"brain": 12.0}, "acceleration": 4.0}
    return ScannerTwinConfigSchema(
        item="session",
        matrix=32,
        fov_mm={"brain": 224.0},
        patients=["brain/healthy", "brain/tumour"],
        protocols=protocols,
        protocol_of={"brain": list(protocols)},
        scanners={"nominal": scanner, "low": {**scanner, "field_t": 1.5}},
    )


def agent_block(**over: Any) -> ScanAgentSchema:
    block: dict[str, Any] = {
        "algorithm": {"name": "ppo"},
        "menu": {
            "t1w": {"scan": {"tr_ms": 500, "te_ms": 15}},
            "t2w": {"scan": {"tr_ms": 4000, "te_ms": 90}},
            "post": {"scan": {"tr_ms": 500, "te_ms": 15, "contrast_minutes": 5}, "nex": 2},
        },
        "localiser": "t1w",
        "mapper": {"checkpoint": "unused", "training_people": "unknown"},
        "limits": {"budget_s": 120},
        **over,
    }
    return ScanAgentSchema(**block)


def bare_objective(
    agent: ScanAgentSchema, env: Any, mapper: torch.nn.Module, nets: AgentNets, out: Any,
    patients: Sequence[tuple], seed: int = 0,
) -> ScanAgentObjective:  # fmt: skip
    """An objective without a mapping checkpoint or a training strategy."""
    objective = ScanAgentObjective.__new__(ScanAgentObjective)
    strategy = SimpleNamespace(
        _agent_nets=nets,
        _agent_optimizer=create_optimizer("adam", nets.parameters(), lr=0.01),
        _contrast_inputs=lambda batch: {},
        call_owned=lambda name, *args: nets(*args),
        config=SimpleNamespace(training=SimpleNamespace(output_dir=str(out))),
    )
    objective.__dict__.update(
        strategy=strategy, agent=agent, env=env, mapper=mapper, single=None, plans={},
        replay=MapperReplay(agent.mapper_replay),
        cfg=SimpleNamespace(scan_agent=agent, parameters=["t1"], likelihood="none"),
        plan=SeedPlan(master=seed), _stamped=True,
    )  # fmt: skip
    objective.patients_of = lambda batch: (list(patients), [None] * len(patients))
    return objective


def train(objective: ScanAgentObjective, steps: int) -> None:
    for _ in range(steps):
        for step in objective.step_configs({}):
            step["optimizer"].zero_grad(set_to_none=True)
            step["closure"]().backward()
            step["optimizer"].step()
