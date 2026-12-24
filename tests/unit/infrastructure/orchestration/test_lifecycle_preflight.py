"""SPEC-LIFECYCLE-001 X3: the legal-order preflight refuses an illegal stage order before submit.

Arms are duck-typed stand-ins; a refusal is a ``LifecycleOrderError``.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import yaml
from pydantic import BaseModel

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.checkpoint_ops.registry import CHECKPOINT_OPS, CheckpointOpEntry
from spectramr.infrastructure.orchestration.campaign_orchestrator import CampaignOrchestrator
from spectramr.infrastructure.orchestration.lifecycle_preflight import (
    LifecycleOrderError,
    SeedCountError,
    refuse_illegal_order,
    refuse_too_few_seeds,
)
from spectramr.infrastructure.training.strategies.lora_modulation_strategy import (
    LoRAModulationStrategy,
)
from spectramr.infrastructure.training.strategies.ssdu_strategy import SSDUReconstructionStrategy

pytestmark = pytest.mark.unit

Node = SimpleNamespace

# Stage of each arm's raw YAML: mae=pretrain, ssdu=objective, lora_modulation=adapt;
# ema_select=consolidate, fit_ood_gate=calibrate, compress_ptq=compress, pretext_linear_probe=evaluate.
RAW = {
    "mae.yaml": {"training": {"training_mode": "mae"}},
    "ssdu.yaml": {"training": {"training_mode": "ssdu"}},
    "lora.yaml": {"training": {"training_mode": "lora_modulation"}},
    "ema.yaml": {"operation": "ema_select"},
    "gate.yaml": {"operation": "fit_ood_gate"},
    "ptq.yaml": {"operation": "compress_ptq"},
    "probe.yaml": {"operation": "pretext_linear_probe"},
}


# Operations of later lanes (calibrate, compress, evaluate): stand-in entries carry only the stage.
_LATER_LANE_OPS = {
    "fit_ood_gate": LifecycleStage.CALIBRATE,
    "compress_ptq": LifecycleStage.COMPRESS,
    "pretext_linear_probe": LifecycleStage.EVALUATE,
}


@pytest.fixture(autouse=True)
def _later_lane_operations(monkeypatch):
    # SSDU and LoRA stay unannotated here: a ceiling (ssdu) and a missing adapt witness (lora).
    stages = (
        (SSDUReconstructionStrategy, LifecycleStage.OBJECTIVE),
        (LoRAModulationStrategy, LifecycleStage.ADAPT),
    )
    for cls, stage in stages:
        monkeypatch.setattr(cls, "capabilities", replace(cls.capabilities, lifecycle_stage=stage))
    for name, stage in _LATER_LANE_OPS.items():
        entry = CheckpointOpEntry(name, object, stage, BaseModel, BaseModel, (), False, ("w",))
        monkeypatch.setitem(CHECKPOINT_OPS, name, entry)


def _arm(name, config, *, kind="train", parent=None, inject_as="model.checkpoint_path"):
    ref = (
        None if parent is None else Node(stage=parent[0], experiment=parent[1], inject_as=inject_as)
    )
    return Node(name=name, config=config, kind=kind, enabled=True, checkpoint_from=ref)


def _campaign(*groups):
    return Node(
        execution="sequential",
        experiments=[],
        stage_groups=[
            Node(name=n, depends_on=list(deps), experiments=list(arms)) for n, deps, arms in groups
        ],
    )


def _refuses(config) -> None:
    with pytest.raises(LifecycleOrderError):
        refuse_illegal_order(config, RAW.__getitem__)


def test_legal_chain_is_accepted():
    cfg = _campaign(
        ("pre", [], [_arm("p", "mae.yaml")]),
        ("obj", ["pre"], [_arm("o", "ssdu.yaml", parent=("pre", "p"))]),
        ("ada", ["obj"], [_arm("a", "lora.yaml", parent=("obj", "o"))]),
        ("avg", ["ada"], [_arm("e", "ema.yaml", kind="operation", parent=("ada", "a"))]),
        ("cal", ["avg"], [_arm("g", "gate.yaml", kind="operation", parent=("avg", "e"))]),
    )
    assert refuse_illegal_order(cfg, RAW.__getitem__) is None


def test_checkpoint_from_edge_in_the_wrong_order():
    # objective (ssdu) may not start from an adapt-stage (lora_modulation) parent.
    _refuses(
        _campaign(
            ("ada", [], [_arm("a", "lora.yaml")]),
            ("obj", ["ada"], [_arm("o", "ssdu.yaml", parent=("ada", "a"))]),
        )
    )


def test_objective_may_follow_objective():
    # Ruling 2026-11-29: multi-stage training pipelines (VAE then LDM) chain objective to objective.
    cfg = _campaign(
        ("one", [], [_arm("a", "ssdu.yaml")]),
        ("two", ["one"], [_arm("b", "ssdu.yaml", parent=("one", "a"))]),
    )
    assert refuse_illegal_order(cfg, RAW.__getitem__) is None


def test_pretrain_after_objective_stays_refused_via_checkpoint_from():
    _refuses(
        _campaign(
            ("obj", [], [_arm("o", "ssdu.yaml")]),
            ("pre", ["obj"], [_arm("p", "mae.yaml", parent=("obj", "o"))]),
        )
    )


def test_objective_after_calibrate_stays_refused():
    _refuses(
        _campaign(
            ("cal", [], [_arm("g", "gate.yaml", kind="operation")]),
            ("obj", ["cal"], [_arm("o", "ssdu.yaml", parent=("cal", "g"))]),
        )
    )


def test_training_after_calibrate_via_checkpoint_from():
    # no weight-changing stage follows calibrate.
    _refuses(
        _campaign(
            ("cal", [], [_arm("g", "gate.yaml", kind="operation")]),
            ("ada", ["cal"], [_arm("a", "lora.yaml", parent=("cal", "g"))]),
        )
    )


def test_depends_on_pair_in_the_wrong_order():
    # no checkpoint_from at all: pretrain (mae) ordered after objective (ssdu) is still refused.
    _refuses(
        _campaign(
            ("obj", [], [_arm("o", "ssdu.yaml")]),
            ("pre", ["obj"], [_arm("p", "mae.yaml")]),
        )
    )


def test_operation_sourcing_an_evaluate_output():
    # evaluate is terminal: ema_select may not take the linear-probe output.
    _refuses(
        _campaign(
            ("probe", [], [_arm("pr", "probe.yaml", kind="operation")]),
            ("avg", ["probe"], [_arm("e", "ema.yaml", kind="operation", parent=("probe", "pr"))]),
        )
    )


def test_training_arm_sourcing_an_evaluate_output():
    _refuses(
        _campaign(
            ("probe", [], [_arm("pr", "probe.yaml", kind="operation")]),
            ("obj", ["probe"], [_arm("o", "ssdu.yaml", parent=("probe", "pr"))]),
        )
    )


def test_list_checkpoint_from_on_a_training_arm():
    arm = _arm("o", "ssdu.yaml")
    arm.checkpoint_from = [Node(stage="pre", experiment="p", inject_as="sources")] * 2
    _refuses(_campaign(("pre", [], [_arm("p", "mae.yaml")]), ("obj", ["pre"], [arm])))


def test_root_operation_is_refused():
    _refuses(_campaign(("avg", [], [_arm("e", "ema.yaml", kind="operation")])))


def test_compress_after_calibrate_is_refused():
    _refuses(
        _campaign(
            ("cal", [], [_arm("g", "gate.yaml", kind="operation")]),
            ("cmp", ["cal"], [_arm("q", "ptq.yaml", kind="operation", parent=("cal", "g"))]),
        )
    )


def _dry_run_campaign(tmp_path):
    for name in ("lora", "ssdu"):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(RAW[f"{name}.yaml"]))
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text(
        yaml.safe_dump(
            {
                "name": "bad_order",
                "execution": "sequential",
                "output_dir": str(tmp_path / "out"),
                "stage_groups": [
                    {
                        "name": "ada",
                        "experiments": [{"name": "a", "config": str(tmp_path / "lora.yaml")}],
                    },
                    {
                        "name": "obj",
                        "depends_on": ["ada"],
                        "experiments": [
                            {
                                "name": "o",
                                "config": str(tmp_path / "ssdu.yaml"),
                                "checkpoint_from": {"stage": "ada", "experiment": "a"},
                            }
                        ],
                    },
                ],
            }
        )
    )
    return campaign


@pytest.fixture
def _slurm_account(monkeypatch):
    monkeypatch.setenv("SPECTRAMR_SLURM_ACCOUNT", "test_alloc")
    monkeypatch.delenv("SPECTRAMR_SLURM_MAIL_USER", raising=False)


def test_dry_run_refuses_before_any_script_is_written(tmp_path, _slurm_account):
    """The refusal belongs to the dry-run path, not only to a real submit."""
    campaign = _dry_run_campaign(tmp_path)
    orchestrator = CampaignOrchestrator(base_dir=str(tmp_path), dry_run=True)
    try:
        orchestrator.submit_campaign(str(campaign))
    except LifecycleOrderError:
        assert not (tmp_path / "out").exists()
        return
    raise AssertionError("the dry run completed without refusing the illegal order")


def test_a_legal_dry_run_emits_the_checkpoint_op_verb_for_an_operation(tmp_path, _slurm_account):
    for name in ("ssdu", "ema", "lora"):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(RAW[f"{name}.yaml"]))

    def stage(n, arm, **kw):
        return {
            "name": n,
            "experiments": [{"name": arm, **kw}],
            **({"depends_on": ["pre"]} if n != "pre" else {}),
        }

    campaign = tmp_path / "campaign.yaml"
    campaign.write_text(
        yaml.safe_dump(
            {
                "name": "legal",
                "execution": "sequential",
                "output_dir": str(tmp_path / "out"),
                "stage_groups": [
                    stage("pre", "p", config=str(tmp_path / "ssdu.yaml")),
                    stage(
                        "avg",
                        "e",
                        config=str(tmp_path / "ema.yaml"),
                        kind="operation",
                        checkpoint_from={"stage": "pre", "experiment": "p"},
                    ),
                    stage(
                        "next",
                        "n",
                        config=str(tmp_path / "lora.yaml"),
                        checkpoint_from={"stage": "avg", "experiment": "e"},
                    ),
                ],
            }
        )
    )
    scripts = []
    orchestrator = CampaignOrchestrator(base_dir=str(tmp_path), dry_run=True)
    orchestrator.slurm.submit_job = lambda script, **kw: scripts.append(script) or 0
    orchestrator.submit_campaign(str(campaign))
    assert len(scripts) == 3
    assert "checkpoint-op run" in scripts[1] and "checkpoint-op" not in scripts[0]
    # The operation takes its checkpoint_from as --source and writes into its own arm directory,
    # which is exactly where the next stage's checkpoint_from resolves (was: dropped, defect pinned).
    op_dir, pre_dir = tmp_path / "out" / "e", tmp_path / "out" / "p"
    assert f"{pre_dir}/checkpoints" in scripts[1]
    assert '--source \\"${PARENT_CHECKPOINT_0}\\"' in scripts[1]
    assert f"--run-dir {op_dir}" in scripts[1]
    assert f"{op_dir}/checkpoints" in scripts[2]


def test_arm_yaml_reader_refuses_a_duplicate_key(tmp_path):
    from spectramr.infrastructure.orchestration.lifecycle_preflight import arm_yaml_reader

    (tmp_path / "a.yaml").write_text("x: 1\nx: 2\n")
    with pytest.raises(Exception, match="x"):
        arm_yaml_reader(lambda c: str(tmp_path / c))("a.yaml")


def _seed_campaign(tmp_path, seeds):
    (tmp_path / "ssdu.yaml").write_text(yaml.safe_dump(RAW["ssdu.yaml"]))
    campaign = tmp_path / "seeds.yaml"
    campaign.write_text(
        yaml.safe_dump(
            {
                "name": "seeds",
                "execution": "array",
                "output_dir": str(tmp_path / "out"),
                "ablation_axes": [{"config_path": "run.seed", "values": seeds}],
                "experiments": [{"name": "a", "config": str(tmp_path / "ssdu.yaml")}],
            }
        )
    )
    return campaign


def test_two_seeds_on_an_ablation_axis_are_refused_naming_axis_and_count(tmp_path, _slurm_account):
    orchestrator = CampaignOrchestrator(base_dir=str(tmp_path), dry_run=True)
    with pytest.raises(SeedCountError, match=r"'run.seed' sweeps 2 seed.*at least 3"):
        orchestrator.submit_campaign(str(_seed_campaign(tmp_path, [1, 2])))
    assert not (tmp_path / "out").exists()


def test_three_seeds_pass_the_seed_check(tmp_path):
    from spectramr.config.schemas.campaign import CampaignConfigSchema

    refuse_too_few_seeds(CampaignConfigSchema.from_yaml(str(_seed_campaign(tmp_path, [1, 2, 3]))))


def test_a_list_checkpoint_from_on_a_train_arm_names_the_field():
    arm = _arm("o", "ssdu.yaml")
    arm.checkpoint_from = [Node(stage="pre", experiment="p", inject_as="sources")] * 2
    with pytest.raises(LifecycleOrderError, match="checkpoint_from"):
        refuse_illegal_order(
            _campaign(("pre", [], [_arm("p", "mae.yaml")]), ("obj", ["pre"], [arm])),
            RAW.__getitem__,
        )


def test_an_operation_with_more_parents_than_max_sources_is_refused_at_admission():
    arm = _arm("e", "ema.yaml", kind="operation")
    arm.checkpoint_from = [Node(stage="pre", experiment=n, inject_as="x") for n in ("p", "q")]
    cfg = _campaign(
        ("pre", [], [_arm("p", "mae.yaml"), _arm("q", "mae.yaml")]), ("avg", ["pre"], [arm])
    )
    with pytest.raises(LifecycleOrderError, match="at most 1"):
        refuse_illegal_order(cfg, RAW.__getitem__)


def _soup_campaign(tmp_path, n_parents):
    (tmp_path / "mae.yaml").write_text(yaml.safe_dump(RAW["ssdu.yaml"]))  # objective: a legal soup parent
    (tmp_path / "soup.yaml").write_text(yaml.safe_dump({"operation": "soup_uniform"}))
    parents = [{"name": f"p{i}", "config": str(tmp_path / "mae.yaml")} for i in range(n_parents)]
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text(
        yaml.safe_dump(
            {
                "name": "soup",
                "execution": "sequential",
                "output_dir": str(tmp_path / "out"),
                "stage_groups": [
                    {"name": "pre", "experiments": parents},
                    {
                        "name": "avg",
                        "depends_on": ["pre"],
                        "experiments": [
                            {
                                "name": "s",
                                "config": str(tmp_path / "soup.yaml"),
                                "kind": "operation",
                                "checkpoint_from": [
                                    {"stage": "pre", "experiment": f"p{i}"} for i in range(n_parents)
                                ],
                            }
                        ],
                    },
                ],
            }
        )
    )
    return campaign


def test_a_three_parent_soup_dry_run_injects_one_source_per_parent_in_order(
    tmp_path, _slurm_account
):
    scripts = []
    orchestrator = CampaignOrchestrator(base_dir=str(tmp_path), dry_run=True)
    orchestrator.slurm.submit_job = lambda script, **kw: scripts.append(script) or 0
    orchestrator.submit_campaign(str(_soup_campaign(tmp_path, 3)))
    soup = scripts[-1]
    assert "checkpoint-op run" in soup and f"--run-dir {tmp_path}/out/" in soup.replace("'", "")
    for i in range(3):
        assert f'PARENT_CHECKPOINT_{i}="$(python -m spectramr.cli.resolve_checkpoint' in soup
        assert f"/p{i}/checkpoints" in soup
    cmd = next(line for line in soup.splitlines() if line.startswith("TRAIN_CMD="))
    assert cmd.count("--source") == 3
    positions = [cmd.index(f"PARENT_CHECKPOINT_{i}") for i in range(3)]
    assert positions == sorted(positions)
    assert soup.index("/p0/checkpoints") < soup.index("/p1/checkpoints") < soup.index("/p2/checkpoints")
