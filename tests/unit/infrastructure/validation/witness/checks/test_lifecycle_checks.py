"""SPEC-LIFECYCLE-001 X4: the meta-witness prototype, one test per planted violation.

Plants are literal registries and capability tables, never a tmp tree. The strategy half is real
(the plants are flipped); the operation half is real since the operation registry landed.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from spectramr.config.schemas.enums import LifecycleStage as S
from spectramr.infrastructure.validation.witness.checks import lifecycle_checks as proto
from spectramr.infrastructure.validation.witness.registry import (
    Applicability,
    Stage,
    Subject,
    Tier,
    Witness,
    WitnessRegistry,
    WitnessVerdict,
    get_witness_registry,
)
from spectramr.models.capabilities import StrategyCapabilities as Caps

def _witness(name: str, *, tiers=(Tier.T1,), applicability=None) -> Witness:
    return Witness(
        name=name,
        fn=lambda s: WitnessVerdict(name, True, ""),
        category="test",
        stage=Stage.EXECUTE,
        tiers=frozenset(tiers),
        subjects=frozenset({Subject.CONFIG}),
        applicability=applicability or Applicability(),
    )


@pytest.fixture
def registry() -> WitnessRegistry:
    reg = WitnessRegistry()
    reg.register(_witness("lora_merge_exact"))
    return reg


def _run(classes, registry, **kw):
    cfg = kw.pop("config", {"training": {"training_mode": "gan"}})
    return proto.check_lifecycle_declarations(classes, registry=registry, config=cfg, **kw)


def test_clean_declarations_yield_no_findings(registry) -> None:
    classes = {
        "a": Caps(lifecycle_stage=S.ADAPT, required_witnesses=("lora_merge_exact",)),
        "b": Caps(lifecycle_stage=S.OBJECTIVE),
    }
    assert _run(classes, registry) == []


def test_plant_class_without_stage_outside_the_baseline(registry) -> None:
    findings = _run({"orphan": Caps()}, registry)
    assert [v.passed for v in findings] == [False]
    assert "orphan" in findings[0].message


def test_baselined_unannotated_class_is_tolerated(registry) -> None:
    assert _run({"orphan": Caps()}, registry, unannotated_baseline={"orphan"}) == []


def test_plant_stale_baseline_entry(registry) -> None:
    findings = _run(
        {"done": Caps(lifecycle_stage=S.OBJECTIVE)}, registry, unannotated_baseline={"done"}
    )
    assert len(findings) == 1 and "done" in findings[0].message


def test_plant_required_witness_name_that_does_not_resolve(registry) -> None:
    caps = Caps(lifecycle_stage=S.ADAPT, required_witnesses=("no_such_witness",))
    findings = _run({"x": caps}, registry)
    assert len(findings) == 1 and "no_such_witness" in findings[0].message


def test_plant_required_witness_filtered_out_by_applicability() -> None:
    reg = WitnessRegistry()
    reg.register(
        _witness("gan_only", applicability=Applicability(training_modes=frozenset({"gan"})))
    )
    caps = Caps(lifecycle_stage=S.ADAPT, required_witnesses=("gan_only",))
    findings = _run({"x": caps}, reg, config={"training": {"training_mode": "diffusion"}})
    assert len(findings) == 1 and "gan_only" in findings[0].message


def test_plant_required_t2_5_witness_without_probe_artifact() -> None:
    reg = WitnessRegistry()
    reg.register(_witness("fires", tiers=(Tier.T2_5,)))
    caps = Caps(lifecycle_stage=S.COMPRESS, required_witnesses=("fires",))
    findings = _run({"x": caps}, reg)
    assert len(findings) == 1 and "fires" in findings[0].message
    assert _run({"x": caps}, reg, probe_artifacts={"fires"}) == []


def test_plant_non_root_stage_naming_no_witness(registry) -> None:
    findings = _run({"x": Caps(lifecycle_stage=S.CALIBRATE)}, registry)
    assert len(findings) == 1 and "x" in findings[0].message


def _ops(required, registry, scheduled):
    return proto.check_operations_schedule_witnesses(
        required, registry=registry, schedule=lambda name: scheduled.get(name, ())
    )


def test_operation_with_its_witness_scheduled_is_clean(registry) -> None:
    assert _ops({"ema_select": ("lora_merge_exact",)}, registry, {"ema_select": ("lora_merge_exact",)}) == []


def test_plant_operation_that_schedules_zero_witnesses(registry) -> None:
    findings = _ops({"ema_select": ("lora_merge_exact",)}, registry, {})
    assert [v.passed for v in findings] == [False]
    assert "ema_select" in findings[0].message and "zero" in findings[0].message


def test_plant_operation_with_no_required_witness(registry) -> None:
    findings = _ops({"ema_select": ()}, registry, {"ema_select": ("lora_merge_exact",)})
    assert len(findings) == 1 and "ema_select" in findings[0].message


def test_plant_operation_requiring_an_unregistered_witness(registry) -> None:
    findings = _ops({"fit_ood_gate": ("gate_table_hash",)}, registry, {"fit_ood_gate": ("other",)})
    assert len(findings) == 1 and "gate_table_hash" in findings[0].message


def test_plant_required_witness_unschedulable_on_the_operation(registry) -> None:
    # registered, but a training-only Applicability keeps it off the operation config
    findings = _ops({"ema_select": ("lora_merge_exact",)}, registry, {"ema_select": ("other",)})
    assert len(findings) == 1 and "unschedulable" in findings[0].message


def test_witness_entry_point_walks_the_strategy_table() -> None:
    from spectramr.infrastructure.validation.witness.subject import WitnessSubject

    assert isinstance(proto.lifecycle_witnesses_resolve(WitnessSubject.for_ci(None, {})), list)


def test_the_witness_is_registered_as_a_t0_meta_check() -> None:
    w = get_witness_registry().get(proto.WITNESS_NAME)
    assert w is not None
    assert (w.stage, w.tiers, w.subjects) == (Stage.META, {Tier.T0}, {Subject.NONE})


def test_the_witness_is_reachable_from_a_cold_import_and_fires_on_a_real_strategy() -> None:
    code = (
        "import spectramr.infrastructure.validation.witness as w;"
        "from spectramr.infrastructure.validation.witness import Tier, WitnessSubject, run_witnesses;"
        "cfg={'training': {'strategy_class': 'calibration'}};"
        "s=WitnessSubject.for_ci(None, cfg);"
        f"names={{x.name for x in w.scheduled_witnesses(s, tiers=frozenset({{Tier.T0}}))}};"
        f"print('{proto.WITNESS_NAME}' in names, [v for v in run_witnesses(s, tiers=frozenset({{Tier.T0}})) if v.witness_name == '{proto.WITNESS_NAME}'])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True []"


def test_a_strategy_that_does_not_resolve_is_not_this_witnesss_finding() -> None:
    from spectramr.infrastructure.validation.witness.subject import WitnessSubject

    cfg = {"training": {"strategy_class": "no_such_strategy_g3"}}
    assert proto.lifecycle_witnesses_resolve(WitnessSubject.for_ci(None, cfg)) == []
    assert proto.lifecycle_witnesses_resolve(WitnessSubject.for_ci(None, {})) == []


def test_an_unimportable_class_is_a_finding_not_a_crash(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    monkeypatch.setattr(
        TrainingStrategyFactory, "STRATEGY_CLASS_PATHS", {"x": "spectramr.no_such_module_g3.Cls"}
    )
    table, broken = proto.strategy_capability_table()
    assert table == {} and len(broken) == 1 and "no_such_module_g3" in broken[0].message


def test_the_annotated_calibration_strategy_passes_its_own_witness() -> None:
    from spectramr.infrastructure.validation.witness.subject import WitnessSubject

    cfg = {"training": {"strategy_class": "calibration"}}
    assert proto.lifecycle_witnesses_resolve(WitnessSubject.for_ci(None, cfg)) == []
