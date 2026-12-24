"""Planted violations for ``model_kwargs_reach_the_constructor``: the judgement-to-severity map.

A refusal and a misplaced key, a key the constructor does not declare included (step 2b), are
ERRORs; a key a ``**kwargs`` constructor swallows is INFO.
The refusal plants are the ``kspace_cold_diffusion`` arms of #2047 and the attention-plan
refusals, judged on the kwargs the builder resolves.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders import kwarg_fate as kf
from spectramr.infrastructure.builders import model_kwarg_relocations as judge
from spectramr.infrastructure.builders.kwarg_fate import Fate, FateKind
from spectramr.infrastructure.builders.model_kwarg_relocations import Judgement, KwargClass
from spectramr.infrastructure.validation.witness import Tier, WitnessSubject, run_witnesses
from spectramr.infrastructure.validation.witness.checks import model_kwargs_fate_checks as mkc
from tests.utils.minimal_settings import _FIXTURE_DIR

_TIERS = frozenset({Tier.T0, Tier.T1})
_UNROLLED = {
    "force_pure_kspace": False,
    "condition_with_smaps": False,
    "kspace_geometry_planes": [],
    "attention_type": "none",
}


def _fake_subject() -> SimpleNamespace:
    return SimpleNamespace(settings=SimpleNamespace(model=SimpleNamespace(model_type="fake")))


def _j(kind: KwargClass, reason: str = "", misplaced: bool = False) -> Judgement:
    return Judgement(kind, Fate(FateKind.DELIVERED, reason=reason), reason, misplaced)


def _plant(monkeypatch: pytest.MonkeyPatch, judged: dict, refusals: list | None = None) -> None:
    monkeypatch.setattr(judge, "judge_model_kwargs", lambda settings: judged)
    monkeypatch.setattr(kf, "settings_kwarg_refusals", lambda settings: refusals or [])


def _failed(verdicts: list) -> dict[str, list]:
    out: dict[str, list] = {}
    for v in verdicts:
        if not v.passed:
            out.setdefault(v.severity.value, []).append(v)
    return out


def test_a_swallowed_key_is_reported_at_info(monkeypatch) -> None:
    _plant(
        monkeypatch,
        {"time_dim": _j(KwargClass.SWALLOWED, "into G.__init__(**kwargs)"), "depth": _j(KwargClass.DECLARED)},
    )
    failed = _failed(mkc.model_kwargs_reach_the_constructor(_fake_subject()))
    assert list(failed) == ["info"]
    (verdict,) = failed["info"]
    assert "time_dim" in verdict.message and "depth" not in verdict.message
    assert verdict.yaml_keys == ("model.model_kwargs.time_dim",)


def test_declared_keys_pass(monkeypatch) -> None:
    _plant(monkeypatch, {"depth": _j(KwargClass.DECLARED), "num_heads": _j(KwargClass.DECLARED)})
    (verdict,) = mkc.model_kwargs_reach_the_constructor(_fake_subject())
    assert verdict.passed is True


@pytest.mark.parametrize(
    ("model_kwargs", "needle"),
    [
        ({"freeze_vae": False}, "moved to model.warm_start.freeze_vae"),
        ({"dc_method": "hard"}, "duplicates physics.data_consistency.method"),
        ({"dc_method": "soft"}, "duplicates physics.data_consistency.method"),
    ],
)
def test_a_misplaced_key_is_an_error(model_kwargs: dict, needle: str) -> None:
    """PLANTED: a moved key, an equal and a differing SSOT copy, on a real settings object."""
    kw = {"backbone": {"type": "complex_unet", "params": {}}, "force_pure_kspace": True, **model_kwargs}
    error = _error(_subject(kw))
    assert error is not None and needle in error.message
    assert error.yaml_keys == tuple(f"model.model_kwargs.{k}" for k in model_kwargs)


def test_a_refusal_is_an_error_and_names_its_keys(monkeypatch) -> None:
    from spectramr.models.generators.kspace_cold_diffusion_generator import KwargRefusal

    refusals = [KwargRefusal(("gate",), "gate refused"), KwargRefusal((), "keyless")]
    _plant(monkeypatch, {"gate": _j(KwargClass.REFUSED, "gate refused")}, refusals)
    failed = _failed(mkc.model_kwargs_reach_the_constructor(_fake_subject()))
    (error,) = failed["error"]
    assert error.message == "gate refused | keyless"
    assert error.yaml_keys == ("model.model_kwargs.gate",)
    assert "info" not in failed  # REFUSED is not also listed as advisory


def test_an_unjudgeable_arm_stays_advisory(monkeypatch) -> None:
    def _raise(settings: object) -> dict:
        raise ValueError("conflict")

    _plant(monkeypatch, {})
    monkeypatch.setattr(judge, "judge_model_kwargs", _raise)
    (verdict,) = mkc.model_kwargs_reach_the_constructor(_fake_subject())
    assert verdict.passed is True and verdict.message.startswith("UNVERIFIED")


def test_registered_at_error_severity() -> None:
    from spectramr.infrastructure.validation.witness.registry import get_witness_registry

    witness = get_witness_registry().get(mkc._NAME)
    assert witness is not None and witness.severity.value == "error"


# --- refusals on real settings: the kwargs the builder resolves -----------------------


def _subject(
    model_kwargs: dict,
    model_type: str = "kspace_cold_diffusion",
    dc: dict | None = None,
    out_channels: int | None = None,
) -> WitnessSubject:
    base = yaml.safe_load((_FIXTURE_DIR / "reconstruction.yaml").read_text())
    base["model"] = {"model_type": model_type, "model_kwargs": model_kwargs}
    if out_channels is not None:
        base["model"]["out_channels"] = out_channels
    base.setdefault("physics", {})["data_consistency"] = dc or {"enabled": True, "method": "hard"}
    settings = TrainingSettings.settings_from_dict(base)
    return WitnessSubject.for_audit("arm.yaml", settings)


def _error(subject: WitnessSubject):
    errors = _failed(mkc.model_kwargs_reach_the_constructor(subject)).get("error", [])
    return errors[0] if errors else None


def test_a_key_the_constructor_does_not_declare_is_an_error() -> None:
    """PLANTED: complex_unet drops ``dropout`` unread; step 2b refuses it, naming the model."""
    kw = {"backbone": {"type": "complex_unet", "params": {}}, "force_pure_kspace": True, "dropout": 0.1}
    failed = _failed(mkc.model_kwargs_reach_the_constructor(_subject(kw)))
    (error,) = failed["error"]
    assert "model.model_kwargs.dropout" in error.message
    assert "'kspace_cold_diffusion'" in error.message
    assert error.yaml_keys == ("model.model_kwargs.dropout",)
    assert "dropout" not in " ".join(v.message for v in failed.get("info", []))


# The four arms of #2047, reduced to the keys that kill them.
@pytest.mark.parametrize(
    ("model_kwargs", "needle", "key"),
    [
        (
            {"backbone": {"type": "swin_diff_rec"}, "force_pure_kspace": True},
            "wrong domain",
            "force_pure_kspace",
        ),
        (
            {"backbone": {"type": "diff_varnet"}, "kspace_feature_norm": "rms"},
            "not 'diff_varnet'",
            "kspace_feature_norm",
        ),
        (
            {"backbone": {"type": "nafnet"}, "kspace_feature_norm": "rms"},
            "not 'nafnet'",
            "kspace_feature_norm",
        ),
    ],
)
def test_the_issue_arms_are_refused(model_kwargs: dict, needle: str, key: str) -> None:
    error = _error(_subject(model_kwargs))
    assert error is not None and needle in error.message
    assert f"model.model_kwargs.{key}" in error.yaml_keys


@pytest.mark.parametrize("backbone", ["e2e_varnet", "modl"])
@pytest.mark.parametrize(
    ("dc", "needle"),
    [
        ({"enabled": False, "method": "hard"}, "use_dc: false"),
        ({"enabled": True, "method": "soft"}, "dc_method="),
    ],
)
def test_a_dc_block_the_unrolled_backbones_refuse_fails_the_audit(backbone, dc, needle) -> None:
    """``physics.data_consistency`` reaches the rules only through the builder's resolver."""
    kw = {"backbone": {"type": backbone, "params": {}}, **_UNROLLED}
    assert _error(_subject(kw)) is None
    error = _error(_subject(kw, dc=dc))
    assert error is not None and needle in error.message


def test_an_ssot_conflict_the_builder_raises_on_is_a_refusal() -> None:
    kw = {"backbone": {"type": "complex_unet", "params": {}}, "force_pure_kspace": True, "dc_method": "soft"}
    error = _error(_subject(kw))
    assert error is not None and "physics.data_consistency" in error.message


def test_a_buildable_arm_passes() -> None:
    kw = {"backbone": {"type": "complex_unet", "params": {}}, "force_pure_kspace": True, "kspace_feature_norm": "rms"}
    assert _error(_subject(kw)) is None


# The attention_plan refusals the generator raises on, one per shape (PLANTED).
@pytest.mark.parametrize(
    ("model_kwargs", "out_channels", "needle"),
    [
        ({"backbone": {"type": "swin_diff_rec"}, "attention_type": "self"}, 8, "no attention seam"),
        ({"backbone": {"type": "unet"}, "attention_type": "self"}, 8, "ConfigurableResidualBlock"),
        (
            {"backbone": {"type": "complex_unet", "params": {}}, "force_pure_kspace": True, "attention_type": "spatial"},
            8,
            "registered only at ['up']",
        ),
        (
            {
                "backbone": {"type": "complex_unet", "params": {}},
                "force_pure_kspace": True,
                "attention_type": "bridge_only",
            },
            2,
            "needs out_channels >= 4",
        ),
        (
            {"backbone": {"type": "complex_unet", "params": {}}, "force_pure_kspace": True, "attention_type": "bogus"},
            8,
            "is unknown",
        ),
    ],
)
def test_an_attention_the_plan_refuses_fails_the_audit(model_kwargs, out_channels, needle) -> None:
    subject = _subject(model_kwargs, out_channels=out_channels)
    error = _error(subject)
    assert error is not None and needle in error.message
    assert judge.judge_model_kwargs(subject.settings)["attention_type"].kind is KwargClass.REFUSED


def test_a_bridge_only_arm_with_two_complex_coils_passes() -> None:
    kw = {"backbone": {"type": "complex_unet", "params": {}}, "force_pure_kspace": True, "attention_type": "bridge_only"}
    assert _error(_subject(kw, out_channels=8)) is None


def test_the_audit_gate_schedules_it_and_fails_the_arm() -> None:
    """Reachability: the T0/T1 ladder ``spectramr audit`` runs calls the witness."""
    subject = _subject({"backbone": {"type": "diff_varnet"}, "kspace_feature_norm": "rms"})
    verdicts = [v for v in run_witnesses(subject, tiers=_TIERS) if v.witness_name == mkc._NAME]
    assert any(not v.passed and v.severity.value == "error" for v in verdicts)


def _multi_contrast_subject(backbone: str = "complex_unet", **kw: object) -> WitnessSubject:
    base = yaml.safe_load((_FIXTURE_DIR / "reconstruction.yaml").read_text())
    base["model"] = {
        "model_type": "kspace_cold_diffusion",
        "model_kwargs": {"backbone": {"type": backbone, "params": {}}, **kw},
    }
    base.setdefault("physics", {})["data_consistency"] = {"enabled": True, "method": "hard"}
    base.setdefault("data", {})["multi_contrast"] = {"enabled": True, "n_contrasts": 3}
    return WitnessSubject.for_audit("arm.yaml", TrainingSettings.settings_from_dict(base))


def test_the_refusals_resolve_the_kwargs_exactly_as_the_builder_does(monkeypatch) -> None:
    """The num_contrasts step (3b') depends on model_cls; the audit must pass what the
    build passes, so its verdict on that key is the build's."""
    import torch

    import spectramr.infrastructure.builders.generator_kwargs as gk
    from spectramr.infrastructure.training.builders import model_builder as mb

    class _StopError(Exception):
        pass

    real = gk.resolve_generator_kwargs
    seen: dict[str, dict] = {}

    def as_audit(config, **kw):
        seen.setdefault("audit", kw)  # the build's misplaced check resolves again
        return real(config, **kw)

    def as_build(config, **kw):
        seen["build"] = {k: v for k, v in kw.items() if k != "device"}
        raise _StopError

    subject = _multi_contrast_subject(force_pure_kspace=True)
    monkeypatch.setattr(gk, "resolve_generator_kwargs", as_audit)
    monkeypatch.setattr(mb, "resolve_generator_kwargs", as_build)
    kf.settings_kwarg_refusals(subject.settings)
    with pytest.raises(ValueError, match="Failed to create generator"):
        mb.ModelBuilder(subject.settings, torch.device("cpu")).build_generator()
    assert seen["audit"] == seen["build"]
    assert seen["build"]["model_cls"] is not None


def test_a_chain_backbone_that_ignores_the_injected_width_fails_the_audit() -> None:
    """PLANTED: the width injected from the data block reaches the backbone rules at audit."""
    error = _error(_multi_contrast_subject("diff_varnet_kan"))
    assert error is not None and "num_contrasts=3" in error.message


def test_a_resolver_configuration_error_is_a_refusal_not_a_crash(monkeypatch) -> None:
    import spectramr.infrastructure.builders.generator_kwargs as gk
    from spectramr.domain.exceptions import ConfigurationError

    def refuse(config, **kw):
        raise ConfigurationError("data.processing declares no kspace_percentile")

    monkeypatch.setattr(gk, "resolve_generator_kwargs", refuse)
    error = _error(_subject({"backbone": {"type": "complex_unet", "params": {}}}))
    assert error is not None and "ConfigurationError: data.processing" in error.message


def test_other_model_types_are_not_judged_by_the_refusal_rules() -> None:
    """``unet`` declares no ``model_kwarg_refusals``; its kwargs keep advisory fates."""
    subject = _subject({"backbone": {"type": "diff_varnet"}, "kspace_feature_norm": "rms"}, "unet")
    assert kf.settings_kwarg_refusals(subject.settings) == []


# --- the two fates the legacy inert-knob checks used to report (PLANTED) --------------


def _advisories(subject: WitnessSubject) -> list:
    verdicts = mkc.model_kwargs_reach_the_constructor(subject)
    assert not _failed(verdicts).get("error"), "an advisory fate must never be an error"
    return _failed(verdicts).get("info", [])


def test_a_named_parameter_the_generator_never_reads_is_accepted_silently() -> None:
    """The static unread read is retired with the fate machinery: a named parameter is declared."""
    kw = {"backbone": {"type": "complex_unet", "params": {}}, "force_pure_kspace": True, "activation": "complex"}
    subject = _subject(kw)
    assert judge.judge_model_kwargs(subject.settings)["activation"].kind is KwargClass.DECLARED
    assert _advisories(subject) == []


def test_a_dc_knob_inert_under_the_resolved_method_is_reported_at_info() -> None:
    kw = {"backbone": {"type": "complex_unet", "params": {}}, "force_pure_kspace": True}
    (info,) = _advisories(_subject(kw, dc={"enabled": True, "method": "hard", "weight": 0.5}))
    assert info.yaml_keys == ("physics.data_consistency.weight",)
    assert "dc_method='hard'" in info.message


def test_a_dc_knob_read_under_the_resolved_method_is_not_reported() -> None:
    kw = {"backbone": {"type": "complex_unet", "params": {}}, "force_pure_kspace": True}
    assert _advisories(_subject(kw, dc={"enabled": True, "method": "soft", "weight": 0.5})) == []


def test_the_audit_ladder_carries_the_dc_advisory_without_failing_the_arm() -> None:
    """Reachability and severity: INFO, so neither ``report.passed`` nor the warnings move."""
    from spectramr.infrastructure.validation.strict_audit import audit_exit_code, audit_report

    kw = {"backbone": {"type": "complex_unet", "params": {}}, "force_pure_kspace": True}
    subject = _subject(kw, dc={"enabled": True, "method": "hard", "weight": 0.5})
    verdicts = [v for v in run_witnesses(subject, tiers=_TIERS) if v.witness_name == mkc._NAME]
    assert any("physics.data_consistency.weight" in v.yaml_keys for v in verdicts)
    assert all(v.severity.value == "info" for v in verdicts if not v.passed)
    report = audit_report("arm.yaml", subject.settings)
    dc = [r for r in report.results if "physics.data_consistency.weight" in (r.yaml_keys or [])]
    assert dc and all(r.severity == "info" for r in dc)
    assert audit_exit_code(report, strict=True) == audit_exit_code(
        audit_report("arm.yaml", _subject(kw).settings), strict=True
    )
