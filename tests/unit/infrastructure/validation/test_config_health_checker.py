"""Unit tests for ConfigHealthChecker.check_domain_alignment.

These tests pin the channel-mapping table that lives in
``ConfigHealthChecker.check_domain_alignment``. The checker mirrors the
runtime behavior of the data layer's coil processing
— if those two ever drift, this validator silently emits the wrong
expected count and the pre-flight DomainMismatch protection becomes a
false sense of security.

Tests use ``SimpleNamespace`` rather than a real ``TrainingSettings``:
the checker only reads a handful of attributes, and a real settings
object would force us to satisfy many unrelated schema requirements,
making the tests fragile to v6.0 schema evolution.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from spectramr.config.schemas.seeds import RunSeedsSchema
from spectramr.infrastructure.validation.config_health_checker import (
    ConfigHealthChecker,
    HealthCheckReport,
    HealthCheckResult,
    validate_config_health,
)
from tests.utils.config_block_stub import block_stub
from tests.utils.data_config_stub import DataConfigStub
from tests.utils.manifest_v1 import build_npy_manifest
from tests.utils.repo_scripts import require_repo_file


def _make_config(
    *,
    coil_processing_mode: str = "rss",
    dataset_type: str = "fastmri_kspace",
    num_virtual_coils: int = 4,
    in_channels: int = 2,
    out_channels: int | None = 2,
    target_channels: int | None = None,
    model_type: str = "unet",
    output_domain: str | None = None,
    strategy_class: str | None = None,
) -> Any:
    """Build a minimal config-shaped object for the checker.

    The kwargs stay FLAT (that is how every caller below reads), but the object
    is assembled in the schema's real NESTED shape via the shared
    ``DataConfigStub``: the checker walks ``data.coils.*`` / ``data.domain.*`` /
    ``data.split.*`` / ``data.sampling.*``, and a stand-in still carrying those
    flat is a shape no config produces -- it would be testing the wrong
    question. Using the shared stub means a sub-block added by a later phase
    arrives here for free instead of as thirty ``no attribute`` failures.
    """
    data_kwargs: dict[str, Any] = {
        "dataset_type": dataset_type,
        "coil_processing_mode": coil_processing_mode,
        "num_virtual_coils": num_virtual_coils,
    }
    if target_channels is not None:
        data_kwargs["target_channels"] = target_channels

    losses = (
        SimpleNamespace(policy=SimpleNamespace(output_domain=output_domain))
        if output_domain is not None
        else None
    )

    return SimpleNamespace(
        data=DataConfigStub(**data_kwargs),
        model=SimpleNamespace(
            in_channels=in_channels,
            out_channels=out_channels,
            model_type=model_type,
            spatial_dims=2,
            model_fields_set=set(),
        ),
        losses=losses,
        training=SimpleNamespace(strategy_class=strategy_class),
    )


def test_the_stand_in_mirrors_the_real_data_schema() -> None:
    """``_make_config``'s ``data`` stand-in must have the shape a real one has.

    A SimpleNamespace agrees with the schema only until someone moves a field.
    Phase 9a moved the coil knobs to ``data.coils.*`` and this file's stand-in
    kept them flat, so 32 checks were being exercised against a shape nothing
    produces -- they read a legacy path, got a ``getattr`` default, and asserted
    on the answer to the wrong question.

    Asserts the ATTRIBUTE PATHS the checker actually walks, not the whole
    schema: a stand-in is allowed to be minimal, it is not allowed to be a
    different shape.
    """
    from spectramr.config.settings import TrainingSettings
    from tests.unit.config.test_settings import _minimal_config

    real = TrainingSettings(**_minimal_config()).data
    stand_in = _make_config().data

    for path in ("coils.processing_mode", "coils.num_virtual_coils", "dataset_type"):
        node_real: Any = real
        node_fake: Any = stand_in
        for part in path.split("."):
            assert hasattr(node_real, part), f"real schema lost {path!r}"
            assert hasattr(node_fake, part), (
                f"stand-in is missing {path!r} -- the real schema has it, so "
                "every check reading that path is being tested against a shape "
                "no config produces"
            )
            node_real = getattr(node_real, part)
            node_fake = getattr(node_fake, part)


def _errors(results: list[HealthCheckResult]) -> list[HealthCheckResult]:
    return [r for r in results if not r.passed and r.severity == "error"]


def _warnings(results: list[HealthCheckResult]) -> list[HealthCheckResult]:
    return [r for r in results if not r.passed and r.severity == "warning"]


class TestPassedResultSeverityLabelling:
    """``report.warnings`` counts only ``not passed`` results, so a
    ``passed=True`` result labelled 'warning' is an invisible non-warning. The
    registry-unavailable capability skips therefore use 'info', not 'warning'."""

    def test_passed_true_warning_is_not_surfaced(self) -> None:
        report = HealthCheckReport()
        report.results.append(
            HealthCheckResult(
                passed=True,
                check_name="skip",
                message="registry unavailable",
                severity="warning",
            )
        )
        # The mislabelled "warning" never appears in report.warnings.
        assert report.warnings == []

    def test_info_labelled_skip_is_honest(self) -> None:
        report = HealthCheckReport()
        report.results.append(
            HealthCheckResult(
                passed=True,
                check_name="skip",
                message="registry unavailable",
                severity="info",
            )
        )
        # An info-labelled skip is also not a warning — but honestly so.
        assert report.warnings == []
        assert report.results[0].severity == "info"


class TestRankComesFromTheRegistry:
    """The 1-D exemption reads the rank the run builds, not the raw YAML default."""

    @staticmethod
    def _native(monkeypatch: pytest.MonkeyPatch, ranks: tuple[int, ...]) -> None:
        from spectramr.models import registry_capability_queries

        caps = SimpleNamespace(spatial_dims=ranks)
        monkeypatch.setattr(
            registry_capability_queries, "get_model_capabilities", lambda _name: caps
        )

    def test_a_1d_native_model_without_the_yaml_key_is_exempt(self, monkeypatch) -> None:
        self._native(monkeypatch, (1,))
        config = _make_config(coil_processing_mode="rss", in_channels=8, out_channels=8)
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert _errors(results) == [] and "1-D" in results[0].message

    def test_an_explicit_rank_the_model_cannot_run_is_an_error(self, monkeypatch) -> None:
        self._native(monkeypatch, (3,))
        config = _make_config()
        config.model.model_fields_set = {"spatial_dims"}
        errs = _errors(ConfigHealthChecker().check_domain_alignment(config))
        assert len(errs) == 1 and "contradicts" in errs[0].message


class TestRSSMode:
    def test_in_channels_2_passes(self) -> None:
        config = _make_config(coil_processing_mode="rss", in_channels=2, out_channels=2)
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert _errors(results) == []

    def test_in_channels_8_fails(self) -> None:
        # Common bug: developer leaves in_channels=8 from multi-coil run
        # but switches coil mode to 'rss' which collapses to 2 channels.
        config = _make_config(coil_processing_mode="rss", in_channels=8, out_channels=8)
        results = ConfigHealthChecker().check_domain_alignment(config)
        errs = _errors(results)
        assert len(errs) == 2  # in_channels and out_channels both mismatch
        assert any("in_channels=8" in e.message for e in errs)
        assert any("out_channels=8" in e.message for e in errs)


class TestMagnitudeMode:
    def test_in_channels_1_passes(self) -> None:
        config = _make_config(coil_processing_mode="magnitude", in_channels=1, out_channels=1)
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert _errors(results) == []

    def test_in_channels_2_fails(self) -> None:
        config = _make_config(coil_processing_mode="magnitude", in_channels=2, out_channels=2)
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert len(_errors(results)) >= 1


class TestVFComplexStackingDoubling:
    """VF-family strategies (virtual_fiducial / motion_meta / vf_admm / ib_vf)
    real-stack a 1-channel complex magnitude into 2 real channels before the
    generator. For rss_image/magnitude (1 complex channel) the model-visible
    count is therefore 2 — the audit must expect 2, not 1, or it converts a
    runtime DomainMismatch crash into a (worse) silent audit skip. Guarded on
    ``expected_channels == 1`` so svd arms (already 2*N real) are unaffected.
    Reproduces the 2026-05-24 VF dispatch channel-mismatch failures."""

    VF_STRATEGY = (
        "spectramr.infrastructure.training.strategies."
        "virtual_fiducial_strategy.ConcreteVirtualFiducialStrategy"
    )
    MOTION_META_STRATEGY = (
        "spectramr.infrastructure.training.strategies."
        "motion_meta_strategy.ConcreteMotionMetaTrainingStrategy"
    )

    def test_rss_image_in2_out2_passes_under_vf_strategy(self) -> None:
        config = _make_config(
            coil_processing_mode="rss_image",
            in_channels=2,
            out_channels=2,
            target_channels=1,
            strategy_class=self.VF_STRATEGY,
        )
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert _errors(results) == []
        assert _warnings(results) == []

    def test_rss_image_in1_fails_under_vf_strategy(self) -> None:
        # The original bug: in_channels=1 audits clean naively but crashes at
        # the first forward (model got 2 channels). The doubling makes the
        # audit reject in=1 up front.
        config = _make_config(
            coil_processing_mode="rss_image",
            in_channels=1,
            out_channels=1,
            target_channels=1,
            strategy_class=self.VF_STRATEGY,
        )
        errs = _errors(ConfigHealthChecker().check_domain_alignment(config))
        assert any("in_channels=1" in e.message for e in errs)

    def test_motion_meta_strategy_also_doubles(self) -> None:
        config = _make_config(
            coil_processing_mode="rss_image",
            in_channels=2,
            out_channels=2,
            target_channels=1,
            strategy_class=self.MOTION_META_STRATEGY,
        )
        assert _errors(ConfigHealthChecker().check_domain_alignment(config)) == []

    def test_svd_vf_arm_not_doubled(self) -> None:
        # svd delivers 2*num_virtual_coils real channels already; the strategy
        # round-trips them (no net doubling), so in=8 stays correct and in=16
        # would be wrong.
        ok = _make_config(
            coil_processing_mode="svd",
            num_virtual_coils=4,
            in_channels=8,
            out_channels=8,
            target_channels=1,
            strategy_class=self.VF_STRATEGY,
        )
        assert _errors(ConfigHealthChecker().check_domain_alignment(ok)) == []
        doubled = _make_config(
            coil_processing_mode="svd",
            num_virtual_coils=4,
            in_channels=16,
            out_channels=16,
            strategy_class=self.VF_STRATEGY,
        )
        assert len(_errors(ConfigHealthChecker().check_domain_alignment(doubled))) >= 1

    def test_rss_image_in1_passes_without_vf_strategy(self) -> None:
        # A non-VF strategy (e.g. TTO) operates on the 1-ch magnitude directly,
        # so in=1 must remain valid — the doubling is strategy-scoped.
        config = _make_config(
            coil_processing_mode="rss_image",
            in_channels=1,
            out_channels=1,
            target_channels=1,
            strategy_class="spectramr.infrastructure.training.strategies."
            "tto_strategy.ConcreteTTOStrategy",
        )
        assert _errors(ConfigHealthChecker().check_domain_alignment(config)) == []

    # ── distillation_strategy regression (cluster smoke 20260605, job 7095209) ──
    # ConcreteDistillationStrategy._compute_losses_impl real-stacks the
    # twin-corrupted complex image (cat([real, imag])), so an rss_image 1-ch
    # magnitude becomes 2 model-visible channels — exactly like the VF family.
    # It was missing from _COMPLEX_STACKING_STRATEGY_MARKERS, so the audit
    # expected in=1 and rejected the correct in=2 for eval_c2/c3/c7 + exp_c4.
    DISTILLATION_STRATEGY = (
        "spectramr.infrastructure.training.strategies."
        "distillation_strategy.ConcreteDistillationStrategy"
    )

    def test_a_vf_arm_named_only_by_training_mode_also_doubles(self) -> None:
        """The substring list read ``strategy_class`` only, so an arm that names
        its strategy by ``training_mode`` was never doubled. The strategy class's
        ``synthesises_model_input`` is read whichever rung resolves it."""
        config = _make_config(
            coil_processing_mode="rss_image",
            in_channels=1,
            out_channels=1,
            target_channels=1,
        )
        config.training.training_mode = "virtual_fiducial"
        errs = _errors(ConfigHealthChecker().check_domain_alignment(config))
        assert any("in_channels=1" in e.message for e in errs)

    def test_rss_image_in2_out2_passes_under_distillation(self) -> None:
        config = _make_config(
            coil_processing_mode="rss_image",
            in_channels=2,
            out_channels=2,
            target_channels=1,
            strategy_class=self.DISTILLATION_STRATEGY,
        )
        assert _errors(ConfigHealthChecker().check_domain_alignment(config)) == []

    def test_rss_image_in1_fails_under_distillation(self) -> None:
        config = _make_config(
            coil_processing_mode="rss_image",
            in_channels=1,
            out_channels=1,
            target_channels=1,
            strategy_class=self.DISTILLATION_STRATEGY,
        )
        errs = _errors(ConfigHealthChecker().check_domain_alignment(config))
        assert any("in_channels=1" in e.message for e in errs)


class TestSVDMode:
    def test_matching_virtual_coils_passes(self) -> None:
        config = _make_config(
            coil_processing_mode="svd",
            num_virtual_coils=4,
            in_channels=8,  # 2 * 4
            out_channels=8,
        )
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert _errors(results) == []

    def test_mismatched_virtual_coils_fails(self) -> None:
        config = _make_config(
            coil_processing_mode="svd",
            num_virtual_coils=8,
            in_channels=4,  # would expect 16
            out_channels=4,
        )
        results = ConfigHealthChecker().check_domain_alignment(config)
        errs = _errors(results)
        assert len(errs) >= 1
        assert any("expected=16" in e.message for e in errs)


class TestFlattenMode:
    def test_even_in_channels_passes_as_info(self) -> None:
        # Cannot derive expected count without knowing physical coil count,
        # but parity check (even) must pass.
        config = _make_config(coil_processing_mode="flatten", in_channels=8, out_channels=8)
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert _errors(results) == []
        assert any(r.severity == "info" for r in results)

    def test_odd_in_channels_fails(self) -> None:
        config = _make_config(coil_processing_mode="flatten", in_channels=7, out_channels=7)
        results = ConfigHealthChecker().check_domain_alignment(config)
        errs = _errors(results)
        assert len(errs) == 1
        assert "odd" in errs[0].message


class TestNoneMode:
    def test_kspace_with_too_few_channels_fails(self) -> None:
        config = _make_config(
            coil_processing_mode="none",
            dataset_type="fastmri_kspace",
            in_channels=1,
            out_channels=1,
        )
        results = ConfigHealthChecker().check_domain_alignment(config)
        errs = _errors(results)
        assert len(errs) == 1
        assert "minimum 2" in errs[0].message

    def test_kspace_with_enough_channels_passes_as_info(self) -> None:
        config = _make_config(
            coil_processing_mode="none",
            dataset_type="fastmri_kspace",
            in_channels=8,
            out_channels=8,
        )
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert _errors(results) == []
        assert any(r.severity == "info" for r in results)


class TestSyntheticDataset:
    def test_skips_strict_check(self) -> None:
        # synthetic generators have varied channel semantics — skip check.
        config = _make_config(
            coil_processing_mode="rss",  # would normally force in_channels=2
            dataset_type="synthetic",
            in_channels=42,  # bogus value should NOT trigger an error
            out_channels=99,
        )
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert _errors(results) == []
        assert any(r.severity == "info" for r in results)


class TestModelTypeAllowlist:
    def test_evidential_unet_skips_out_channels_check(self) -> None:
        # evidential_unet emits 4 outputs per pixel (mean, v, alpha, beta)
        # so out_channels intentionally differs from in_channels.
        config = _make_config(
            coil_processing_mode="rss",
            in_channels=2,
            out_channels=8,  # 4 * 2 — would normally fail
            model_type="evidential_unet",
        )
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert _errors(results) == []

    def test_unknown_model_still_enforces_out_channels_match(self) -> None:
        config = _make_config(
            coil_processing_mode="rss",
            in_channels=2,
            out_channels=8,
            model_type="unet",  # not on allowlist
        )
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert any("out_channels=8" in e.message and not e.passed for e in results)


class TestTargetChannelsCarveOut:
    def test_image_domain_magnitude_target_acceptable(self) -> None:
        # rss + image-domain loss + target=1 (magnitude) is the canonical
        # "complex prediction reduced to magnitude for the loss" pattern.
        config = _make_config(
            coil_processing_mode="rss",
            in_channels=2,
            out_channels=2,
            target_channels=1,
            output_domain="image",
        )
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert _warnings(results) == []  # target_channels mismatch suppressed

    def test_kspace_domain_target_one_is_rss_reference_convention(self) -> None:
        # 2026-05-05: the carve-out was extended from output_domain='image'
        # to ALL output_domain values. The standard fastMRI RSS-magnitude
        # reference convention is universal: strategies (kspace_cold_diffusion,
        # VarNet, ...) RSS-combine multi-coil model output to a 1-ch
        # magnitude before comparing to the 1-ch target, regardless of
        # the loss-side declared output_domain.
        config = _make_config(
            coil_processing_mode="rss",
            in_channels=2,
            out_channels=2,
            target_channels=1,
            output_domain="kspace",
        )
        results = ConfigHealthChecker().check_domain_alignment(config)
        warns = _warnings(results)
        assert not any("target_channels=1" in w.message for w in warns), (
            "target_channels=1 should be tolerated under RSS-reference convention"
        )


class TestEarlyReturns:
    def test_no_data_section_returns_empty(self) -> None:
        config: Any = SimpleNamespace(
            data=None,
            model=SimpleNamespace(in_channels=2, out_channels=2, model_type="unet"),
            losses=None,
        )
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert results == []

    def test_no_in_channels_returns_empty(self) -> None:
        config = _make_config(in_channels=None)  # type: ignore[arg-type]
        results = ConfigHealthChecker().check_domain_alignment(config)
        assert results == []


class TestValidateConfigHealthReturnsReport:
    """Pin the H1 refactor: validate_config_health must return the report.

    The pipeline relies on ``report.errors`` filtering by ``check_name``
    to fail fast on domain mismatches. If this contract regresses to a
    bool, the fail-fast in ``train.py`` is silently bypassed.
    """

    def test_returns_report_not_bool(self) -> None:
        # A known-failing config (rss + 8 channels): the caller must be able to
        # introspect domain_alignment errors off the returned report.
        #
        # Built from the REAL schema rather than a SimpleNamespace. This test
        # drives `run_all_checks`, which touches every top-level block, so a
        # hand-built stand-in has to grow a new attribute every time a phase
        # adds a sub-block -- it broke on `data.coils` (phase 9a) and then
        # immediately on `optimization.precision` (phase 8). A real
        # TrainingSettings tracks the schema by construction.
        from spectramr.config.settings import TrainingSettings
        from tests.unit.config.test_settings import _minimal_config

        raw = _minimal_config()
        raw.setdefault("data", {}).update(
            {
                "coils": {"processing_mode": "rss", "num_virtual_coils": 4},
                "dataset_type": "fastmri_kspace",
            }
        )
        raw.setdefault("model", {}).update(
            {"model_type": "unet", "in_channels": 8, "out_channels": 8}
        )
        raw.setdefault("training", {}).setdefault("training_mode", "reconstruction")
        config = TrainingSettings(**raw)
        assert config.data.coils.processing_mode == "rss", "fixture drifted"

        report = validate_config_health(config)

        assert isinstance(report, HealthCheckReport)
        assert not report.passed
        domain_errors = [r for r in report.errors if r.check_name == "domain_alignment"]
        assert len(domain_errors) >= 1, (
            f"Expected at least one domain_alignment error, got: {report.errors}"
        )


@pytest.mark.parametrize(
    ("coil_mode", "in_ch", "expected_passes"),
    [
        ("rss", 2, True),
        ("rss", 4, False),
        ("magnitude", 1, True),
        ("magnitude", 2, False),
        ("svd", 8, True),  # 2 * num_virtual_coils=4
        ("svd", 6, False),
        ("flatten", 8, True),  # parity check only
        ("flatten", 7, False),
    ],
)
def test_in_channels_branches(coil_mode: str, in_ch: int, expected_passes: bool) -> None:
    """Smoke-test the channel-derivation table across modes."""
    config = _make_config(coil_processing_mode=coil_mode, in_channels=in_ch, out_channels=in_ch)
    results = ConfigHealthChecker().check_domain_alignment(config)
    has_error = any(not r.passed and r.severity == "error" for r in results)
    assert has_error != expected_passes, (
        f"coil_mode={coil_mode}, in_ch={in_ch}: "
        f"expected_passes={expected_passes}, has_error={has_error}\n"
        f"results={[(r.passed, r.severity, r.message) for r in results]}"
    )


# ---------------------------------------------------------------------------
# VF campaign Phase 1: checkpoint_existence (CW-2) + marker_subspace_conditioning (I-5)
# ---------------------------------------------------------------------------


def test_checkpoint_existence_no_dependency_info_passes():
    """An arm declaring no checkpoint/basis info-passes (synthetic-injection arms)."""
    cfg = SimpleNamespace()
    res = ConfigHealthChecker().check_checkpoint_existence(cfg)
    assert res.passed and res.severity == "info"


def test_checkpoint_existence_present_passes(tmp_path):
    ckpt = tmp_path / "teacher.ckpt"
    ckpt.write_text("x")
    cfg = SimpleNamespace(model=SimpleNamespace(checkpoint_path=str(ckpt)))
    res = ConfigHealthChecker().check_checkpoint_existence(cfg)
    assert res.passed and res.severity == "info"


def test_checkpoint_existence_missing_warns(tmp_path):
    """A declared-but-absent artefact is a warning (--strict escalates at dispatch)."""
    missing = tmp_path / "nope.ckpt"
    cfg = SimpleNamespace(model=SimpleNamespace(checkpoint_path=str(missing)))
    res = ConfigHealthChecker().check_checkpoint_existence(cfg)
    assert not res.passed
    assert res.severity == "warning"
    assert "nope.ckpt" in res.message
    assert "model.checkpoint_path" in res.yaml_keys


def test_checkpoint_existence_reports_a_missing_distillation_teacher(tmp_path):
    """The teacher is declared at training.distillation.teacher_checkpoint."""
    cfg = SimpleNamespace(
        training=SimpleNamespace(
            distillation=SimpleNamespace(teacher_checkpoint=str(tmp_path / "teacher.pt"))
        )
    )
    res = ConfigHealthChecker().check_checkpoint_existence(cfg)
    assert not res.passed
    assert "training.distillation.teacher_checkpoint" in res.yaml_keys


def test_a_producer_built_teacher_is_deferred():
    cfg = SimpleNamespace(
        training=SimpleNamespace(
            distillation=SimpleNamespace(
                teacher_checkpoint="experiments/results/method_a/checkpoints/best.safetensors"
            )
        ),
        checkpoint=SimpleNamespace(produced_by_arm="method_a"),
    )
    res = ConfigHealthChecker().check_checkpoint_existence(cfg)
    assert res.passed and res.severity == "info"


# VF campaign Phase 1b: produced_by_arm deferred campaign dependency (Option A,
# 2026-06-16). A downstream eval/calibration/DPS arm whose checkpoint is built by
# an upstream campaign arm info-passes the standalone --strict pre-flight, while
# the real existence gate still fires at checkpoint-load time.


def test_checkpoint_existence_deferred_to_producer_info_passes():
    """Missing, campaign-artefact-rooted checkpoint + produced_by_arm → info-pass."""
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            checkpoint_path="experiments/active/reconstruction/m4raw_unet_4x.ckpt"
        ),
        checkpoint=SimpleNamespace(produced_by_arm="baseline_m4raw_unet_4x"),
    )
    res = ConfigHealthChecker().check_checkpoint_existence(cfg)
    assert res.passed and res.severity == "info"
    assert "baseline_m4raw_unet_4x" in res.message


def test_checkpoint_existence_produced_by_arm_requires_artefact_root(tmp_path):
    """produced_by_arm must NOT wave through an arbitrary non-campaign path."""
    rogue = tmp_path / "rogue.ckpt"  # absolute tmp path, not experiments/active|results
    cfg = SimpleNamespace(
        model=SimpleNamespace(checkpoint_path=str(rogue)),
        checkpoint=SimpleNamespace(produced_by_arm="whatever"),
    )
    res = ConfigHealthChecker().check_checkpoint_existence(cfg)
    assert not res.passed
    assert res.severity == "error"
    assert res.fix_hint is not None


def test_checkpoint_existence_produced_by_arm_does_not_defer_marker_artefacts():
    """A precomputed marker artefact is NOT a training-arm output → still warns."""
    cfg = SimpleNamespace(
        certification=SimpleNamespace(
            conformal=SimpleNamespace(marker_basis_path="experiments/active/markers/ghost.pt")
        ),
        checkpoint=SimpleNamespace(produced_by_arm="baseline_x"),
    )
    res = ConfigHealthChecker().check_checkpoint_existence(cfg)
    assert not res.passed
    assert res.severity == "warning"


def test_checkpoint_existence_present_path_unaffected_by_produced_by_arm(tmp_path):
    """produced_by_arm is inert when the artefact already exists (normal pass)."""
    ckpt = tmp_path / "teacher.ckpt"
    ckpt.write_text("x")
    cfg = SimpleNamespace(
        model=SimpleNamespace(checkpoint_path=str(ckpt)),
        checkpoint=SimpleNamespace(produced_by_arm="baseline_x"),
    )
    res = ConfigHealthChecker().check_checkpoint_existence(cfg)
    assert res.passed and res.severity == "info"


def test_marker_conditioning_no_basis_info_skips():
    cfg = SimpleNamespace()
    res = ConfigHealthChecker().check_marker_subspace_conditioning(cfg)
    assert res.passed and res.severity == "info"


def test_marker_conditioning_orthonormal_passes(tmp_path):
    """An orthonormal (identity) marker basis has κ = 1 → pass."""
    torch = pytest.importorskip("torch")
    basis = tmp_path / "ortho.pt"
    torch.save(torch.eye(8), basis)
    cfg = SimpleNamespace(
        certification=SimpleNamespace(conformal=SimpleNamespace(marker_basis_path=str(basis)))
    )
    res = ConfigHealthChecker().check_marker_subspace_conditioning(cfg)
    assert res.passed and res.severity == "info"
    assert "κ(M)" in res.message


def test_marker_conditioning_ill_conditioned_errors(tmp_path):
    """A near-singular basis (κ ≫ kappa_max) → error with a fix hint."""
    torch = pytest.importorskip("torch")
    mat = torch.eye(4)
    mat[-1, -1] = 1e-9  # σ_min ≈ 1e-9 → κ ≈ 1e9 ≫ 1e4
    basis = tmp_path / "singular.pt"
    torch.save(mat, basis)
    cfg = SimpleNamespace(
        certification=SimpleNamespace(conformal=SimpleNamespace(marker_basis_path=str(basis)))
    )
    res = ConfigHealthChecker().check_marker_subspace_conditioning(cfg)
    assert not res.passed
    assert res.severity == "error"
    assert res.fix_hint is not None


def test_marker_conditioning_absent_file_info_skips(tmp_path):
    """A declared-but-absent basis is info-skipped here (gated by checkpoint_existence)."""
    cfg = SimpleNamespace(
        certification=SimpleNamespace(
            conformal=SimpleNamespace(marker_basis_path=str(tmp_path / "ghost.pt"))
        )
    )
    res = ConfigHealthChecker().check_marker_subspace_conditioning(cfg)
    assert res.passed and res.severity == "info"


# ---------------------------------------------------------------------------
# check_coil_processing_consistency — reject invalid physics.coil_processing
# combinations at audit time (Tier 0/1) instead of at runtime (pitfall #10).
# ---------------------------------------------------------------------------


def _coil_cfg(
    *,
    compression: dict[str, Any] | None = None,
    estimation: dict[str, Any] | None = None,
    combine: dict[str, Any] | None = None,
    output: dict[str, Any] | None = None,
    model_type: str = "unet",
    in_channels: int = 2,
) -> Any:
    return SimpleNamespace(
        physics=SimpleNamespace(
            coil_processing=SimpleNamespace(
                compression=SimpleNamespace(
                    **(compression or {"method": "none", "num_virtual_coils": 4})
                ),
                estimation=SimpleNamespace(
                    **(estimation or {"method": "power_iter", "enabled": True, "maps_path": None})
                ),
                combine=SimpleNamespace(**(combine or {"method": "rss"})),
                output=SimpleNamespace(
                    **(output or {"domain": "kspace", "channels": "real_interleaved"})
                ),
            )
        ),
        model=SimpleNamespace(model_type=model_type, in_channels=in_channels),
    )


def test_coil_audit_magnitude_requires_combine() -> None:
    cfg = _coil_cfg(
        combine={"method": "none"},
        output={"domain": "image", "channels": "magnitude"},
    )
    res = ConfigHealthChecker().check_coil_processing_consistency(cfg)
    assert not res.passed and res.severity == "error"


def test_coil_audit_complex_incompatible_with_rss() -> None:
    cfg = _coil_cfg(
        combine={"method": "rss"},
        output={"domain": "kspace", "channels": "complex"},
    )
    res = ConfigHealthChecker().check_coil_processing_consistency(cfg)
    assert not res.passed and res.severity == "error"


def test_coil_audit_complex_with_sense_ok() -> None:
    # sense is keep-coils at data-load, so complex output is fine.
    cfg = _coil_cfg(
        estimation={"method": "espirit", "enabled": True, "maps_path": None},
        combine={"method": "sense"},
        output={"domain": "kspace", "channels": "complex"},
    )
    assert ConfigHealthChecker().check_coil_processing_consistency(cfg).passed


class TestCoilProcessingConsistency:
    def _run(self, cfg):
        return ConfigHealthChecker().check_coil_processing_consistency(cfg)

    def test_no_block_is_info_pass(self):
        cfg = SimpleNamespace(physics=SimpleNamespace())
        res = self._run(cfg)
        assert res.passed and res.severity == "info"

    def test_sense_without_estimation_errors(self):
        cfg = _coil_cfg(
            estimation={"method": "none", "enabled": False, "maps_path": None},
            combine={"method": "sense"},
        )
        res = self._run(cfg)
        assert not res.passed and res.severity == "error"

    def test_sense_with_estimation_passes(self):
        cfg = _coil_cfg(
            estimation={"method": "espirit", "enabled": True, "maps_path": None},
            combine={"method": "sense"},
        )
        assert self._run(cfg).passed

    def test_gcc_is_reserved_error(self):
        cfg = _coil_cfg(compression={"method": "gcc", "num_virtual_coils": 4})
        res = self._run(cfg)
        assert not res.passed and res.severity == "error"

    def test_file_without_maps_path_errors(self):
        cfg = _coil_cfg(estimation={"method": "file", "enabled": True, "maps_path": None})
        res = self._run(cfg)
        assert not res.passed and res.severity == "error"

    def test_file_with_maps_path_passes(self):
        cfg = _coil_cfg(estimation={"method": "file", "enabled": True, "maps_path": "/tmp/m.pt"})
        assert self._run(cfg).passed

    def test_svd_in_channels_mismatch_errors(self):
        # nvc=4 ⇒ in_channels must be 8; here it's 2.
        cfg = _coil_cfg(
            compression={"method": "svd", "num_virtual_coils": 4},
            in_channels=2,
            model_type="unet",
        )
        res = self._run(cfg)
        assert not res.passed and res.severity == "error"

    def test_svd_in_channels_match_passes(self):
        cfg = _coil_cfg(
            compression={"method": "svd", "num_virtual_coils": 4},
            in_channels=8,
            model_type="unet",
        )
        assert self._run(cfg).passed

    def test_svd_in_channels_skipped_for_concat_model(self):
        # kspace_cold_diffusion concatenates smaps → in_channels check skipped.
        cfg = _coil_cfg(
            compression={"method": "svd", "num_virtual_coils": 4},
            in_channels=2,
            model_type="kspace_cold_diffusion",
        )
        assert self._run(cfg).passed

    def test_clean_svd_espirit_sense_passes(self):
        cfg = _coil_cfg(
            compression={"method": "svd", "num_virtual_coils": 4},
            estimation={"method": "espirit", "enabled": True, "maps_path": None},
            combine={"method": "sense"},
            in_channels=8,
            model_type="unet",
        )
        assert self._run(cfg).passed


class TestScientificMetadata:
    """Pins ConfigHealthChecker.check_scientific_metadata (2026-06 validation campaign).

    Surfaces the *metric-mismatch* failure mode via metadata.primary_metric. It is
    deliberately ADVISORY (severity=info, passed=True) — primary_metric is a free
    human label that often differs harmlessly from the precise emitted key
    (e.g. 'psnr' vs 'val_robust_mri_psnr'), so a hard warning would false-positive
    on ~34/148 existing configs and break --strict smoke. These tests pin that it
    never emits an error or warning, normalises cascading suffixes, and skips prose
    values. ``metadata`` is the mounted ``ExperimentMetadataSchema`` (2026-09-02);
    the dict shape it used to carry is gone.
    """

    @staticmethod
    def _cfg(
        *,
        primary_metric: str | None = None,
        validation_metrics: list[str] | None = None,
        expected_outcome: str | None = None,
        baseline: str | None = None,
    ) -> Any:
        meta = SimpleNamespace(
            primary_metric=primary_metric, expected_outcome=expected_outcome, baseline=baseline
        )
        return SimpleNamespace(
            metadata=meta,
            validation=SimpleNamespace(scoring=SimpleNamespace(compute=validation_metrics or [])),
        )

    def test_inactive_when_primary_metric_unset(self) -> None:
        # Forward-looking: no field set => no results (existing configs unaffected).
        assert ConfigHealthChecker().check_scientific_metadata(self._cfg()) == []

    def test_advisory_never_errors_or_warns(self) -> None:
        # Even when the metric is NOT emitted, the check must stay advisory (info)
        # so it can never break the audit / smoke gate.
        cfg = self._cfg(primary_metric="val_bland_altman_bias", validation_metrics=["psnr", "ssim"])
        results = ConfigHealthChecker().check_scientific_metadata(cfg)
        assert _errors(results) == []
        assert _warnings(results) == []
        assert all(r.severity == "info" and r.passed for r in results)
        assert any("not in validation.metrics" in r.message for r in results)

    def test_a_floor_without_a_baseline_is_flagged(self) -> None:
        """Planted violation: a position relative to nothing."""
        results = ConfigHealthChecker().check_scientific_metadata(
            self._cfg(expected_outcome="floor")
        )
        assert [r.check_name for r in _warnings(results)] == [
            "scientific_metadata_expected_outcome"
        ]
        assert "metadata.baseline is not declared" in _warnings(results)[0].message

    def test_a_ceiling_against_a_baseline_passes(self) -> None:
        results = ConfigHealthChecker().check_scientific_metadata(
            self._cfg(expected_outcome="ceiling", baseline="control_arm")
        )
        assert _warnings(results) == [] and _errors(results) == []
        assert any("against baseline 'control_arm'" in r.message for r in results)

    def test_comparable_stands_on_its_own(self) -> None:
        results = ConfigHealthChecker().check_scientific_metadata(
            self._cfg(expected_outcome="comparable")
        )
        assert _warnings(results) == [] and _errors(results) == []
        assert [r.check_name for r in results] == ["scientific_metadata_expected_outcome"]

    def test_computed_metric_is_clean(self) -> None:
        cfg = self._cfg(primary_metric="val_psnr", validation_metrics=["psnr", "ssim"])
        results = ConfigHealthChecker().check_scientific_metadata(cfg)
        assert _warnings(results) == [] and _errors(results) == []
        assert any("declared" in r.message for r in results)

    def test_cascading_suffix_is_normalized(self) -> None:
        # val_psnr_2x (cascading key) should match base 'psnr' in validation.metrics.
        cfg = self._cfg(primary_metric="val_psnr_2x", validation_metrics=["psnr"])
        results = ConfigHealthChecker().check_scientific_metadata(cfg)
        assert any("declared" in r.message for r in results)

    @pytest.mark.parametrize(
        ("primary", "declared"),
        [
            ("val_hfen_mean", ["hfen"]),
            ("val_hfen_vs_zf_mean", ["hfen"]),
            ("val_robust_mri_psnr_mean_partial", ["robust_mri_psnr"]),
            ("val_ensemble_std_mean", ["ensemble_std_mean"]),
        ],
    )
    def test_cascade_aggregates_resolve_to_their_configured_metric(self, primary, declared) -> None:
        cfg = self._cfg(primary_metric=primary, validation_metrics=declared)
        results = ConfigHealthChecker().check_scientific_metadata(cfg)
        assert all("not in validation.metrics" not in r.message for r in results)

    def test_an_aggregate_of_an_unconfigured_metric_is_still_named(self) -> None:
        cfg = self._cfg(primary_metric="val_nmse_vs_zf_mean", validation_metrics=["hfen"])
        results = ConfigHealthChecker().check_scientific_metadata(cfg)
        assert any("not in validation.metrics" in r.message for r in results)

    def test_prose_primary_metric_is_skipped(self) -> None:
        # A descriptive value (with spaces/parens) must not be flagged as not-emitted.
        cfg = self._cfg(
            primary_metric="val_loss (masked-patch reconstruction MSE proxy)",
            validation_metrics=["psnr"],
        )
        results = ConfigHealthChecker().check_scientific_metadata(cfg)
        assert all("not in validation.metrics" not in r.message for r in results)


class TestAccelerationConsistencyCenterFraction:
    """The center_fraction band check must enforce the band its message claims.

    The 2026-06-12 audit found the code rejected ``cf < 0.01`` while the message
    and fix-hint advertised ``[0.04, 0.5]`` — so cf in [0.01, 0.04) (e.g. the 28
    high-R arms at 0.03) silently passed under a message that claimed otherwise.
    The honest, non-breaking fix made the message match the enforced 0.01 floor.
    """

    @staticmethod
    def _cfg(center_fraction: float):
        # Phase 11 renamed the top-level block `acceleration:` -> `undersampling:`;
        # both readers here take `getattr(config, "undersampling")`. Note the
        # vacuous half of this drift: `test_high_r_center_fraction_passes` asserts
        # `res.passed` and kept passing after the move because the check SKIPPED,
        # while the two negative cases failed loudly. Expect that split whenever a
        # block moves under a stand-in.
        return SimpleNamespace(
            undersampling=SimpleNamespace(
                center_fraction=center_fraction,
                base_acceleration=1.0,
                max_acceleration=8.0,
            )
        )

    def test_high_r_center_fraction_passes(self) -> None:
        # 0.03 is a legitimate high-acceleration ACS fraction used by ~28 arms.
        res = ConfigHealthChecker().check_acceleration_consistency(self._cfg(0.03))
        assert res.passed

    def test_below_floor_fails_with_consistent_message(self) -> None:
        res = ConfigHealthChecker().check_acceleration_consistency(self._cfg(0.005))
        assert not res.passed
        # Message must state the ACTUAL enforced band, not the old [0.04, 0.5].
        assert "[0.01, 0.5]" in res.message
        assert "0.04" not in res.message

    def test_above_ceiling_fails(self) -> None:
        res = ConfigHealthChecker().check_acceleration_consistency(self._cfg(0.6))
        assert not res.passed


# ---------------------------------------------------------------------------
# check_metric_backend_available: fail fast when a metric has no importable
# backend (LPIPS has a lpips-package fallback; ms_ssim/uqi/kid/fid do not).
# ---------------------------------------------------------------------------


def _cfg_with_metrics(metrics: list[str]) -> Any:
    # `validation.metrics` -> `validation.scoring.compute` (phase 10a).
    return SimpleNamespace(validation=SimpleNamespace(scoring=SimpleNamespace(compute=metrics)))


class TestMetricBackendAvailable:
    def test_no_metrics_is_info_pass(self) -> None:
        res = ConfigHealthChecker().check_metric_backend_available(_cfg_with_metrics([]))
        assert all(r.passed for r in res)

    def test_torchmetrics_available_passes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from spectramr.core.metrics.evaluation_metrics import torchmetrics_gate as em

        monkeypatch.setattr(em, "TORCHMETRICS_AVAILABLE", True)
        res = ConfigHealthChecker().check_metric_backend_available(
            _cfg_with_metrics(["ms_ssim", "psnr"])
        )
        assert all(r.passed for r in res)

    def test_unbacked_metric_errors_when_torchmetrics_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from spectramr.core.metrics.evaluation_metrics import torchmetrics_gate as em

        monkeypatch.setattr(em, "TORCHMETRICS_AVAILABLE", False)
        res = ConfigHealthChecker().check_metric_backend_available(_cfg_with_metrics(["ms_ssim"]))
        errs = _errors(res)
        assert len(errs) == 1
        assert "ms_ssim" in errs[0].message
        assert "validation.metrics" in errs[0].yaml_keys

    def test_lpips_fallback_avoids_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # torchmetrics missing but the lpips package present -> LPIPS is backed, no error.
        pytest.importorskip("lpips")
        from spectramr.core.metrics.evaluation_metrics import torchmetrics_gate as em

        monkeypatch.setattr(em, "TORCHMETRICS_AVAILABLE", False)
        res = ConfigHealthChecker().check_metric_backend_available(
            _cfg_with_metrics(["lpips", "psnr"])
        )
        assert _errors(res) == []

    @staticmethod
    def _cfg(scoring: list[str] | None, metrics: list[str]) -> Any:
        return SimpleNamespace(
            validation=SimpleNamespace(scoring=SimpleNamespace(compute=scoring)),
            metrics=SimpleNamespace(compute=metrics),
        )

    def _check(self, cfg: Any, available: bool, mp: pytest.MonkeyPatch) -> list[Any]:
        from spectramr.core.metrics.evaluation_metrics import torchmetrics_gate as em

        mp.setattr(em, "TORCHMETRICS_AVAILABLE", available)
        return ConfigHealthChecker().check_metric_backend_available(cfg)

    def test_fid_only_in_metrics_compute_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        errs = _errors(self._check(self._cfg(None, ["fid", "psnr"]), False, monkeypatch))
        assert len(errs) == 1 and "fid" in errs[0].message

    def test_fid_in_scoring_compute_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        errs = _errors(self._check(self._cfg(["fid"], ["psnr"]), False, monkeypatch))
        assert len(errs) == 1 and "fid" in errs[0].message

    def test_scoring_compute_wins_over_metrics_compute(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        res = self._check(self._cfg(["psnr"], ["fid"]), False, monkeypatch)
        assert _errors(res) == []

    def test_torchmetrics_available_passes_for_metrics_compute_fid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert _errors(self._check(self._cfg(None, ["fid"]), True, monkeypatch)) == []

    @pytest.mark.parametrize(
        ("metrics", "probed"),
        [(["psnr", "ssim"], False), (["psnr", "lpips"], True), (["MS_SSIM"], True)],
    )
    def test_probes_torchmetrics_only_when_a_metric_needs_it(
        self, monkeypatch: pytest.MonkeyPatch, metrics: list[str], probed: bool
    ) -> None:
        # The probe imports torchmetrics.image (+ transformers): seconds per launch.
        from spectramr.core.metrics import evaluation_metrics as em

        calls: list[int] = []
        monkeypatch.setattr(em, "torchmetrics_available", lambda: calls.append(1) or True)
        res = ConfigHealthChecker().check_metric_backend_available(_cfg_with_metrics(metrics))
        assert all(r.passed for r in res)
        assert bool(calls) is probed


# ===========================================================================
# Cluster-failure pre-flight guards (2026-07-07): the two failure families the
# mrixfields run surfaced, moved to Tier-0/1 audit time + a general data-leak
# guard that compares the train/val splits for every split strategy.
# ===========================================================================
from pathlib import Path as _Path  # noqa: E402


def _subject_manifest(root: _Path, subjects: list[str]) -> str:
    """A crate-built v1 manifest (``npy_slices``) with one record per ``sub-NN`` subject."""
    for subject in subjects:
        out = build_npy_manifest(root, subjects=1, per_subject=1, start=int(subject[-2:]))
    return str(out)


# --- Check B: contrast conditioning must ride a threaded strategy -----------
def _contrast_cfg(*, enabled: bool, strategy_class: str | None) -> Any:
    return SimpleNamespace(
        model=SimpleNamespace(model_kwargs={"use_contrast_conditioning": enabled}),
        training=SimpleNamespace(strategy_class=strategy_class),
    )


class TestContrastStrategyThreaded:
    def test_enabled_on_threaded_strategy_passes(self) -> None:
        res = ConfigHealthChecker().check_contrast_conditioning_strategy_threaded(
            _contrast_cfg(enabled=True, strategy_class="field_bridge")
        )
        assert res.passed
        assert res.severity != "error"

    def test_enabled_on_unthreaded_strategy_errors(self) -> None:
        res = ConfigHealthChecker().check_contrast_conditioning_strategy_threaded(
            _contrast_cfg(enabled=True, strategy_class="cross_field_translation_gan")
        )
        assert not res.passed
        assert res.severity == "error"
        assert "contrast_id" in res.message

    def test_disabled_is_noop(self) -> None:
        res = ConfigHealthChecker().check_contrast_conditioning_strategy_threaded(
            _contrast_cfg(enabled=False, strategy_class="cross_field_translation_gan")
        )
        assert res.passed

    def test_model_kwargs_object_form(self) -> None:
        cfg = SimpleNamespace(
            model=SimpleNamespace(model_kwargs=SimpleNamespace(use_contrast_conditioning=True)),
            training=SimpleNamespace(strategy_class="ulf_dps"),
        )
        assert ConfigHealthChecker().check_contrast_conditioning_strategy_threaded(cfg).passed


# --- Check C: train/val split leakage ---------------------------------------
class TestTrainValSplitLeakage:
    @staticmethod
    def _cfg(train: str, val: str) -> Any:
        return SimpleNamespace(
            run=SimpleNamespace(seed=0, seeds=RunSeedsSchema()),
            data=DataConfigStub(
                dataset_type="mrixfields",
                index_path=train,
                validation_index_path=val,
                validation_split=0.1,
                holdout_site=None,
                split_strategy="manifest",
            ),
        )

    def test_overlapping_manifests_error(self, tmp_path: _Path) -> None:
        train = _subject_manifest(tmp_path / "train", ["sub-01", "sub-02"])
        val = _subject_manifest(tmp_path / "val", ["sub-02"])  # subject sub-02 leaks
        res = ConfigHealthChecker().check_train_val_split_leakage(self._cfg(train, val))
        assert not res.passed
        assert res.severity == "error"
        assert "sub-02" in res.message

    def test_a_crate_overlap_refusal_is_an_error_naming_the_subject(self, tmp_path: _Path) -> None:
        """Planted: the crate refuses the test-site holdout of a capped two-manifest route because
        x9 sits at the test site and in training; that is a leak, never a skipped check."""
        from tests.unit.data._site_records import write_manifest

        def sited(root, rows):
            rows = [{"path": f"{s}_{site}.h5", "subject_id": s, "site": site} for s, site in rows]
            return str(write_manifest(root, rows))

        cfg = self._cfg(
            sited(tmp_path / "t", [("a0", "hosp_a"), ("x9", "hosp_a")]),
            sited(tmp_path / "v", [("x9", "hosp_c"), ("b0", "hosp_b")]),
        )
        cfg.data.dataset_type = "kspace"
        cfg.data.split = cfg.data.split.model_copy(
            update={"test_sites": ["hosp_c"], "max_train_subjects": 1}
        )
        res = ConfigHealthChecker().check_train_val_split_leakage(cfg)
        assert not res.passed and res.severity == "error"
        assert "x9" in res.message and "DATA LEAK (loader, subject-level)" in res.message

    def test_a_subject_the_crate_refuses_is_an_error_with_its_reason(self, tmp_path: _Path) -> None:
        from spectramr.data.index.manifest_v1 import write_v1

        def manifest(name: str, file_id: str, subject: str) -> _Path:
            (tmp_path / f"{file_id}.h5").touch()
            row = {"path": f"{file_id}.h5", "subject_id": subject, "contrast": "T1"}
            return write_v1("manifest_from_files", tmp_path, "brain_fastmri", [row], tmp_path / name)

        train = manifest("train.json", "2022061001_T101", "p7")  # the file name says another subject
        val = manifest("val.json", "2022061002_T101", "2022061002")
        cfg = self._cfg(str(train), str(val))
        cfg.data.dataset_type = "kspace"
        res = ConfigHealthChecker().check_train_val_split_leakage(cfg)
        # The crate refuses the record at manifest read, and so does the run: a failure, not a skip.
        assert not res.passed and res.severity == "error"
        assert "DATA LOADER REFUSES (loader)" in res.message
        assert f"data.source.index_path='{train}'" in res.message
        assert "declares subject_id='p7'" in res.message

    def test_a_seedless_few_shot_draw_is_replayed_not_skipped(self, tmp_path: _Path) -> None:
        """The checker hands the replay the SeedPlan's few-shot seed, as the director does."""
        from spectramr.config.schemas.data.split_domain import FewShotConfigSchema

        train = _subject_manifest(tmp_path / "train", ["sub-01", "sub-02", "sub-03"])
        val = _subject_manifest(tmp_path / "val", ["sub-09"])
        cfg = self._cfg(train, val)
        cfg.data.dataset_type = "kspace"
        few = FewShotConfigSchema(num_subjects=2)
        cfg.data.split = cfg.data.split.model_copy(update={"few_shot": few})
        res = ConfigHealthChecker().check_train_val_split_leakage(cfg)
        assert res.passed and res.message.startswith("no train/val leakage"), res.message

    def test_disjoint_manifests_pass(self, tmp_path: _Path) -> None:
        train = _subject_manifest(tmp_path / "train", ["sub-01"])
        val = _subject_manifest(tmp_path / "val", ["sub-09"])
        res = ConfigHealthChecker().check_train_val_split_leakage(self._cfg(train, val))
        assert res.passed
        assert res.severity != "error"
        assert res.message.startswith("no train/val leakage")  # read, not skipped

    def test_absent_manifests_skipped(self, tmp_path: _Path) -> None:
        cfg = SimpleNamespace(
            run=SimpleNamespace(seed=0, seeds=RunSeedsSchema()),
            data=DataConfigStub(
                dataset_type="mrixfields",
                index_path=str(tmp_path / "t.json"),
                validation_index_path=str(tmp_path / "v.json"),
                validation_split=0.1,
                holdout_site=None,
                split_strategy="manifest",
            )
        )
        res = ConfigHealthChecker().check_train_val_split_leakage(cfg)
        assert res.passed  # skipped is non-fatal
        assert res.severity != "error"

    def test_a_manifest_the_loader_refuses_is_an_error_not_a_skip(self, tmp_path: _Path) -> None:
        """Planted: the validation manifest is present but v3; the run refuses it at build."""
        train = _subject_manifest(tmp_path / "train", ["sub-01"])
        old = tmp_path / "v3.json"
        old.write_text('{"manifest_version": "3.0", "data_root": "", "records": []}')
        res = ConfigHealthChecker().check_train_val_split_leakage(self._cfg(train, str(old)))
        assert not res.passed and res.severity == "error"
        assert "DATA LOADER REFUSES (loader)" in res.message and '"3.0"' in res.message

    def test_a_route_with_no_manifest_pool_is_an_info_skip_saying_why(self) -> None:
        cfg = self._cfg("", "")
        cfg.data.dataset_type = "synthetic"
        res = ConfigHealthChecker().check_train_val_split_leakage(cfg)
        assert res.passed and res.severity == "info"
        assert "builds and splits its own records" in res.message

def test_both_guards_wired_into_run_all_checks() -> None:
    names = {
        "contrast_conditioning_strategy_threaded",
        "train_val_split_leakage",
    }
    import inspect

    src = inspect.getsource(ConfigHealthChecker.run_all_checks)
    for n in names:
        assert f"check_{n}" in src, f"check_{n} not wired into run_all_checks"


class TestAcsWithinCenterBand:
    """Coil-map calibration region must support the kernel (fail-fast), and the
    ACS-vs-preserved-center-band relationship is surfaced (inference-time g-factor)."""

    def _cfg(
        self,
        *,
        dataset_type: str = "m4raw",
        method: str = "power_iter",
        enabled: bool = True,
        kernel_size: int = 12,
        acs_size: int = 24,
        center_fraction: float = 0.08,
        patch_w: int = 256,
    ) -> Any:
        return SimpleNamespace(
            data=DataConfigStub(dataset_type=dataset_type, patch_size=[patch_w, patch_w, 1]),
            undersampling=SimpleNamespace(center_fraction=center_fraction),
            physics=SimpleNamespace(
                coil_processing=SimpleNamespace(
                    estimation=SimpleNamespace(
                        method=method,
                        enabled=enabled,
                        kernel_size=kernel_size,
                        acs_size=acs_size,
                    )
                )
            ),
        )

    def test_acs_smaller_than_kernel_errors(self) -> None:
        r = ConfigHealthChecker().check_acs_within_center_band(
            self._cfg(acs_size=8, kernel_size=12)
        )
        assert not r.passed
        assert r.severity == "error"

    def test_acs_ge_kernel_passes(self) -> None:
        r = ConfigHealthChecker().check_acs_within_center_band(
            self._cfg(acs_size=24, kernel_size=12)
        )
        assert r.passed

    def test_non_kspace_not_applicable(self) -> None:
        r = ConfigHealthChecker().check_acs_within_center_band(
            self._cfg(dataset_type="nifti_paired")
        )
        assert r.passed

    def test_method_none_not_applicable(self) -> None:
        r = ConfigHealthChecker().check_acs_within_center_band(self._cfg(method="none"))
        assert r.passed

    def test_acs_exceeds_center_band_is_noted(self) -> None:
        # 24 > 0.08*256≈20 → passes (train/val calibrate from the dense target)
        # but the message flags the inference-time ACS-vs-center relationship.
        r = ConfigHealthChecker().check_acs_within_center_band(
            self._cfg(acs_size=24, center_fraction=0.08, patch_w=256)
        )
        assert r.passed
        assert "center" in r.message.lower()

    def test_registered_in_run_all_checks(self) -> None:
        import inspect

        src = inspect.getsource(ConfigHealthChecker.run_all_checks)
        assert "check_acs_within_center_band" in src


class TestVaePretrainAutoencodesSingleField:
    """A vae_pretrain arm on paired data must autoencode ONE field (hf_to_hf /
    ulf_to_ulf), not train a translation direction that corrupts the stage-2
    latent. The vae_pretrain tag spares the legitimate paired VAE translators."""

    @staticmethod
    def _cfg(*, mode="vae", ds="nifti_paired", bmode="hf_to_hf", tag_type="vae_pretrain"):
        return SimpleNamespace(
            training=SimpleNamespace(strategy_class=None, training_mode=mode),
            # `data.bidirectional_mode` -> `data.pairing.bidirectional_mode` (phase 9f).
            data=SimpleNamespace(
                dataset_type=ds,
                pairing=SimpleNamespace(bidirectional_mode=bmode),
            ),
            metadata={"tags": {"type": tag_type}},
        )

    def test_vae_pretrain_translation_direction_errors(self) -> None:
        r = ConfigHealthChecker().check_vae_pretrain_autoencodes_single_field(
            self._cfg(bmode="ulf_to_hf")
        )
        assert not r.passed and r.severity == "error"
        assert "autoencoder" in r.message.lower()

    def test_vae_pretrain_hf_to_hf_passes(self) -> None:
        r = ConfigHealthChecker().check_vae_pretrain_autoencodes_single_field(
            self._cfg(bmode="hf_to_hf")
        )
        assert r.passed

    def test_vae_pretrain_ulf_to_ulf_passes(self) -> None:
        r = ConfigHealthChecker().check_vae_pretrain_autoencodes_single_field(
            self._cfg(bmode="ulf_to_ulf")
        )
        assert r.passed

    def test_paired_translator_not_flagged(self) -> None:
        # complex_vae / disentangled_vae translators use ulf_to_hf on purpose;
        # the vae_pretrain tag is the discriminator that spares them.
        for tag in ("complex_vae", "disentangled_vae"):
            r = ConfigHealthChecker().check_vae_pretrain_autoencodes_single_field(
                self._cfg(bmode="ulf_to_hf", tag_type=tag)
            )
            assert r.passed, f"translator tagged {tag} must not be flagged"

    def test_non_paired_vae_not_applicable(self) -> None:
        r = ConfigHealthChecker().check_vae_pretrain_autoencodes_single_field(
            self._cfg(ds="fastmri_kspace", bmode="ulf_to_hf")
        )
        assert r.passed

    def test_non_vae_mode_not_applicable(self) -> None:
        r = ConfigHealthChecker().check_vae_pretrain_autoencodes_single_field(
            self._cfg(mode="reconstruction", bmode="ulf_to_hf")
        )
        assert r.passed

    def test_registered_in_run_all_checks(self) -> None:
        import inspect

        src = inspect.getsource(ConfigHealthChecker.run_all_checks)
        assert "check_vae_pretrain_autoencodes_single_field" in src


class TestPersistentWorkersOnShortEpoch:
    """The 2026-07-10 mrixfields GPU-starvation guard.

    ``persistent_workers=False`` re-forks every worker (each re-importing torch)
    at every epoch boundary. Over a 12-iteration epoch that starved ~70 arms to
    ~0% GPU util for days without ever crashing, so nothing detected it.
    """

    @staticmethod
    def _manifest(tmp_path: Any, n_records: int) -> str:
        """A crate-built v1 manifest of exactly ``n_records`` records."""
        per_subject = 1 if n_records <= 64 else 40
        return str(
            build_npy_manifest(tmp_path, subjects=n_records // per_subject, per_subject=per_subject)
        )

    @staticmethod
    def _cfg(
        *,
        index_path: str | None = None,
        dataset_type: str = "mrixfields",
        num_workers: int = 4,
        persistent_workers: bool = False,
        batch_size: int = 4,
    ) -> Any:
        # Nested shape: phase 9a moved these three to `data.loader.*`.
        return SimpleNamespace(
            data=SimpleNamespace(
                dataset_type=dataset_type,
                index_path=index_path,
                loader=SimpleNamespace(
                    num_workers=num_workers,
                    persistent_workers=persistent_workers,
                    batch_size=batch_size,
                ),
            )
        )

    def test_short_epoch_without_persistent_workers_is_flagged(self, tmp_path: Any) -> None:
        # 45 records / batch 4 = a 12-iteration epoch: the real mrixfields shape.
        r = ConfigHealthChecker().check_persistent_workers_on_short_epoch(
            self._cfg(index_path=self._manifest(tmp_path, 45))
        )
        assert not r.passed
        assert r.severity == "warning"
        assert "persistent_workers" in r.fix_hint
        assert "12-iteration epoch" in r.message

    def test_persistent_workers_true_passes(self, tmp_path: Any) -> None:
        r = ConfigHealthChecker().check_persistent_workers_on_short_epoch(
            self._cfg(index_path=self._manifest(tmp_path, 45), persistent_workers=True)
        )
        assert r.passed

    def test_no_workers_passes(self, tmp_path: Any) -> None:
        # Without worker processes there is nothing to respawn.
        r = ConfigHealthChecker().check_persistent_workers_on_short_epoch(
            self._cfg(index_path=self._manifest(tmp_path, 45), num_workers=0)
        )
        assert r.passed

    def test_long_epoch_amortizes_respawn(self, tmp_path: Any) -> None:
        # 400 records / batch 4 = 100 iters/epoch, a scaled stand-in for the real b22 shape
        # (1939 records, ~485 iters/epoch), which ran ~2 s/it while its 45-volume siblings crawled.
        r = ConfigHealthChecker().check_persistent_workers_on_short_epoch(
            self._cfg(index_path=self._manifest(tmp_path, 400))
        )
        assert r.passed

    def test_slice_expanding_dataset_is_skipped_not_guessed(self, tmp_path: Any) -> None:
        # npy_slice explodes one record into many samples, so record count does
        # NOT bound the epoch. Guessing here would block a legitimate config.
        r = ConfigHealthChecker().check_persistent_workers_on_short_epoch(
            self._cfg(index_path=self._manifest(tmp_path, 45), dataset_type="npy_slice")
        )
        assert r.passed
        assert r.severity == "info"

    def test_absent_manifest_is_skipped(self) -> None:
        # Manifests are gitignored; the audit must not crash when one is missing.
        r = ConfigHealthChecker().check_persistent_workers_on_short_epoch(
            self._cfg(index_path="data/manifests/does_not_exist.json")
        )
        assert r.passed
        assert r.severity == "info"

    def test_nifti_paired_short_epoch_is_flagged(self, tmp_path: Any) -> None:
        # The ULF paired cohort: 32 records at batch_size 1 = a 32-iteration epoch.
        cfg = self._cfg(dataset_type="nifti_paired", batch_size=1)
        cfg.data.index_path = None
        cfg.data.paired_manifest_path = self._manifest(tmp_path, 32)
        r = ConfigHealthChecker().check_persistent_workers_on_short_epoch(cfg)
        assert not r.passed
        assert r.severity == "warning"

    def test_registered_in_run_all_checks(self) -> None:
        import inspect

        src = inspect.getsource(ConfigHealthChecker.run_all_checks)
        assert "check_persistent_workers_on_short_epoch" in src


class TestCurriculumTargetsResolvable:
    """Pre-flight guard for the ``loss_schedule`` base-weight resolution.

    ``mrixfields_field_cocycle_anyfield`` passed the dispatch audit 124/0/0 on
    2026-07-23 and then died 22 minutes into training: its ``ramp_cocycle`` rule
    targets ``cocycle_consistency``, whose weight lived only in
    ``training.field_cocycle.cocycle_weight``. ``LossScheduleController`` resolves a
    rule's base through the loss-weight SSOT, which sees only ``losses.*``, so
    ``resolve_loss_weight`` correctly refused to invent one and raised. The existing
    ``curriculum_targets_consumed`` check passed — the target IS consumed — so
    "consumed" and "resolvable" need separate guards.
    """

    @staticmethod
    def _cfg(targets: list[str], declared: list[tuple[str, float]]):
        return SimpleNamespace(
            loss_schedule=SimpleNamespace(
                enabled=True,
                rules=[SimpleNamespace(name=f"rule_{t}", target=t) for t in targets],
            ),
            losses=SimpleNamespace(
                image_losses=[{"name": n, "weight": w} for n, w in declared],
                kspace_losses=[],
                complex_losses=[],
            ),
        )

    def test_undeclared_target_is_a_hard_error(self) -> None:
        cfg = self._cfg(["cocycle_consistency"], [("l1", 1.0)])
        r = ConfigHealthChecker().check_curriculum_targets_resolvable(cfg)
        assert not r.passed
        assert r.severity == "error"
        assert "cocycle_consistency" in r.message

    def test_declaring_the_target_clears_the_error(self) -> None:
        cfg = self._cfg(["cocycle_consistency"], [("l1", 1.0), ("cocycle_consistency", 0.1)])
        r = ConfigHealthChecker().check_curriculum_targets_resolvable(cfg)
        assert r.passed, r.message

    def test_target_with_a_schema_lambda_default_resolves(self) -> None:
        # `adversarial` has a `lambda_adv` schema field, so it resolves without an
        # explicit image_losses entry — this must NOT be reported.
        cfg = self._cfg(["adversarial"], [("l1", 1.0)])
        assert ConfigHealthChecker().check_curriculum_targets_resolvable(cfg).passed

    def test_no_schedule_is_informational_not_a_failure(self) -> None:
        cfg = SimpleNamespace(loss_schedule=None, losses=None)
        r = ConfigHealthChecker().check_curriculum_targets_resolvable(cfg)
        assert r.passed and r.severity == "info"

    def test_disabled_schedule_is_not_checked(self) -> None:
        cfg = self._cfg(["cocycle_consistency"], [("l1", 1.0)])
        cfg.loss_schedule.enabled = False
        assert ConfigHealthChecker().check_curriculum_targets_resolvable(cfg).passed

    def test_reports_every_unresolvable_rule_not_just_the_first(self) -> None:
        cfg = self._cfg(["cocycle_consistency", "seg_consistency"], [("l1", 1.0)])
        r = ConfigHealthChecker().check_curriculum_targets_resolvable(cfg)
        assert not r.passed
        assert "cocycle_consistency" in r.message and "seg_consistency" in r.message


# ---------------------------------------------------------------------------
# Synthesised-stack strategies (2026-07-26)
# ---------------------------------------------------------------------------
def _subvoxel_cfg(in_channels: int = 24, n_frames: int = 8, marker_channels: bool = False):
    """A subvoxel_sr arm on an IMAGE dataset, where the coil arithmetic bites."""
    import pathlib
    import tempfile

    import yaml

    from spectramr.config.settings import TrainingSettings

    src = require_repo_file("experiments/inprogress/vf/exp_vf_01_subvoxel_superres_v2.yaml")
    raw = yaml.safe_load(src.read_text())
    raw["model"]["in_channels"] = in_channels
    macq = raw["physics"]["multi_acquisition"]
    macq["n_frames"] = n_frames
    if marker_channels:
        macq["marker_channels"] = True
        macq["subvoxel_registration"]["shift_source"] = "recovered"
    tmp = pathlib.Path(tempfile.mkdtemp()) / "arm.yaml"
    tmp.write_text(yaml.safe_dump(raw))
    return TrainingSettings.from_yaml(str(tmp))


def test_synthesised_stack_width_is_checked_not_skipped() -> None:
    """``ConcreteMultiAcquisitionStrategy`` never feeds the loaded batch to the
    generator, so the coil arithmetic describes a tensor the model never sees.

    Until 2026-07-26 these arms sat on ``coil_processing_mode: none`` +
    ``dataset_type: kspace``, where the count is file-dependent and the check
    skipped. Moving them to an image dataset made it derive 1 channel and reject
    a correct ``in_channels`` of 24. Checking the RIGHT quantity beats skipping.
    """
    from spectramr.infrastructure.validation.config_health_checker import (
        ConfigHealthChecker,
    )

    results = ConfigHealthChecker().check_domain_alignment(_subvoxel_cfg(24, 8))
    assert results and all(r.passed for r in results)
    assert all(r.severity == "info" for r in results)
    assert "24 channels" in results[0].message


def test_wrong_synthesised_stack_width_is_an_error() -> None:
    """The audit must catch at load time what the strategy raises on at setup."""
    from spectramr.infrastructure.validation.config_health_checker import (
        ConfigHealthChecker,
    )

    results = ConfigHealthChecker().check_domain_alignment(_subvoxel_cfg(8, 8))
    assert results and not results[0].passed
    assert results[0].severity == "error"


def test_fiducial_channels_widen_the_expected_stack() -> None:
    """With the marker fed to the model the contract is n*4, not n*3."""
    from spectramr.infrastructure.validation.config_health_checker import (
        ConfigHealthChecker,
    )

    ck = ConfigHealthChecker()
    assert ck.check_domain_alignment(_subvoxel_cfg(32, 8, marker_channels=True))[0].passed
    assert not ck.check_domain_alignment(_subvoxel_cfg(24, 8, marker_channels=True))[0].passed


def test_forward_psf_channel_widens_the_expected_stack() -> None:
    """VFU-01: the PSF |OTF| channel adds one, from the same helper the strategy uses."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.config_health_checker import (
        ConfigHealthChecker,
    )

    arm = require_repo_file("experiments/inprogress/vf_ulf/exp_vfulf_05_psf_measured_v1.yaml")
    results = ConfigHealthChecker().check_domain_alignment(TrainingSettings.from_yaml(str(arm)))
    assert results[0].passed, results[0].message
    assert "forward-PSF channel = 25 channels" in results[0].message


# ---------------------------------------------------------------------------
# Marker relaxometry must bracket what it certifies (2026-07-26)
# ---------------------------------------------------------------------------
def _relax_cfg(t1_src: float, t1_tgt: float):
    from types import SimpleNamespace

    from spectramr.config.schemas.physics import MultiAcquisitionConfig

    acq = {"tr_ms": 500.0, "te_ms": 15.0, "flip_deg": 90.0}
    macq = MultiAcquisitionConfig(
        enabled=True,
        method="subvoxel_sr",
        subvoxel_registration={"shift_source": "recovered"},
        relaxometric_calibration={
            "enabled": True,
            "source": {"field_strength_t": 0.064, **acq},
            "target": {"field_strength_t": 3.0, **acq},
            "marker_t1_ms": t1_src,
            "marker_t1_target_ms": t1_tgt,
            "marker_t2_ms": 80.0,
        },
    )
    return SimpleNamespace(physics=SimpleNamespace(multi_acquisition=macq))


def test_marker_kappa_inside_the_tissue_range_passes() -> None:
    """A single-material marker pins ONE point on the transfer curve; the rest
    is the Bottomley model extrapolated. That is a limit either way, but it is
    only defensible while the measured point brackets the tissues."""
    from spectramr.infrastructure.validation.config_health_checker import (
        ConfigHealthChecker,
    )

    r = ConfigHealthChecker().check_marker_kappa_in_tissue_range(_relax_cfg(500.0, 900.0))
    assert r.passed and r.severity == "info"
    assert "pins ONE point" in r.message


def test_marker_kappa_outside_the_tissue_range_is_an_error() -> None:
    """A short-T1 marker gives kappa 0.9998 against a tissue range of
    [0.453, 0.865] — it calibrates by extrapolation, so a kappa verified on it
    says nothing about any tissue the network has to translate. Nothing
    rejected that before 2026-07-26."""
    from spectramr.infrastructure.validation.config_health_checker import (
        ConfigHealthChecker,
    )

    r = ConfigHealthChecker().check_marker_kappa_in_tissue_range(_relax_cfg(50.0, 60.0))
    assert not r.passed and r.severity == "error"
    assert "OUTSIDE the range" in r.message


def test_kappa_check_is_inert_when_calibration_is_off() -> None:
    from types import SimpleNamespace

    from spectramr.config.schemas.physics import MultiAcquisitionConfig
    from spectramr.infrastructure.validation.config_health_checker import (
        ConfigHealthChecker,
    )

    cfg = SimpleNamespace(
        physics=SimpleNamespace(
            multi_acquisition=MultiAcquisitionConfig(enabled=True, method="afi")
        )
    )
    assert ConfigHealthChecker().check_marker_kappa_in_tissue_range(cfg).passed


class TestLossDomainBlockMatch:
    """``check_loss_domain_block_match``, rerouted through the capability layer.

    It used to read ``LossRegistry._loss_domains`` raw and carry its own
    ``{"complex_losses": "complex"}`` map. That agreed with the registry's
    adapter only by coincidence -- both happened to spell it ``complex`` on the
    raw side -- so one fact had two sources that were merely coincident.

    Every case below asserts the check CHANGES its answer, not that it returns
    ``passed=True``: an absent block and a valid one both pass, so a test that
    only reads the boolean cannot tell a working check from a skipped one.
    """

    @staticmethod
    def _settings(losses: dict[str, Any]) -> Any:
        from spectramr.config.schemas.base import CANONICAL_CONFIG_VERSION
        from spectramr.config.settings import TrainingSettings

        return TrainingSettings.settings_from_dict(
            {
                "config_version": CANONICAL_CONFIG_VERSION,
                "model": {"model_type": "unet"},
                "data": {"dataset_type": "image"},
                "optimization": {},
                "logging": {},
                "losses": losses,
            }
        )

    def _verdicts(self, losses: dict[str, Any]) -> list[tuple[bool, str]]:
        results = ConfigHealthChecker().check_loss_domain_block_match(self._settings(losses))
        return [(r.passed, r.message) for r in results]

    def test_a_latent_loss_under_image_losses_is_rejected(self) -> None:
        """Direction one. ``physics_equivariance`` is registered
        ``domain='latent'``."""
        verdicts = self._verdicts(
            {
                "policy": {"output_domain": "image"},
                "image_losses": [{"name": "gw_cross_field", "weight": 1.0}],
            }
        )
        assert any(not passed for passed, _ in verdicts), verdicts
        assert any("gw_cross_field" in msg for _, msg in verdicts)

    def test_the_same_loss_under_latent_losses_is_accepted(self) -> None:
        """Direction two. A check that only ever fires proves as little as one
        that never does."""
        verdicts = self._verdicts(
            {
                "policy": {"output_domain": "latent"},
                "latent_losses": [{"name": "gw_cross_field", "weight": 1.0}],
            }
        )
        assert all(passed for passed, _ in verdicts), verdicts

    def test_a_generic_loss_is_legal_in_every_block(self) -> None:
        """The corpus declares ``l1`` under ``image_losses`` 334 times and under
        ``kspace_losses`` 7 times. Both are correct -- ``l1`` is registered
        ``domain='agnostic'`` and imposes no placement constraint.

        This is the branch that was passing incidentally: "agnostic" failed to
        map onto the ``Domain`` literal and arrived as ``None``, so the generic
        losses were surviving on the unannotated escape hatch.
        """
        for block, domain in (
            ("image_losses", "image"),
            ("kspace_losses", "kspace"),
            ("complex_losses", "complex_image"),
        ):
            verdicts = self._verdicts(
                {"policy": {"output_domain": domain}, block: [{"name": "l1", "weight": 1.0}]}
            )
            assert all(passed for passed, _ in verdicts), (block, verdicts)

    def test_the_latent_list_is_actually_inspected(self) -> None:
        """``latent_losses`` is new; if the check's block map missed it, entries
        there would be graded against nothing."""
        from spectramr.config.schemas.loss import LOSS_LIST_DOMAINS

        assert "latent_losses" in LOSS_LIST_DOMAINS
        # `hermitian_symmetry` is registered domain='kspace'. Deliberately not
        # `log_spectral`, which reads as k-space from its name but is one of the
        # 104 unannotated losses -- it soft-skips, so it would have made this
        # test pass while proving nothing.
        verdicts = self._verdicts(
            {
                "policy": {"output_domain": "latent"},
                "latent_losses": [{"name": "hermitian_symmetry", "weight": 1.0}],
            }
        )
        assert any(not passed for passed, _ in verdicts), (
            "a kspace loss under latent_losses was not rejected, so the new "
            f"list is not being inspected: {verdicts}"
        )


class TestMetricNamesAreRegistered:
    """``metrics.compute`` is only safe to prefer over the flags if the names
    in it are checked. A flag naming a nonexistent metric merely does nothing;
    a list entry naming one must be a startup error."""

    @staticmethod
    def _settings(metrics: dict[str, Any], scoring_compute: list[str] | None = None) -> Any:
        from spectramr.config.schemas.base import CANONICAL_CONFIG_VERSION
        from spectramr.config.settings import TrainingSettings

        raw: dict[str, Any] = {
            "config_version": CANONICAL_CONFIG_VERSION,
            "model": {"model_type": "unet"},
            "data": {"dataset_type": "image"},
            "optimization": {},
            "logging": {},
            "metrics": metrics,
        }
        if scoring_compute is not None:
            raw["validation"] = {"scoring": {"compute": scoring_compute}}
        return TrainingSettings.settings_from_dict(raw)

    def test_a_flagless_registered_metric_is_accepted(self) -> None:
        """``brisque`` and ``auroc`` are registered with no ``compute_*`` flag,
        so they were unreachable from any config before the list existed."""
        r = ConfigHealthChecker().check_metric_names_are_registered(
            self._settings({"compute": ["brisque", "auroc", "psnr"]})
        )
        assert r.passed, r.message

    def test_an_unregistered_name_is_rejected(self) -> None:
        """``advanced_metrics`` is the identity target of
        ``compute_advanced_metrics`` -- a flag 249 arms set, defaulting True,
        that no code reads. As a list entry it must not pass quietly."""
        r = ConfigHealthChecker().check_metric_names_are_registered(
            self._settings({"compute": ["psnr", "advanced_metrics"]})
        )
        assert not r.passed
        assert "advanced_metrics" in r.message
        assert r.severity == "error"

    def test_an_arm_on_the_flags_is_skipped(self) -> None:
        """~800 corpus arms have no list; the check must have no opinion on
        them rather than a favourable one."""
        r = ConfigHealthChecker().check_metric_names_are_registered(
            self._settings({"compute_psnr": True})
        )
        assert r.passed
        assert r.severity == "info"
        assert "not used" in r.message

    def test_it_is_wired_into_the_tier1_dispatch(self) -> None:
        """A check nothing calls is worth exactly nothing."""
        import inspect

        src = inspect.getsource(ConfigHealthChecker.run_all_checks)
        assert "check_metric_names_are_registered" in src

    def test_the_validation_scoring_surface_is_checked_too(self) -> None:
        """PLANTED: a typo on the surface that actually grades the arm.

        ``metrics.compute`` configures the TRAINING computer;
        ``validation.scoring.compute`` configures the VALIDATION one, and the
        mixin prefers the latter when non-empty. This check read only the first
        until 2026-09-16, so an unregistered name here was not an error -- it was
        a column that never appeared, on the surface carrying the arm's headline
        numbers. Narrowing the check back to ``metrics.compute`` turns this red.
        """
        r = ConfigHealthChecker().check_metric_names_are_registered(
            self._settings({"compute": ["psnr"]}, scoring_compute=["psnr", "fabrication_excesss"])
        )
        assert not r.passed
        assert "fabrication_excesss" in r.message
        assert r.severity == "error"
        # The error has to name the key the reader must edit: pointing at
        # metrics.compute for a validation.scoring.compute typo sends them to a
        # list the name is not in.
        assert r.yaml_keys == ["validation.scoring.compute"], r.yaml_keys

    def test_a_former_alias_is_refused_on_each_surface(self) -> None:
        """PLANTED (owner decision 2026-11-26): configs name the canonical metric.

        ``hallucination_rate`` was an alias of ``fabrication_rate``; it is unregistered
        on both list surfaces, and the error names the canonical.
        """
        for metrics, scoring, key in (
            ({"compute": ["psnr", "hallucination_rate"]}, None, "metrics.compute"),
            ({"compute": ["psnr"]}, ["psnr", "hallucination_rate"], "validation.scoring.compute"),
        ):
            r = ConfigHealthChecker().check_metric_names_are_registered(
                self._settings(metrics, scoring_compute=scoring)
            )
            assert not r.passed and r.severity == "error"
            assert "retired spelling; use 'fabrication_rate'" in r.message, r.message
            assert r.yaml_keys == [key], r.yaml_keys

    @pytest.mark.parametrize("surface", ["metrics", "scoring"])
    def test_a_strategys_own_diagnostic_is_rejected(self, surface: str) -> None:
        name = ["relative_output_change"]
        settings = (
            self._settings({"compute": name})
            if surface == "metrics"
            else self._settings({"compute": ["psnr"]}, scoring_compute=name)
        )
        r = ConfigHealthChecker().check_metric_names_are_registered(settings)
        assert not r.passed and r.severity == "error"
        assert "strategy-only" in r.message

    def test_the_registered_null_band_names_pass_on_both_surfaces(self) -> None:
        """The cohort's instrumentation must be accepted, not merely unrejected."""
        names = [
            "ndcr",
            "fabrication_excess",
            "null_band_energy_deficit",
            "nse_hall",
            "eta_null",
            "power_spectrum_consistency",
        ]
        r = ConfigHealthChecker().check_metric_names_are_registered(
            self._settings({"compute": ["psnr"]}, scoring_compute=["psnr", *names])
        )
        assert r.passed, r.message
        assert "validation.scoring.compute" in r.message

    def test_both_surfaces_empty_is_skipped_not_passed_on_a_technicality(self) -> None:
        r = ConfigHealthChecker().check_metric_names_are_registered(
            self._settings({"compute_psnr": True}, scoring_compute=[])
        )
        assert r.passed and r.severity == "info"
        assert "not used" in r.message
        # Both surfaces named, so a reader of the skip knows which two lists were
        # looked at -- the old message named only one and the other went unread.
        assert "validation.scoring.compute" in r.message

    # --- #2819: the audit and the runtime apply one rule to the validation list ---

    _EMITTED = frozenset({"val_field_mse"})

    @staticmethod
    def _host_cls(emitted: frozenset[str], *, overrides_validation_step: bool) -> type:
        """A strategy on ``MetricsMixin.validation_step`` or one that overrides it (#2838)."""
        from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
        from spectramr.models.capabilities import StrategyCapabilities

        if overrides_validation_step:

            class OverridingStrategy(MetricsMixin):
                capabilities = StrategyCapabilities(emitted_metrics=emitted)

                def validation_step(self, input_batch, target_batch, **kwargs):
                    return {"val_loss": 0.0}

            return OverridingStrategy

        class MetricsPathStrategy(MetricsMixin):
            capabilities = StrategyCapabilities(emitted_metrics=emitted)

        return MetricsPathStrategy

    @staticmethod
    def _audit(scoring: list[str], host_cls: type, monkeypatch: Any) -> Any:
        """The audit resolves ``host_cls`` exactly as it resolves a real arm's strategy."""
        from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

        monkeypatch.setattr(TrainingStrategyFactory, "get_strategy_class", lambda _f, _s: host_cls)
        return ConfigHealthChecker().check_metric_names_are_registered(
            TestMetricNamesAreRegistered._settings({"compute_psnr": True}, scoring_compute=scoring)
        )

    @staticmethod
    def _runtime_accepts(scoring: list[str], host_cls: type) -> bool:
        from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
            validation_metric_set,
        )

        config = SimpleNamespace(
            validation=SimpleNamespace(scoring=SimpleNamespace(compute=scoring))
        )
        try:
            validation_metric_set(config, host_cls)
        except ValueError:
            return False
        return True

    @pytest.mark.parametrize(
        ("scoring", "overrides", "accepted"),
        [
            (["val_loss", "psnr"], True, True),  # red before #2819: val_loss was "unregistered"
            (["val_loss", "psnr"], False, True),  # #2838 refused this; d1d4ec250a: both default paths write it
            (["field_mse"], False, True),  # red before #2819: a declared emitted key
            (["val_not_a_metric"], True, False),
            (["psnr_4x"], True, False),  # the computer gets the name verbatim; no suffix strip
        ],
    )
    def test_the_audit_rejects_exactly_what_the_runtime_rejects(
        self, scoring: list[str], overrides: bool, accepted: bool, monkeypatch: Any
    ) -> None:
        """PLANTED: parity on a strategy that declares its emitted set."""
        from spectramr.core.metrics import MetricsRegistry

        assert not MetricsRegistry.is_registered("psnr_4x")
        host_cls = self._host_cls(self._EMITTED, overrides_validation_step=overrides)
        assert self._runtime_accepts(scoring, host_cls) is accepted
        r = self._audit(scoring, host_cls, monkeypatch)
        assert r.passed is accepted, r.message
        if not accepted:
            assert r.yaml_keys == ["validation.scoring.compute"]
            assert host_cls.__name__ in r.message

    def test_val_loss_passes_on_a_strategy_that_declares_nothing(self, monkeypatch: Any) -> None:
        """The exp_promoted_kspace_inr shape: val_loss alone, KSpaceINR declares no emitted set."""
        host_cls = self._host_cls(frozenset(), overrides_validation_step=True)
        r = self._audit(["val_loss"], host_cls, monkeypatch)
        assert r.passed, r.message

    def test_val_loss_passes_on_the_metrics_mixin_path(self, monkeypatch: Any) -> None:
        """``MetricsMixin.validation_step`` writes ``val_loss`` (d1d4ec250a), so the MRF path accepts it."""
        host_cls = self._host_cls(frozenset(), overrides_validation_step=False)
        r = self._audit(["val_loss"], host_cls, monkeypatch)
        assert r.passed, r.message

    def test_an_unowned_name_still_errors_when_the_strategy_declares_nothing(
        self, monkeypatch: Any
    ) -> None:
        """The audit stays stricter than the runtime's census-only log on silent strategies."""
        host_cls = self._host_cls(frozenset(), overrides_validation_step=True)
        r = self._audit(["val_loss", "val_not_a_metric"], host_cls, monkeypatch)
        assert not r.passed and r.severity == "error"
        assert "val_not_a_metric" in r.message and "val_loss" not in r.message


class TestDeclaredKeysAreNotDiscarded:
    """Issues #675 / #681: keys an ``extra="ignore"`` block silently drops.

    This class of defect is invisible to every other check in the file, because
    the resolved config is *correct* — the value simply is not in it. The YAML
    advertises a knob (419 arms set ``logging.project_name``, 417 set
    ``enable_wandb``; neither field exists) and the run never sees it.

    The check reads ``ExecutionLedger``, which is a **contextvar**, so the two
    cases that must never be confused are "measured, found none" and "nothing
    armed the ledger, so nobody looked". Both would otherwise render as a clean
    pass — the exact silence this check exists to break.
    """

    @staticmethod
    def _run(config):
        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        return ConfigHealthChecker().check_declared_keys_are_not_discarded(config)

    def test_no_ledger_reports_not_measured_not_clean(self) -> None:
        from spectramr.core.execution_ledger import ExecutionLedger

        ExecutionLedger.reset()
        assert ExecutionLedger.current() is None
        result = self._run(object())
        assert result.passed is True
        assert "NOT measured" in result.message, (
            "an unarmed ledger must not read as 'no discarded keys' — that is "
            "the silence-reads-as-success defect"
        )

    def test_a_clean_load_says_so_distinctly(self) -> None:
        from spectramr.core.execution_ledger import ExecutionLedger

        ExecutionLedger.begin_run(source="test")
        result = self._run(object())
        assert result.passed is True
        assert "every declared key reached" in result.message
        assert "NOT measured" not in result.message

    def test_a_dropped_key_is_reported_with_its_dotted_path(self) -> None:
        from spectramr.core.execution_ledger import (
            ExecutionLedger,
            SubstitutionClass,
        )

        ledger = ExecutionLedger.begin_run(source="test")
        ledger.record(
            class_id=SubstitutionClass.EXTRA_IGNORE_DROPPED,
            site="test",
            stage="config_finalize",
            path="logging.project_name",
            requested="spectramr_research",
            resolved=None,
            reason="test fixture",
            severity="error",
        )
        result = self._run(object())
        assert "logging.project_name" in result.message
        assert result.yaml_keys == ["logging.project_name"]
        assert result.fix_hint

    def test_it_is_advisory_by_design(self) -> None:
        """~1,279 corpus declarations. A warning would exit 2 under --strict
        (pitfall #10) and fail hundreds of arms for a no-behaviour-change
        finding. Same polarity as ``check_workflow_declared``: report, then
        ratchet once the corpus is drained. Pinned so the ratchet is a decision
        rather than an accident."""
        from spectramr.core.execution_ledger import (
            ExecutionLedger,
            SubstitutionClass,
        )

        ledger = ExecutionLedger.begin_run(source="test")
        ledger.record(
            class_id=SubstitutionClass.EXTRA_IGNORE_DROPPED,
            site="test",
            stage="config_finalize",
            path="logging.enable_wandb",
            requested=True,
            resolved=None,
            reason="test fixture",
            severity="error",
        )
        result = self._run(object())
        assert result.severity == "info"
        assert result.passed is True

    def test_other_substitution_classes_do_not_trigger_it(self) -> None:
        """Anti-vacuity. ``EXTRA_ALLOW_UNTYPED`` is a different finding (the key
        is carried, just unvalidated); counting it here would inflate the number
        and blur two distinct defects."""
        from spectramr.core.execution_ledger import (
            ExecutionLedger,
            SubstitutionClass,
        )

        ledger = ExecutionLedger.begin_run(source="test")
        ledger.record(
            class_id=SubstitutionClass.EXTRA_ALLOW_UNTYPED,
            site="test",
            stage="config_finalize",
            path="training.diffusion.canary",
            requested=1,
            resolved=1,
            reason="test fixture",
            severity="warning",
        )
        result = self._run(object())
        assert "every declared key reached" in result.message


class TestPinMemoryCheckActuallyRuns:
    """`check_pin_memory_no_cuda` short-circuited to a passing "n/a" for EVERY config.

    It read `getattr(config, "device", "")`, but phase 4b moved the key to
    `run.device`, so the string was always `""`, never `"cpu"`, and the guard
    returned before reaching the check. Line 6651 already read the CANONICAL
    `data.loader.pin_memory` -- half the check had been migrated. "Skipped" and
    "passed" are the same boolean here, which is why nothing noticed.
    """

    @staticmethod
    def _settings(device: str, pin_memory: bool):
        from spectramr.config.settings import TrainingSettings

        return TrainingSettings.settings_from_dict(
            {
                "data": {
                    "loader": {"pin_memory": pin_memory},
                },
                "optimization": {"optimizer": {"learning_rate": 1e-4}},
                "logging": {},
                "model": {"model_type": "unet"},
                "run": {"device": device},
            }
        )

    def test_cpu_plus_pin_memory_now_fires(self):
        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        result = ConfigHealthChecker().check_pin_memory_no_cuda(self._settings("cpu", True))
        assert result.passed is False
        assert "pin_memory" in result.message

    def test_cuda_is_genuinely_not_applicable(self):
        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        result = ConfigHealthChecker().check_pin_memory_no_cuda(self._settings("cuda", True))
        assert result.passed is True  # n/a -- pin_memory is correct on CUDA

    def test_cpu_without_pin_memory_passes(self):
        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        result = ConfigHealthChecker().check_pin_memory_no_cuda(self._settings("cpu", False))
        assert result.passed is True


class TestLegacyConfigVersionIsRefusedByTheLoader:
    """The successor to ``check_config_version_is_canonical``, now deleted.

    That check read the ledger for a ``config_version``
    ``VALUE_CHANGED_ON_FINALIZE`` record emitted by the fold in
    ``_bind_config_version``. With legacy versions refused outright the fold is
    gone, so the record can never appear and the check could only ever return
    "canonical" -- a pass that measures nothing (pitfall #16).

    What replaced it is strictly stronger and one layer earlier: a legacy
    version cannot produce a ``TrainingSettings`` at all, so there is no
    resolved config left for any audit to run on. These pin that, and pin that
    the deleted check does not quietly come back.
    """

    @staticmethod
    def _write(tmp_path: Any, declared: str) -> Any:
        import yaml

        doc = {
            "config_version": declared,
            "data": {},
            "optimization": {"optimizer": {"learning_rate": 1e-4}},
            "logging": {},
            "model": {"model_type": "unet"},
        }
        path = tmp_path / f"arm_{declared.replace('.', '_')}.yaml"
        path.write_text(yaml.dump(doc))
        return path

    @pytest.mark.parametrize("declared", ["6.0", "6.1"])
    def test_a_legacy_version_cannot_be_loaded_at_all(self, tmp_path, declared):
        from spectramr.config.settings import TrainingSettings

        with pytest.raises(ValueError, match="not supported"):
            TrainingSettings.from_yaml(self._write(tmp_path, declared))

    def test_the_canonical_version_still_loads(self, tmp_path):
        """Anti-vacuity. Without this, a loader broken for EVERY version would
        satisfy the refusal test above and still look like a working ratchet."""
        from spectramr.config.schemas.base import CANONICAL_CONFIG_VERSION
        from spectramr.config.settings import TrainingSettings

        settings = TrainingSettings.from_yaml(self._write(tmp_path, CANONICAL_CONFIG_VERSION))
        assert settings.run.config_version == CANONICAL_CONFIG_VERSION

    def test_the_dead_check_is_gone(self):
        """Asserted via ``hasattr``, not by scanning ``run_all_checks`` source.

        The call site keeps a comment naming the deleted method, so a source
        scan would match the comment and pass whether or not the method exists.
        """
        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        assert not hasattr(ConfigHealthChecker, "check_config_version_is_canonical")


class TestM4RawNexTargetModeDeclared:
    """An m4raw arm silent on `data.target_mode` grades against a degraded target.

    `complex_mean` is the schema default and is right for every dataset EXCEPT
    M4Raw, whose repetitions are phase-incoherent: complex-averaging them cancels
    signal, so the "high-SNR NEX reference" lands BELOW one repetition in SNR with
    scrambled phase.

    Silence is an error on the m4raw route only (plan decisions 15 and 17); every
    loadable m4raw arm under `git ls-files experiments` declares the key.
    """

    @staticmethod
    def _load(tmp_path, name: str, **data_overrides):
        import yaml

        from spectramr.config.settings import TrainingSettings

        data = {}
        data.update(data_overrides)
        path = tmp_path / f"{name}.yaml"
        path.write_text(
            yaml.dump(
                {
                    "config_version": "1.0",
                    "data": data,
                    "optimization": {"optimizer": {"learning_rate": 1e-4}},
                    "logging": {},
                    "model": {"model_type": "unet"},
                }
            )
        )
        return TrainingSettings.from_yaml(path)

    @staticmethod
    def _check(settings):
        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        return ConfigHealthChecker().check_m4raw_nex_target_mode_declared(settings)

    def test_m4raw_arm_silent_on_target_mode_is_flagged(self, tmp_path):
        settings = self._load(tmp_path, "silent", dataset_type="m4raw")
        # The tell: the RESOLVED value cannot distinguish this arm from one that
        # chose complex_mean deliberately. Only model_fields_set can.
        assert settings.data.target_mode == "complex_mean"
        assert "target_mode" not in settings.data.model_fields_set

        result = self._check(settings)
        assert result.passed is False
        assert result.severity == "error"
        assert "does not declare" in result.message
        assert result.yaml_keys == ["data.target_mode"]
        assert "phase_aligned_mean" in result.fix_hint

    def test_phase_aligned_mean_passes(self, tmp_path):
        settings = self._load(
            tmp_path, "aligned", dataset_type="m4raw", target_mode="phase_aligned_mean"
        )
        result = self._check(settings)
        assert result.passed is True
        assert "phase_aligned_mean" in result.message

    def test_explicit_complex_mean_reads_differently_from_silence(self, tmp_path):
        """A default nobody chose and an affirmative choice are two findings.

        Resolution collapses them -- both read `complex_mean`. Reporting them
        identically would tell an owner triaging the 47 silent arms nothing about
        which ones were a deliberate legacy comparison.
        """
        chosen = self._load(tmp_path, "chosen", dataset_type="m4raw", target_mode="complex_mean")
        silent = self._load(tmp_path, "silent2", dataset_type="m4raw")
        assert chosen.data.target_mode == silent.data.target_mode == "complex_mean"

        chosen_msg = self._check(chosen).message
        silent_msg = self._check(silent).message
        assert chosen_msg != silent_msg
        assert "explicitly" in chosen_msg
        assert "does not declare" in silent_msg

    def test_non_m4raw_arm_is_not_flagged(self, tmp_path):
        """complex_mean is the correct default everywhere else -- do not nag."""
        settings = self._load(tmp_path, "kspace", dataset_type="kspace")
        result = self._check(settings)
        assert result.passed is True
        assert "n/a" in result.message

    def test_target_mode_on_a_route_that_never_reads_it_is_flagged(self, tmp_path):
        """#1870: baseline_m4raw_unet_4x declared phase_aligned_mean on kspace."""
        settings = self._load(
            tmp_path, "inert", dataset_type="kspace", target_mode="phase_aligned_mean"
        )
        result = self._check(settings)
        assert result.passed is False
        assert result.severity == "warning"
        assert "never reads it" in result.message

    @staticmethod
    def _triplet(target_mode: str):
        from types import SimpleNamespace

        from spectramr.config.schemas.data import DataConfigSchema

        data = DataConfigSchema.model_construct(
            _fields_set={"dataset_type", "target_mode"},
            dataset_type="m4raw_triplet",
            target_mode=target_mode,
        )
        return SimpleNamespace(data=data)

    def test_the_triplet_routes_pinned_target_mode_is_not_flagged(self):
        """The schema requires phase_aligned_mean on m4raw_triplet (its builder serves the
        registered NEX averages), so declaring it states the route's fact. Flagging it
        made every triplet arm fail the audit: deleting the key fails the schema."""
        result = self._check(self._triplet("phase_aligned_mean"))
        assert result.passed is True

    def test_another_target_mode_on_the_triplet_route_is_flagged(self):
        """Planted: a value the triplet builder never serves is still an inert declaration."""
        result = self._check(self._triplet("rep_pair"))
        assert result.passed is False
        assert result.severity == "warning"
        assert "never reads it" in result.message

    def test_explicit_complex_mean_stays_advisory(self, tmp_path):
        chosen = self._load(tmp_path, "legacy", dataset_type="m4raw", target_mode="complex_mean")
        result = self._check(chosen)
        assert result.passed is False
        assert result.severity == "info"

    @pytest.mark.parametrize("dataset_type", ["m4raw_triplet", "kspace"])
    def test_silence_off_the_m4raw_route_is_not_a_missing_key(self, dataset_type):
        """The triplet and kspace routes never read target_mode, so it is never demanded there."""
        from types import SimpleNamespace

        from spectramr.config.schemas.data import DataConfigSchema

        data = DataConfigSchema.model_construct(
            _fields_set={"dataset_type"}, dataset_type=dataset_type
        )
        result = self._check(SimpleNamespace(data=data))
        assert result.passed is True
        assert "n/a" in result.message

    def test_a_silent_m4raw_arm_is_an_error_through_run_all_checks(self, tmp_path):
        """Planted violation on the production path: the aggregate audit report blocks it."""
        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        settings = self._load(tmp_path, "silent_run_all", dataset_type="m4raw")
        report = ConfigHealthChecker().run_all_checks(settings)
        found = [r for r in report.results if r.check_name == "m4raw_nex_target_mode_declared"]
        assert len(found) == 1
        assert found[0].passed is False and found[0].severity == "error"

    def test_the_check_is_wired_into_run_all_checks(self):
        import inspect

        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        src = inspect.getsource(ConfigHealthChecker.run_all_checks)
        assert "check_m4raw_nex_target_mode_declared" in src


class TestAccelerationPresentAdvisesTheCanonicalBlock:
    """The check READS the canonical block; its remediation must NAME it too.

    ``check_acceleration_present`` has always read ``config.undersampling``,
    but its message, ``yaml_keys`` and ``fix_hint`` still named the
    pre-2026-08-02 ``acceleration:``. A user following that advice wrote a
    retired spelling -- which LOADS (the rename's posture is ``fold``), and
    that is precisely why nothing caught it: the guidance was wrong in the one
    direction that never produces a failure.

    ``yaml_keys`` is user-facing rather than an auto-fix key: ``cli/app.py``
    prints it as ``keys: ...`` and serialises it into the audit JSON.
    """

    @staticmethod
    def _kspace_arm_without_undersampling():
        return SimpleNamespace(
            data=SimpleNamespace(dataset_type="kspace"),
            undersampling=None,
        )

    def test_it_still_fires(self) -> None:
        """Guard the guard: the advice fix must not have silenced the check."""
        result = ConfigHealthChecker().check_acceleration_present(
            self._kspace_arm_without_undersampling()
        )
        assert result.passed is False
        assert result.severity == "error"

    def test_the_remediation_names_only_the_canonical_block(self) -> None:
        result = ConfigHealthChecker().check_acceleration_present(
            self._kspace_arm_without_undersampling()
        )
        advice = f"{result.message}\n{result.fix_hint}"
        assert list(result.yaml_keys) == ["undersampling"]
        assert "undersampling:" in advice
        # The retired spelling must not be suggested as a block to ADD. Bare
        # "acceleration" still appears legitimately (`base_acceleration`), so
        # key on the block form.
        assert "\nacceleration:" not in advice
        assert "top-level acceleration:" not in advice

    def test_a_declared_block_passes(self) -> None:
        result = ConfigHealthChecker().check_acceleration_present(
            SimpleNamespace(
                data=SimpleNamespace(dataset_type="kspace"),
                undersampling=SimpleNamespace(base_acceleration=4),
            )
        )
        assert result.passed is True


class TestAccelerationPresentAcceptsALoaderMaskProducer:
    """A registry transform that emits the acquisition ``mask`` IS the undersampling.

    CoNEX (``self_supervised/conex_*``) masks the input in the loader with
    ``complementary_rep_masking``; an ``undersampling:`` block beside it would be
    a second, unread owner. The exemption keys on the registry's ``produces``
    declaration, so the planted cases below are the transforms that do NOT
    produce ``mask`` and must not open it.
    """

    @staticmethod
    def _arm(*transforms: str):
        return SimpleNamespace(
            data=SimpleNamespace(
                dataset_type="m4raw",
                processing=SimpleNamespace(
                    transforms=[SimpleNamespace(name=n, kwargs={}) for n in transforms]
                ),
            ),
            undersampling=None,
            workflow=SimpleNamespace(task="reconstruction"),
        )

    def test_the_mask_producer_satisfies_the_check(self) -> None:
        result = ConfigHealthChecker().check_acceleration_present(
            self._arm("complementary_rep_masking")
        )
        assert result.passed is True
        assert "complementary_rep_masking" in result.message

    @pytest.mark.parametrize(
        "transforms",
        [(), ("espirit_sensitivity",), ("foreground_mask",)],
        ids=["none", "coil-maps-only", "a-mask-that-is-not-the-acquisition"],
    )
    def test_a_transform_that_emits_no_acquisition_mask_does_not(self, transforms) -> None:
        result = ConfigHealthChecker().check_acceleration_present(self._arm(*transforms))
        assert result.passed is False
        assert result.severity == "error"

    def test_a_dict_shaped_entry_is_read_too(self) -> None:
        arm = self._arm()
        arm.data.processing.transforms = [{"name": "complementary_rep_masking"}]
        assert ConfigHealthChecker().check_acceleration_present(arm).passed is True


# ---------------------------------------------------------------------------
# #931 — the check granted a pass to any arm declaring the knob
# ---------------------------------------------------------------------------


class TestMetricDomainMatchesLossOutput:
    """`check_metric_domain_matches_loss_output` must ask the resolver.

    It used to ask `bool(metrics.transform)` — so declaring the knob asserted
    the domains were bridged, without checking that the named transform exists
    or that a bridge was even needed. A facade (pitfall #16) inside the audit.
    """

    @staticmethod
    def _config(*, loss_domain="kspace", metric_domain="image", **metrics_kwargs):
        metrics_kwargs.setdefault("transform", None)
        return SimpleNamespace(
            losses=SimpleNamespace(policy=SimpleNamespace(output_domain=loss_domain)),
            metrics=SimpleNamespace(domain=metric_domain, **metrics_kwargs),
            validation=block_stub("validation"),
        )

    def test_a_transform_the_dispatcher_cannot_execute_fails_the_audit(self):
        """The 146 arms declaring `ifft_mag_combine` / `ifft_mag`.

        No branch dispatches either, so before this change they silently graded
        untransformed tensors. Now the run raises, and the audit says so
        pre-flight instead of letting it die mid-epoch.
        """
        result = ConfigHealthChecker().check_metric_domain_matches_loss_output(
            self._config(transform="ifft_mag_combine")
        )
        assert not result.passed
        assert result.severity == "error"
        assert "not implemented" in result.message

    def test_the_fix_hint_refuses_to_guess_the_intent(self):
        """Aliasing to `ifft_magnitude` is the wrong repair for 112 of the 146.

        Those have `losses.output_domain` and `infer_output_domain` both
        `image`; an IFFT there gives a Fourier magnitude, not a coil combine.
        The hint must say so rather than proposing a one-line sed.
        """
        result = ConfigHealthChecker().check_metric_domain_matches_loss_output(
            self._config(transform="ifft_mag_combine")
        )
        assert "Do NOT assume" in (result.fix_hint or "")

    def test_a_losing_declaration_is_still_checked(self):
        """`metrics.transform` loses precedence on the validation path.

        But `_compute_training_metrics` dispatches from that very block, so an
        undispatchable name there is still a live defect and must be reported
        even when `output_transform` outranks it.
        """
        config = self._config(transform="ifft_mag_combine")
        config.validation = block_stub("validation", output_transform="ifft_magnitude")
        result = ConfigHealthChecker().check_metric_domain_matches_loss_output(config)
        assert not result.passed

    def test_a_transform_firing_where_domains_agree_is_a_finding(self):
        """The inverse facade.

        `bridged = name is not None` would certify an arm whose metric and loss
        domains ALREADY agree and which still runs an IFFT — no mismatch
        existed, and the transform moves the metric out of the shared domain.
        Exactly the 112-arm shape that made aliasing unsafe.
        """
        config = self._config(loss_domain="image", metric_domain="image")
        config.validation = block_stub("validation", output_transform="ifft_magnitude")
        result = ConfigHealthChecker().check_metric_domain_matches_loss_output(config)
        assert "already agree" in result.message

    def test_unbridged_mismatch_is_still_reported(self):
        result = ConfigHealthChecker().check_metric_domain_matches_loss_output(self._config())
        assert "may grade the wrong physical quantity" in result.message
        assert result.severity == "info"

    def test_the_fix_hint_names_the_knob_the_validation_path_reads(self):
        """It used to recommend `metrics.transform`.

        That knob is read by the training-metrics path only, so recommending it
        for a validation-domain mismatch is how 236 declarations accumulated
        against a key that could not fix the reported problem.
        """
        result = ConfigHealthChecker().check_metric_domain_matches_loss_output(self._config())
        assert "validation.scoring.output_transform" in (result.fix_hint or "")

    def test_the_none_sentinel_is_not_a_transform(self):
        """`metrics.transform: 'none'` bridges nothing — it IS the absence."""
        result = ConfigHealthChecker().check_metric_domain_matches_loss_output(
            self._config(transform="none")
        )
        assert result.passed
        assert "may grade the wrong physical quantity" in result.message

    def test_a_real_transform_still_counts_as_a_bridge(self):
        config = self._config(transform=None)
        config.validation = block_stub("validation", output_transform="ifft_sense_adjoint")
        result = ConfigHealthChecker().check_metric_domain_matches_loss_output(config)
        assert result.passed
        assert "bridged" in result.message

    def test_a_dispatchable_metrics_transform_still_bridges(self):
        """This check is about `metrics.domain`, and the path that reads it —
        `_compute_training_metrics` — is the one that dispatches
        `metrics.transform`. So the key DOES bridge here, even though the
        validation path ignores it. Only an *undispatchable* name may not.
        """
        result = ConfigHealthChecker().check_metric_domain_matches_loss_output(
            self._config(transform="ifft_sense_adjoint")
        )
        assert result.passed
        assert "bridged" in result.message


# ---------------------------------------------------------------------------
# #933 — check_physics_config asked `physics is None`, which the schema
# makes unsatisfiable (PhysicsConfigSchema is always constructed). Re-aimed
# at the answerable question: physics present but INERT (data consistency
# disabled AND no undersampling/sampling-mask block) on a k-space
# reconstruction/diffusion arm.
#
# Lands at severity="info" (advisory-first), NOT "error": a 2026-08-12
# blast-radius measurement found the predicate genuinely fires on only
# 2/120 applicable experiments/inprogress arms, but at least one of those
# two (workflow_baselines/b0_structural_denoise_m4raw.yaml) is a documented,
# deliberate no-physics denoising control, not a bug -- its own header says
# "No acceleration, no physics block, no DC, no coil maps, no adapters".
# A blanket workflow.task=="denoising" exemption would not be correct
# either (the second flagged arm shares the posture under
# workflow.task=="reconstruction"), so this stays advisory rather than
# guessing a task-vocabulary exemption. See config_health_checker.py's
# check_physics_config docstring for the full reasoning.
# ---------------------------------------------------------------------------


def _kspace_recon_settings(*, data_consistency_enabled: bool, sampling_mask: str | None) -> Any:
    """Minimal config-shaped object for check_physics_config.

    ``sampling_mask`` maps onto ``undersampling.sampling_pattern``
    (``config/schemas/acceleration.py``, the v6.1 alias for the dominant
    Cartesian sampling pattern) when given; ``None`` means no
    ``undersampling:`` block was declared at all — the same "block absence"
    signal ``check_acceleration_present`` reads.
    """
    return SimpleNamespace(
        training=SimpleNamespace(
            strategy_class=(
                "spectramr.infrastructure.training.strategies."
                "reconstruction.ReconstructionTrainingStrategy"
            )
        ),
        data=SimpleNamespace(
            dataset_type="kspace",
            coils=SimpleNamespace(processing_mode="rss"),
        ),
        physics=SimpleNamespace(data_consistency=SimpleNamespace(enabled=data_consistency_enabled)),
        undersampling=(
            None if sampling_mask is None else SimpleNamespace(sampling_pattern=sampling_mask)
        ),
    )


def test_physics_check_flags_an_inert_physics_block() -> None:
    """A k-space recon arm with DC disabled and no sampling mask has inert physics.

    The old gate asked `physics is None`, which the schema makes unsatisfiable. This
    asks the answerable question, so it must be capable of a non-passing result.
    """
    settings = _kspace_recon_settings(data_consistency_enabled=False, sampling_mask=None)
    results = ConfigHealthChecker().check_physics_config(settings)
    assert results, "check emitted nothing at all -- it is still structurally dead"
    assert any(not r.passed for r in results)


def test_physics_check_inert_finding_is_advisory_not_blocking() -> None:
    """The inert-physics finding must be severity="info" -- NOT "error"/"warning".

    A repointed error/warning-severity landing would false-positive on
    documented no-physics denoising/restoration controls (e.g.
    workflow_baselines/b0_structural_denoise_m4raw.yaml, whose own header
    says "No acceleration, no physics block, no DC, no coil maps, no
    adapters"), reproducing the exact failure mode check_legacy_schema_mixing
    was deleted for: firing on legitimate, documented, intentional use.
    `passed` stays False -- the structural finding (DC off, no undersampling
    block) is definite -- but `severity="info"` keeps it out of both
    HealthCheckReport.passed/.warnings (single-file audit) and the bulk-mode
    n_errors/n_warnings tally, so it never blocks --strict.
    """
    settings = _kspace_recon_settings(data_consistency_enabled=False, sampling_mask=None)
    results = ConfigHealthChecker().check_physics_config(settings)
    inert = [r for r in results if not r.passed]
    assert inert, "the inert case must still produce a non-passing result"
    assert all(r.severity == "info" for r in inert)


def test_physics_check_passes_and_says_so_when_physics_is_live() -> None:
    """The passed=True fallback: 'ran and found nothing' must be distinguishable."""
    settings = _kspace_recon_settings(data_consistency_enabled=True, sampling_mask="equispaced")
    results = ConfigHealthChecker().check_physics_config(settings)
    assert results and all(r.passed for r in results)


def test_physics_check_is_a_noop_off_the_recon_diffusion_kspace_path() -> None:
    """Anti-vacuity: the applicability gate must still exclude non-k-space arms."""
    settings = SimpleNamespace(
        training=SimpleNamespace(strategy_class="some_other_strategy"),
        data=SimpleNamespace(
            dataset_type="nifti_paired", coils=SimpleNamespace(processing_mode=None)
        ),
        physics=SimpleNamespace(data_consistency=SimpleNamespace(enabled=False)),
        undersampling=None,
    )
    assert ConfigHealthChecker().check_physics_config(settings) == []


class TestDiffusionStepChecksReadTheCanonicalField:
    """The three step-count checks resolve `timesteps`, not the retired name.

    Each used to be `getattr(diff_cfg, "timesteps", None) or getattr(diff_cfg,
    "num_timesteps", None)`. The fallback half was dead — no schema carries
    `num_timesteps` — but unlike the reads in `forward_probe` and
    `quality_matching_strategy`, these tried the CANONICAL name FIRST and were
    therefore correct all along. Removing dead weight should not change an
    answer, so pin the answers.
    """

    def test_no_schema_carries_the_retired_field(self) -> None:
        """The premise of the deletion, asserted rather than assumed."""
        import importlib
        import pkgutil

        import spectramr.config.schemas as schemas

        carriers = []
        for mod_info in pkgutil.walk_packages(schemas.__path__, schemas.__name__ + "."):
            try:
                module = importlib.import_module(mod_info.name)
            except Exception:
                continue
            for attr in dir(module):
                fields = getattr(getattr(module, attr, None), "model_fields", None)
                if isinstance(fields, dict) and "num_timesteps" in fields:
                    carriers.append(f"{mod_info.name}.{attr}")
        assert not carriers, f"a schema carries `num_timesteps` again: {carriers}"

    def test_the_acceleration_block_carries_schedule_steps(self) -> None:
        """Anti-vacuity for the sibling deletion: `accel` genuinely has this
        field, so reading it alone is not the same as reading nothing."""
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema

        assert "schedule_steps" in AccelerationConfigSchema.model_fields


class TestFatalHealthChecks:
    """``FATAL_HEALTH_CHECKS`` is the checker's declaration of which failures
    are terminal, so the pipeline no longer hardcodes a check name.

    The set is load-bearing in one direction only: adding a name makes a run
    that used to warn-and-continue abort instead. Most members are checks the
    builder raises on regardless, so membership changes WHERE the run dies;
    ``context_metrics_routed`` is admitted by owner decision, because the run
    would train without the measurement it was configured to report.
    """

    def test_the_context_routing_check_is_fatal(self):
        from spectramr.infrastructure.validation.config_health_checker import (
            FATAL_HEALTH_CHECKS,
        )

        assert "context_metrics_routed" in FATAL_HEALTH_CHECKS

    def test_the_deepspeed_extra_check_is_fatal(self):
        """It was not, and its own message described the resulting waste."""
        from spectramr.infrastructure.validation.config_health_checker import (
            FATAL_HEALTH_CHECKS,
        )

        assert "deepspeed_extra_installed" in FATAL_HEALTH_CHECKS

    def test_the_set_is_small_and_deliberate(self):
        """~150 checks return severity='error'; promoting them wholesale would
        turn the gate into a blanket refusal of configs that genuinely train.

        This is a tripwire, not a style rule: if the set grows past a handful,
        someone is using it as a severity synonym rather than a certainty claim.
        """
        from spectramr.infrastructure.validation.config_health_checker import (
            FATAL_HEALTH_CHECKS,
        )

        # Eight since 2026-11-23: pre_loss_target_channel_resolution and cohort_metric_refusal
        # mirror raises at the first train step. Raise this only for another owner decision.
        assert len(FATAL_HEALTH_CHECKS) <= 8, (
            "FATAL_HEALTH_CHECKS is for checks whose failure makes the run "
            "IMPOSSIBLE, not for every error-severity finding"
        )

    def test_a_missing_deepspeed_extra_is_reported_as_an_error(self, monkeypatch):
        """The check's own polarity, independent of the pipeline wiring.

        A stub config rather than a real ``TrainingSettings``: the check reads
        only ``config.parallel.strategy`` through ``getattr``, and building a
        schema-valid deepspeed config means satisfying a cross-field validator
        (``strategy: deepspeed`` requires ``deepspeed.enabled: true``) that has
        nothing to do with whether the package is importable.
        """
        import importlib.util
        from types import SimpleNamespace

        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        cfg = SimpleNamespace(parallel=SimpleNamespace(strategy="deepspeed"))
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
        result = ConfigHealthChecker().check_deepspeed_extra_installed(cfg)

        assert result.passed is False
        assert result.severity == "error"
        assert result.fix_hint is not None and "deepspeed" in result.fix_hint

    def test_the_check_passes_when_the_package_is_importable(self, monkeypatch):
        """CONTROL: proves the test above is driven by the probe, not by the
        stub config always failing."""
        import importlib.util
        from types import SimpleNamespace

        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        cfg = SimpleNamespace(parallel=SimpleNamespace(strategy="deepspeed"))
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
        result = ConfigHealthChecker().check_deepspeed_extra_installed(cfg)

        assert result.passed is True


class TestZeroStageHasRanksToShard:
    """ZeRO partitions across ranks; at world size 1 it partitions nothing.

    The check exists because single-rank ZeRO is not neutral -- the engine still
    builds 500 MB reduction buckets, installs the gradient hooks, and logs
    ``zero_stage=2`` as though it were sharding. But its POLARITY is the design
    decision worth pinning, and it is the opposite of what the defect suggests:
    it must never gate. ``parallel.num_devices`` defaults to 1 and is
    OVERWRITTEN from ``LOCAL_WORLD_SIZE`` by ``pipelines/distributed.py`` on any
    ``train-distributed`` launch, so a warning would fire on every
    launcher-driven DeepSpeed arm in the corpus -- and no config edit could
    silence it, because the knob it pointed at is the one the launcher discards.
    """

    @staticmethod
    def _cfg(strategy="deepspeed", stage=2, num_devices=1, num_nodes=1):
        from types import SimpleNamespace

        return SimpleNamespace(
            parallel=SimpleNamespace(
                strategy=strategy,
                num_devices=num_devices,
                num_nodes=num_nodes,
                deepspeed=SimpleNamespace(zero_stage=stage),
            )
        )

    @staticmethod
    def _run(cfg):
        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        return ConfigHealthChecker().check_deepspeed_zero_stage_has_ranks_to_shard(cfg)

    def test_a_non_deepspeed_arm_is_not_applicable(self):
        result = self._run(self._cfg(strategy="ddp"))
        assert result.passed is True
        assert "n/a" in result.message

    def test_stage_zero_is_not_applicable(self):
        """``zero_stage: 0`` is the deliberate single-rank answer, so flagging it
        would flag the fix this check recommends."""
        result = self._run(self._cfg(stage=0))
        assert result.passed is True
        assert "n/a" in result.message

    @pytest.mark.parametrize(
        ("num_devices", "num_nodes", "world"),
        [(2, 1, 2), (4, 1, 4), (1, 2, 2), (4, 2, 8)],
    )
    def test_a_multi_rank_topology_has_something_to_shard(self, num_devices, num_nodes, world):
        """World size is the PRODUCT; a 1x2 arm shards as surely as a 2x1 one."""
        result = self._run(self._cfg(num_devices=num_devices, num_nodes=num_nodes))
        assert result.passed is True
        assert str(world) in result.message

    @pytest.mark.parametrize("stage", [1, 2, 3])
    def test_every_stage_is_flagged_at_one_rank(self, stage):
        """Stage 1/2/3 all divide by world size, so all three are inert at 1."""
        result = self._run(self._cfg(stage=stage))
        assert result.category == "deepspeed_zero_stage_inert_at_single_rank"
        assert "partitions nothing" in result.message

    def test_the_advisory_never_gates(self):
        """THE assertion. ``HealthCheckReport.passed`` counts only non-passing
        errors and ``.warnings`` only non-passing warnings, so an info result
        that passes contributes to neither -- which is what keeps a
        launcher-driven arm's audit exit code at 0."""
        from spectramr.infrastructure.validation.config_health_checker import (
            HealthCheckReport,
        )

        result = self._run(self._cfg())
        assert result.passed is True
        assert result.severity == "info"

        report = HealthCheckReport(results=[result])
        assert report.passed is True
        assert report.warnings == []
        assert report.errors == []

    def test_the_advisory_still_says_what_to_do(self):
        """``__rich__`` renders ``fix_hint`` only when the result does NOT pass,
        so on a passing advisory the guidance must be in the message or it
        reaches --json and nothing else."""
        result = self._run(self._cfg())
        assert "zero_stage: 0" in result.message
        assert "train-distributed" in result.message
        assert result.fix_hint is not None

    def test_only_the_finding_branch_asks_to_be_reported(self):
        """The flag is opt-in per BRANCH, not per check.

        Three of this check's four returns are confirmations -- "not deepspeed",
        "zero_stage=0", "N ranks to partition across". Emitting those is how an
        advisory channel becomes a wall nobody reads: on a real arm 140 of 141
        results are passing ``info`` results, so anything broader than a
        per-branch opt-in buries the finding among its own siblings.
        """
        assert self._run(self._cfg()).always_report is True
        for cfg in (
            self._cfg(strategy="ddp"),
            self._cfg(stage=0),
            self._cfg(num_devices=4),
        ):
            assert self._run(cfg).always_report is False

    def test_the_message_names_the_launch_not_the_allocation(self):
        """``LOCAL_WORLD_SIZE`` is what ``--nproc_per_node`` was given.

        The message used to say ``train-distributed`` overwrites ``num_devices``
        "from the allocation". It does not -- ``pipelines/distributed.py`` reads
        ``LOCAL_WORLD_SIZE``, a fact about the LAUNCH. Conflating the two is
        what let a ``--gpus=4`` allocation run a single rank unremarked (#1274),
        so the correction is load-bearing rather than cosmetic.
        """
        message = self._run(self._cfg()).message
        assert "LOCAL_WORLD_SIZE" in message
        assert "from the allocation" not in message

    def test_the_advisory_survives_log_summary(self, caplog):
        """End to end: the operator on the TRAIN path sees the diagnosis.

        The incident run printed ``Config Health: 141/141 checks passed`` and
        not one character of this message, because ``log_summary`` rendered only
        non-passing results. This pins that it no longer can.
        """
        import logging

        from spectramr.infrastructure.validation.config_health_checker import (
            HealthCheckReport,
        )

        report = HealthCheckReport(results=[self._run(self._cfg())])
        with caplog.at_level(
            logging.INFO,
            logger="spectramr.infrastructure.validation.config_health_checker",
        ):
            report.log_summary()

        assert any("partitions nothing" in r.getMessage() for r in caplog.records)
        # ...and it is still not a finding anything gates on.
        assert report.passed is True
        assert report.warnings == []

    def test_the_check_is_wired_into_run_all_checks(self):
        """A check nobody invokes is an unwired knob (non-negotiable #8). The
        meta-orphan witness also guards this; asserting it here means the paired
        test fails at the same commit rather than in a different suite."""
        import ast
        import inspect
        import textwrap

        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        source = textwrap.dedent(inspect.getsource(ConfigHealthChecker.run_all_checks))
        invoked = {
            node.attr
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Attribute) and node.attr.startswith("check_")
        }
        assert "check_deepspeed_zero_stage_has_ranks_to_shard" in invoked


class TestAPassingAdvisoryReachesTheLog:
    """``info`` must mean "logged without gating", never "unloggable" (#1275).

    ``log_summary`` rendered a result only when it did NOT pass. A check that
    returns ``passed=True`` at ``info`` severity -- the polarity that keeps it
    from gating the audit -- was therefore counted in the denominator and
    silently discarded, while ``spectramr audit`` printed the identical result in
    full (``cli/app.py`` prints every result and ``__rich__`` gives a passing
    one a green icon). Legible on one surface, structurally unreachable on the
    other, and neither surface said so.

    Advisory and invisible are different things. ``always_report`` is what lets
    the code express the first without the second.
    """

    @staticmethod
    def _result(**kwargs):
        from spectramr.infrastructure.validation.config_health_checker import (
            HealthCheckResult,
        )

        base = {
            "passed": True,
            "check_name": "demo",
            "message": "THE-ADVISORY-TEXT",
            "severity": "info",
        }
        base.update(kwargs)
        return HealthCheckResult(**base)

    @staticmethod
    def _report(*results):
        from spectramr.infrastructure.validation.config_health_checker import (
            HealthCheckReport,
        )

        return HealthCheckReport(results=list(results))

    @staticmethod
    def _emit(report, caplog):
        import logging

        with caplog.at_level(
            logging.INFO,
            logger="spectramr.infrastructure.validation.config_health_checker",
        ):
            report.log_summary()
        # getMessage(), not .message: the latter is set by a Formatter, so it
        # exists only if something formatted the record first. That holds when
        # this file runs alone and not always in a full-suite ordering, which is
        # how two sibling tests in test_legacy_adapters.py pass in isolation and
        # AttributeError in a wide run.
        return " | ".join(r.getMessage() for r in caplog.records)

    def test_a_flagged_passing_result_is_emitted(self, caplog):
        report = self._report(self._result(always_report=True))
        assert "THE-ADVISORY-TEXT" in self._emit(report, caplog)

    def test_an_unflagged_passing_result_stays_silent(self, caplog):
        """Anti-noise, and the reason the fix is not ``severity == "info"``.

        140 of the 141 results on the arm that prompted this are passing
        ``info`` results, and 16 of those carry a ``category`` -- nearly all of
        them "not applicable" or "check skipped". Either of those gates would
        have traded one invisible finding for sixteen visible non-findings.
        """
        report = self._report(self._result(category="looks_structured"))
        assert "THE-ADVISORY-TEXT" not in self._emit(report, caplog)

    def test_a_failure_is_still_rendered_at_its_severity(self, caplog):
        """The pre-existing branch is untouched: this adds a case, it does not
        change a polarity."""
        report = self._report(
            self._result(passed=False, severity="error", message="THE-ERROR-TEXT")
        )
        text = self._emit(report, caplog)
        assert "THE-ERROR-TEXT" in text
        assert any(r.levelname == "ERROR" for r in caplog.records)

    def test_reporting_it_moves_no_verdict(self):
        """THE assertion, and the reason this is safe.

        ``passed`` / ``warnings`` / ``errors`` count only NON-passing results,
        so a flagged passing advisory contributes to none of them. Making it
        visible cannot change any surface's exit code, which is what keeps
        ``test_the_advisory_never_gates`` true.
        """
        report = self._report(self._result(always_report=True), self._result(always_report=False))
        assert report.passed is True
        assert report.warnings == []
        assert report.errors == []

    def test_the_flag_reaches_the_json_view(self):
        """``to_dict`` is ``asdict``, so ``--json`` and the ledger see the key.

        Additive and defaulted, so a consumer reading the documented fields is
        unaffected -- but it IS a schema change, and pinning it means a future
        rename fails loudly instead of silently dropping a field the artifact
        already carried.
        """
        assert self._result(always_report=True).to_dict()["always_report"] is True
        assert self._result().to_dict()["always_report"] is False


class TestUnreadModelKwargsHaveOneReporter:
    """No health check reports a named-but-unread constructor parameter.

    ``check_declared_model_kwargs_are_read`` was deleted (rule 17), and the judge behind
    ``model_kwargs_reach_the_constructor`` accepts a named parameter without reading its body.
    The kan arm's ``bottleneck_only`` was the corpus's one double report.
    """

    ARM = "experiments/inprogress/diffusion/experiment_05_kan_diffusion_models_kdm.yaml"
    KEY = "model.model_kwargs.bottleneck_only"

    def test_the_legacy_check_is_gone_from_the_checker_and_its_sequence(self):
        import ast
        import inspect
        import textwrap

        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        assert not hasattr(ConfigHealthChecker, "check_declared_model_kwargs_are_read")
        source = textwrap.dedent(inspect.getsource(ConfigHealthChecker.run_all_checks))
        invoked = {
            node.attr for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Attribute)
        }
        assert "check_declared_model_kwargs_are_read" not in invoked

    def test_the_kan_arm_reports_its_unread_key_in_no_health_check(self):
        """Planted corpus case: the witness accepts the named key and no health check reports it."""
        from spectramr.config.settings import TrainingSettings
        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )
        from spectramr.infrastructure.validation.witness.checks.model_kwargs_fate_checks import (
            model_kwargs_reach_the_constructor,
        )

        cfg = TrainingSettings.from_yaml(self.ARM)
        verdicts = model_kwargs_reach_the_constructor(SimpleNamespace(settings=cfg))
        assert not [v for v in verdicts if not v.passed and self.KEY in v.yaml_keys]
        report = ConfigHealthChecker().run_all_checks(cfg)
        assert not [r for r in report.results if self.KEY in (r.yaml_keys or [])]


class TestDCKnobsInertByMethod:
    @staticmethod
    def _config(model_kwargs=None, with_physics=True, **dc_overrides):
        from types import SimpleNamespace

        from spectramr.config.schemas.physics import DataConsistencyConfig

        # The schema's own defaults: a restated copy kept the noise levels at
        # 0.01 / 0.005 after the schema moved them to 0.0, and then read as declared.
        dc = {field: info.default for field, info in DataConsistencyConfig.model_fields.items()}
        dc.update({"enabled": True, "method": "hard"})
        dc.update(dc_overrides)
        return SimpleNamespace(
            model=SimpleNamespace(model_kwargs=dict(model_kwargs or {})),
            physics=SimpleNamespace(data_consistency=SimpleNamespace(**dc))
            if with_physics
            else None,
        )

    @staticmethod
    def _run(config):
        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        return ConfigHealthChecker().check_dc_knobs_inert_by_method(config)

    # --- planted violations, one per shape --------------------------------
    def test_reports_dc_weight_declared_in_the_physics_block(self) -> None:
        result = self._run(self._config(method="hard", weight=0.5))
        assert "dc_weight" in result.message
        assert "0.5" in result.message
        assert result.yaml_keys == ["physics.data_consistency.dc_weight"]

    def test_reports_dc_weight_declared_in_model_kwargs(self) -> None:
        """Both declaration sites exist in the corpus; a physics-only check is half blind."""
        result = self._run(
            self._config(with_physics=False, model_kwargs={"dc_method": "hard", "dc_weight": 0.5})
        )
        assert "dc_weight" in result.message

    def test_reports_a_noise_level_under_a_method_that_cannot_read_it(self) -> None:
        result = self._run(self._config(method="soft", train_noise_level=0.09))
        assert "train_noise_level" in result.message

    # --- negatives: it must stay silent ----------------------------------
    # ``yaml_keys`` is the discriminator, not a substring of the message: the
    # CLEAN message is "no declared DC knob is inert ...", so asserting on the
    # word "inert" would pass on both branches and prove nothing.
    def test_silent_when_hard_declares_the_default_weight(self) -> None:
        assert not self._run(self._config(method="hard", weight=1.0)).yaml_keys

    def test_silent_when_soft_declares_a_weight(self) -> None:
        """soft READS dc_weight as lambda_init."""
        assert not self._run(self._config(method="soft", weight=0.5)).yaml_keys

    def test_stands_down_for_a_class_whose_fate_reports_it(self) -> None:
        """kspace_cold_diffusion states its readership: its INERT DC fate is the reporter."""
        config = self._config(method="hard", weight=0.5)
        config.model.model_type = "kspace_cold_diffusion"
        result = self._run(config)
        assert result.passed is True and not result.yaml_keys
        assert "model_kwargs_reach_the_constructor" in result.message

    def test_silent_when_dc_is_disabled(self) -> None:
        result = self._run(self._config(enabled=False, method="hard", weight=0.5))
        assert not result.yaml_keys

    def test_clean_and_dirty_messages_actually_differ(self) -> None:
        """Guards the assertion above from becoming vacuous."""
        clean = self._run(self._config(method="hard", weight=1.0))
        dirty = self._run(self._config(method="hard", weight=0.5))
        assert clean.message != dirty.message
        assert not clean.yaml_keys and dirty.yaml_keys

    # --- severity discipline ---------------------------------------------
    def test_is_advisory_while_the_corpus_is_non_zero(self) -> None:
        """A warning exits 2 under the strict wrapper and would take down 54 arms."""
        result = self._run(self._config(method="hard", weight=0.5))
        assert result.passed is True
        assert result.severity == "info"

    def test_fix_hint_says_delete_not_honour(self) -> None:
        """Honouring dc_weight under hard would convert hard DC into soft DC."""
        hint = self._run(self._config(method="hard", weight=0.5)).fix_hint
        assert "Delete the key" in hint
        assert "replaces" in hint


class TestAccelerationPresentIsScopedToReconstructionFamilies:
    """Cohort review 2026-09-02: an undersampling block on a VAE / GAN / calibration
    arm is the inert declaration ``undersampling_block_is_applied`` refuses, so this
    check must not demand one there. One rule for both checks."""

    @staticmethod
    def _arm():
        return SimpleNamespace(
            data=SimpleNamespace(dataset_type="kspace"),
            undersampling=None,
            workflow=None,
        )

    def test_reconstruction_family_still_fails_without_a_block(self, monkeypatch):
        """The planted violation this check has always caught."""
        from spectramr.infrastructure.training import strategy_factory as sf
        from spectramr.infrastructure.training.strategies.reconstruction import (
            ReconstructionTrainingStrategy,
        )

        monkeypatch.setattr(
            sf.TrainingStrategyFactory,
            "get_strategy_class",
            lambda self, c: ReconstructionTrainingStrategy,
        )
        result = ConfigHealthChecker().check_acceleration_present(self._arm())
        assert result.passed is False

    def test_generative_family_passes_without_a_block(self, monkeypatch):
        from spectramr.infrastructure.training import strategy_factory as sf
        from spectramr.infrastructure.training.strategies.vae import VAETrainingStrategy

        monkeypatch.setattr(
            sf.TrainingStrategyFactory, "get_strategy_class", lambda self, c: VAETrainingStrategy
        )
        result = ConfigHealthChecker().check_acceleration_present(self._arm())
        assert result.passed is True and "does not reconstruct" in result.message

    def test_unresolvable_strategy_keeps_the_old_reach(self, monkeypatch):
        from spectramr.infrastructure.training import strategy_factory as sf

        def _boom(self, c):
            raise ValueError("unknown training_mode")

        monkeypatch.setattr(sf.TrainingStrategyFactory, "get_strategy_class", _boom)
        assert ConfigHealthChecker().check_acceleration_present(self._arm()).passed is False


class TestScheduleStepsOnAFullySampledArm:
    """`acceleration_schedule_steps_match` has no schedule to match on a fully
    sampled arm; a base of 1.0 alone is still a ladder to the default max."""

    @staticmethod
    def _cfg(**accel):
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema

        diffusion = SimpleNamespace(timesteps=1000, model_fields_set={"timesteps"})
        return SimpleNamespace(
            undersampling=AccelerationConfigSchema(**accel),
            training=SimpleNamespace(diffusion=diffusion),
        )

    def test_fully_sampled_declaration_is_skipped(self) -> None:
        result = ConfigHealthChecker().check_acceleration_schedule_steps_match_diffusion(
            self._cfg(base_acceleration=1.0, max_acceleration=1.0)
        )
        assert result.passed is True and "no mask schedule" in result.message

    def test_base_one_alone_still_needs_a_matching_schedule(self) -> None:
        """Planted violation: timesteps 1000 against the default 10000 steps."""
        result = ConfigHealthChecker().check_acceleration_schedule_steps_match_diffusion(
            self._cfg(base_acceleration=1.0)
        )
        assert result.passed is False and result.severity == "error"


class TestConcomitantAtClinicalFieldIsAnAdvisory:
    """A passed result with severity "warning" was invisible to the single-arm
    audit and an ERROR(strict) in the bulk run; it is an info that is reported."""

    @staticmethod
    def _cfg(b0: float):
        return SimpleNamespace(
            physics=SimpleNamespace(field_strength=b0, concomitant=SimpleNamespace(enabled=True))
        )

    def test_three_tesla_is_reported_info(self) -> None:
        result = ConfigHealthChecker().check_concomitant_requires_low_field(self._cfg(3.0))
        assert result.passed is True and result.severity == "info"
        assert getattr(result, "always_report", False) is True
        assert "no-op" in result.message

    def test_ulf_is_appropriate(self) -> None:
        result = ConfigHealthChecker().check_concomitant_requires_low_field(self._cfg(0.064))
        assert result.passed is True and result.severity == "info"


class TestConditionOnInputDoublesTheInput:
    """`condition_on_input: true` concatenates the measurement onto the noised
    target, so the model reads twice the loaded width and emits the target width."""

    @staticmethod
    def _cfg(
        in_channels: int, out_channels: int, *, condition: bool, model_type: str = "hdsf_hld_mamba"
    ):
        return SimpleNamespace(
            model=SimpleNamespace(
                model_type=model_type,
                in_channels=in_channels,
                out_channels=out_channels,
                model_kwargs={},
                spatial_dims=2,
                model_fields_set=set(),
            ),
            data=SimpleNamespace(
                dataset_type="nifti_paired",
                coils=SimpleNamespace(processing_mode="rss", num_virtual_coils=None),
                pairing=SimpleNamespace(single_contrast=True, stacked_combine="joint"),
                multi_contrast=SimpleNamespace(enabled=False),
                domain=SimpleNamespace(target_channels=None),
            ),
            training=SimpleNamespace(diffusion=SimpleNamespace(condition_on_input=condition)),
            physics=None,
        )

    def test_two_input_channels_pass_when_the_measurement_is_concatenated(self) -> None:
        results = ConfigHealthChecker().check_domain_alignment(self._cfg(2, 1, condition=True))
        assert _errors(results) == []
        assert any("condition_on_input" in r.message for r in results)

    def test_the_same_widths_fail_without_the_concat(self) -> None:
        """Planted violation: in_channels=2 on a 1-channel loader with no conditioning."""
        results = ConfigHealthChecker().check_domain_alignment(self._cfg(2, 1, condition=False))
        assert [r.check_name for r in _errors(results)] == ["domain_alignment"]

    def test_cold_and_latent_arms_do_not_concatenate(self) -> None:
        """The strategy's gate reads model.model_type, so the predicate does too.

        Tested on the predicate: a ``kspace_cold_diffusion`` arm reaches the
        relaxed input check first (the S-map concat rule), which hides it from
        ``check_domain_alignment``'s verdict.
        """
        predicate = ConfigHealthChecker._conditions_on_input
        assert predicate(self._cfg(2, 1, condition=True)) is True
        assert (
            predicate(self._cfg(2, 1, condition=True, model_type="kspace_cold_diffusion")) is False
        )
        assert (
            predicate(self._cfg(2, 1, condition=True, model_type="latent_gaussian_diffusion"))
            is False
        )
        assert predicate(self._cfg(2, 1, condition=True, model_type="ldm")) is False
        assert predicate(self._cfg(2, 1, condition=False)) is False


class TestNexTargetModeAcceptsThePair:
    """Only ``complex_mean`` is the finding; every other Literal member is coherent.

    The check used to enumerate the ACCEPTABLE modes, which made it a second
    owner of ``data.target_mode``'s vocabulary. When ``r2r`` was added to the
    schema Literal the list was not updated, so an r2r arm fell through to the
    finding branch and was told it "declares data.target_mode: complex_mean
    explicitly" -- a value it does not declare. These tests pin both halves of
    that fix: the whole vocabulary is accepted, and the message names the mode
    it actually read.
    """

    @staticmethod
    def _cfg(mode: str):
        from spectramr.config.schemas.data import DataConfigSchema

        data = DataConfigSchema(
            dataset_type="m4raw",
            target_mode=mode,
            nex_target_exclude_input=(mode == "rep_pair"),
            n2n_pairing="ordered" if mode in ("r2r", "nullspace_r2r") else None,
            pairing={"single_contrast": True},
            # A split mode needs a fixed val reference and uncombined coils (a magnitude
            # combine breaks its decorrelation); the m4raw preset injects `svd`.
            val_target_mode="phase_aligned_mean" if mode in ("r2r", "nullspace_r2r") else None,
            coils={"processing_mode": "none"},
        )
        return SimpleNamespace(data=data)

    def test_rep_pair_is_coherent(self) -> None:
        result = ConfigHealthChecker().check_m4raw_nex_target_mode_declared(self._cfg("rep_pair"))
        assert result.passed is True and "rep_pair" in result.message

    def test_r2r_is_coherent(self) -> None:
        """R2R builds both halves from ONE repetition, so it never averages."""
        result = ConfigHealthChecker().check_m4raw_nex_target_mode_declared(self._cfg("r2r"))
        assert result.passed is True
        assert "r2r" in result.message

    def test_every_declared_mode_but_complex_mean_is_coherent(self) -> None:
        """The schema Literal is the vocabulary; this check owns only one member.

        Reads the members off ``DataConfigSchema`` rather than restating them,
        so a mode added to the Literal joins this test automatically instead of
        silently becoming an unclassified value the check mislabels.
        """
        import typing

        from spectramr.config.schemas.data import DataConfigSchema

        modes = set(typing.get_args(DataConfigSchema.model_fields["target_mode"].annotation))
        assert "complex_mean" in modes and len(modes) >= 4, modes
        for mode in sorted(modes - {"complex_mean"}):
            result = ConfigHealthChecker().check_m4raw_nex_target_mode_declared(self._cfg(mode))
            assert result.passed is True, f"{mode} was reported as a finding"
            assert mode in result.message

    def test_complex_mean_is_still_the_finding(self) -> None:
        """Planted violation."""
        result = ConfigHealthChecker().check_m4raw_nex_target_mode_declared(
            self._cfg("complex_mean")
        )
        assert result.passed is False

    def test_a_coherent_mode_never_carries_the_complex_mean_prose(self) -> None:
        """The r2r symptom, pinned at the surface an owner actually reads.

        SCOPE, measured rather than assumed: replacing the finding branch's
        f-string with the old hardcoded "complex_mean" does NOT turn this red,
        and no test can make it -- once the accept branch admits every mode but
        ``complex_mean``, the finding branch is reachable ONLY with
        ``mode == "complex_mean"``, so the derived name and the constant are
        behaviourally identical. The f-string is kept as insurance against a
        future narrowing of that branch, not because it is observable today.
        What IS observable, and what a stale allowlist breaks, is this: a
        coherent mode passes and its message carries none of the
        complex-averaging prose.
        """
        finding = ConfigHealthChecker().check_m4raw_nex_target_mode_declared(
            self._cfg("complex_mean")
        )
        assert "declares data.target_mode: complex_mean explicitly" in finding.message
        assert "cancels signal" in finding.message

        passing = ConfigHealthChecker().check_m4raw_nex_target_mode_declared(self._cfg("r2r"))
        assert "complex_mean" not in passing.message
        assert "cancels signal" not in passing.message


class TestSliceLevelRecordsQueueShape:
    """``check_slice_level_records_queue_shape`` (#1757): a slice record is a
    depth-1 subject that serves one sample, so the patch depth must be 1 and the
    train queue must draw one sample per record, or be bypassed."""

    @staticmethod
    def _cfg(
        *,
        records: bool = True,
        patch=(256, 256, 1),
        spv: int = 1,
        dataset_type: str = "m4raw",
        train_sampler: dict | None = None,
    ):
        from spectramr.config.schemas.data import DataConfigSchema

        kwargs: dict = {
            "dataset_type": dataset_type,
            "slice_level_records": records,
            "sampling": {"patch_size": patch, "samples_per_volume": spv},
        }
        if train_sampler is not None:
            kwargs["modes"] = {"train": {"sampler": train_sampler}}
        return SimpleNamespace(data=DataConfigSchema(**kwargs))

    @staticmethod
    def _check(cfg):
        return ConfigHealthChecker().check_slice_level_records_queue_shape(cfg)

    def test_depth_one_and_one_sample_per_record_pass(self) -> None:
        result = self._check(self._cfg())
        assert result.passed is True
        assert "once per epoch" in result.message

    def test_a_depth_three_patch_is_refused(self) -> None:
        """Planted violation: the depth-3 arm."""
        result = self._check(self._cfg(patch=(256, 256, 3)))
        assert result.passed is False and result.severity == "error"
        assert "depth 3" in result.message
        assert "data.sampling.patch_size" in result.yaml_keys

    def test_samples_per_volume_above_one_is_refused_via_the_legacy_field(self) -> None:
        """Planted violation, legacy spelling: ``sampling.samples_per_volume``
        is what ``derive_modes_from_legacy`` hands the train queue."""
        result = self._check(self._cfg(spv=4))
        assert result.passed is False and result.severity == "error"
        assert "samples_per_volume=4" in result.message
        assert "data.modes.train.sampler.samples_per_volume" in result.yaml_keys

    def test_samples_per_volume_above_one_is_refused_via_the_mode_block(self) -> None:
        """Planted violation, mode-block spelling."""
        result = self._check(self._cfg(train_sampler={"type": "uniform", "samples_per_volume": 8}))
        assert result.passed is False
        assert "samples_per_volume=8" in result.message

    def test_the_resolved_value_is_the_one_the_build_uses(self) -> None:
        """A declared train block wins over the legacy field, exactly as
        ``TorchIOQueueConfig.from_training_config`` resolves it at build time."""
        result = self._check(
            self._cfg(spv=4, train_sampler={"type": "uniform", "samples_per_volume": 1})
        )
        assert result.passed is True

    def test_the_full_sampler_bypasses_the_queue(self) -> None:
        result = self._check(self._cfg(train_sampler={"type": "full", "samples_per_volume": 4}))
        assert result.passed is True
        assert "bypasses" in result.message

    def test_both_findings_are_reported_together(self) -> None:
        result = self._check(self._cfg(patch=(128, 128, 3), spv=4))
        assert result.passed is False
        assert "depth 3" in result.message and "samples_per_volume=4" in result.message

    def test_a_two_element_patch_is_depth_one(self) -> None:
        assert self._check(self._cfg(patch=(256, 256))).passed is True

    def test_knob_off_is_not_applicable(self) -> None:
        result = self._check(self._cfg(records=False, patch=(256, 256, 3), spv=4))
        assert result.passed is True and "n/a" in result.message

    def test_a_non_m4raw_arm_is_not_applicable(self) -> None:
        result = self._check(self._cfg(records=False, dataset_type="kspace"))
        assert result.passed is True and "n/a" in result.message

    def test_the_check_is_wired_into_run_all_checks(self) -> None:
        import inspect

        src = inspect.getsource(ConfigHealthChecker.run_all_checks)
        assert "self.check_slice_level_records_queue_shape(config)" in src


class TestMultiContrastModelSupport:
    """``data.multi_contrast.enabled`` is checked against BOTH consumers.

    Pattern C emits ``contrast_idx`` on every batch; any model that receives
    the batch and does not declare ``supports_contrast_conditioning=True``
    drops it silently. The check read only ``model.model_type`` until
    2026-09-07, so ``experiment_11_sense_bridge_critic`` -- a contrast-aware
    generator paired with a critic that declares the flag ``False`` -- audited
    clean while doing exactly what the check forbids (#1931). Shape 3 below is
    that arm; it is the reason this class exists.

    Built from the REAL ``TrainingSettings`` rather than a ``SimpleNamespace``:
    ``ModelComponentSchema.name`` defaults to ``""`` (not ``None``) and
    ``ModelConfigSchema`` is ``extra="ignore"``, and both of those are
    properties of the shipped schema that a stub would not reproduce -- shape
    6 tests the first directly.
    """

    _MISSING = object()

    @staticmethod
    def _settings(
        *,
        model_type: str | None = "kspace_cold_diffusion",
        critic: Any = _MISSING,
        enabled: bool = True,
    ) -> Any:
        from spectramr.config.schemas.base import CANONICAL_CONFIG_VERSION
        from spectramr.config.settings import TrainingSettings

        model: dict[str, Any] = {}
        if model_type is not None:
            model["model_type"] = model_type
        if critic is not TestMultiContrastModelSupport._MISSING:
            model["discriminator_component"] = {} if critic is None else {"name": critic}
        return TrainingSettings.settings_from_dict(
            {
                "config_version": CANONICAL_CONFIG_VERSION,
                "model": model,
                "data": {
                    "dataset_type": "m4raw",
                    "multi_contrast": {"enabled": enabled},
                },
                "optimization": {},
                "logging": {},
            }
        )

    @staticmethod
    def _check(settings: Any) -> Any:
        return ConfigHealthChecker().check_multi_contrast_model_support(settings)

    def test_disabled_multi_contrast_skips_even_with_an_unconditioned_critic(self) -> None:
        """The gate is the opt-in flag, so the red set is exactly the arms that
        asked for Pattern C -- not every arm that owns a critic."""
        r = self._check(self._settings(critic="sense_bridge_patchgan", enabled=False))
        assert r.passed and r.severity == "info"
        assert "disabled" in r.message

    def test_missing_model_type_is_rejected(self) -> None:
        """PLANT (shape 1): the pre-existing shape, previously unplanted."""
        r = self._check(self._settings(model_type=None))
        assert not r.passed and r.severity == "error"
        assert "model.model_type" in r.yaml_keys

    def test_unconditioned_generator_is_rejected(self) -> None:
        """PLANT (shape 2): ``unet`` is registered and declares the flag
        ``False`` -- the shape the check has always caught."""
        r = self._check(self._settings(model_type="unet"))
        assert not r.passed and r.severity == "error"
        assert "supports_contrast_conditioning" in r.message
        assert r.yaml_keys == ["data.multi_contrast.enabled", "model.model_type"]

    def test_unconditioned_critic_is_rejected(self) -> None:
        """PLANT (shape 3): THE NEW SHAPE. A contrast-aware generator with an
        unconditioned critic -- ``experiment_11_sense_bridge_critic`` exactly.
        Before 2026-09-07 this returned ``passed=True``."""
        r = self._check(self._settings(critic="sense_bridge_patchgan"))
        assert not r.passed and r.severity == "error"
        assert "sense_bridge_patchgan" in r.message
        assert "model.discriminator_component.name" in r.yaml_keys
        # The generator is fine, so it must NOT be blamed.
        assert "model.model_type" not in r.yaml_keys

    def test_both_consumers_are_reported_in_one_result(self) -> None:
        """PLANT (shape 4): not first-failure-wins. A chain of early returns
        would name the generator only, and the critic would be met on a second
        audit run after the first fix."""
        r = self._check(self._settings(model_type="unet", critic="sense_bridge_patchgan"))
        assert not r.passed
        assert "unet" in r.message and "sense_bridge_patchgan" in r.message
        assert r.yaml_keys == [
            "data.multi_contrast.enabled",
            "model.model_type",
            "model.discriminator_component.name",
        ]

    def test_critic_absent_from_the_registry_is_reported_not_inferred(self) -> None:
        """PLANT (shape 5): a critic name ``MODEL_REGISTRY`` does not carry has
        no capability flag. Passing would infer support from absence
        (non-negotiable 18); deferring would defer to nobody, since
        ``check_model_registry`` reads ``model.model_type`` only. The message
        must NOT claim the critic "does not declare" the flag."""
        from spectramr.models.registry import MODEL_REGISTRY

        assert "unregistered_critic" not in MODEL_REGISTRY
        r = self._check(self._settings(critic="unregistered_critic"))
        assert not r.passed and r.severity == "error"
        assert "cannot be established" in r.message
        assert "does not declare" not in r.message
        assert "model.discriminator_component.name" in r.yaml_keys

    def test_a_registered_critic_without_the_flag_does_not_declare_it(self) -> None:
        """``patch_gan_discriminator`` (6 corpus arms) is registered under its factory
        name but declares no contrast-conditioning flag."""
        r = self._check(self._settings(critic="patch_gan_discriminator"))
        assert not r.passed and r.severity == "error"
        assert "does not declare" in r.message
        assert "cannot be established" not in r.message

    def test_a_declared_component_with_an_empty_name_is_treated_as_absent(self) -> None:
        """PLANT (shape 6): ``ModelComponentSchema.name`` defaults to ``""``,
        so ``discriminator_component: {}`` declares no critic. Testing
        ``is None`` instead of falsiness would send this down the
        absent-from-registry branch and fail an arm that owns no critic."""
        r = self._check(self._settings(critic=None))
        assert r.passed and r.severity == "info"
        assert "no discriminator declared" in r.message

    def test_no_critic_at_all_passes_when_the_generator_is_conditioned(self) -> None:
        r = self._check(self._settings())
        assert r.passed and r.severity == "info"

    def test_a_contrast_aware_critic_passes(self) -> None:
        """The check must be falsifiable in the passing direction too: without
        this case it could reject every critic and stay green. No registered
        discriminator declares the flag today (0 of 14 discriminator names in
        ``MODEL_REGISTRY``, #1931), so the conditioned critic has to be planted. ``populate_model_registry`` is
        additive and idempotent -- a planted entry survives it, and survives
        ``force=True`` -- so the check's internal call cannot erase it."""
        from spectramr.models.init_registry import populate_model_registry
        from spectramr.models.registry import MODEL_REGISTRY

        populate_model_registry()
        entry = dict(MODEL_REGISTRY["sense_bridge_patchgan"])
        # Plant into the NESTED capability -- since #1916 that is the only
        # declaration surface, and a top-level key here would be ignored,
        # making this plant vacuous (it would assert on an unaware critic).
        entry["capabilities"] = replace(entry["capabilities"], supports_contrast_conditioning=True)
        name = "_test_contrast_aware_critic"
        MODEL_REGISTRY[name] = entry
        try:
            r = self._check(self._settings(critic=name))
        finally:
            MODEL_REGISTRY.pop(name, None)
        assert r.passed and r.severity == "info", r.message
        assert name in r.message

    def test_the_check_runs_inside_the_real_ladder(self) -> None:
        """Wired behaviourally rather than by pinning source text: a
        ``getsource`` substring is satisfiable by a comment, so it cannot tell
        a called check from a mentioned one."""
        report = ConfigHealthChecker().run_all_checks(
            self._settings(critic="sense_bridge_patchgan")
        )
        named = [r for r in report.results if r.check_name == "multi_contrast_model_support"]
        assert named, "check did not run inside run_all_checks"
        assert not named[0].passed

    @staticmethod
    def _plant_critic(name: str, *, contrast_aware: bool) -> None:
        """Copy a real discriminator entry under ``name``.

        The copy is shallow, so it keeps the original ``role`` -- the key
        ``_contrast_aware_critics`` now counts on (#1916 replaced its
        ``IDiscriminator``/module-path union with the declared role). A plant
        the census cannot tell from a genuine registration.
        """
        from spectramr.models.init_registry import populate_model_registry
        from spectramr.models.registry import MODEL_REGISTRY

        populate_model_registry()
        entry = dict(MODEL_REGISTRY["sense_bridge_patchgan"])
        entry["capabilities"] = replace(
            entry["capabilities"], supports_contrast_conditioning=contrast_aware
        )
        MODEL_REGISTRY[name] = entry

    def test_the_hint_names_a_contrast_aware_critic_when_one_exists(self) -> None:
        """PLANT (shape 7): the hint's advice must track the registry.

        With a conditioned critic registered, telling the user "there is no
        drop-in replacement" is false -- and a hard-coded sentence cannot know.
        """
        from spectramr.models.registry import MODEL_REGISTRY

        name = "_test_hint_aware_critic"
        self._plant_critic(name, contrast_aware=True)
        try:
            r = self._check(self._settings(critic="sense_bridge_patchgan"))
        finally:
            MODEL_REGISTRY.pop(name, None)
        assert not r.passed
        assert name in r.fix_hint, r.fix_hint
        assert "no registered discriminator declares" not in r.fix_hint

    def test_the_denominator_is_counted_not_quoted(self) -> None:
        """PLANT (shape 8): registering one more critic must move the count.

        This is the assertion a constant cannot satisfy. The published number
        was ``0 of 21`` while no registry held 21 -- it matched neither
        ``MODEL_REGISTRY`` (14 discriminator names) nor ``ModelFactory``'s
        separate registry (13). Pinning the *literal* would have re-frozen the
        same defect, so pin the *delta* instead.

        The test owns its own baseline. The ``(0 of N)`` sentence only renders
        while **no** critic declares the flag; half 2 of #1931 registers one,
        at which point the hint takes the ``available: [...]`` branch. Left
        alone this test would then fail saying the census did not run -- false,
        and misleading to whoever lands half 2 -- so it clears the flag on any
        aware critic first and restores it in ``finally``.
        """
        import re

        from spectramr.infrastructure.validation.config_health.multi_contrast import (
            _contrast_aware_critics,
        )
        from spectramr.models.init_registry import populate_model_registry
        from spectramr.models.registry import MODEL_REGISTRY

        def denominator(text: str | None) -> int:
            assert text, "check produced no fix_hint at all (did the critic leg run?)"
            m = re.search(r"\(0 of (\d+) discriminator names\)", text)
            assert m, f"hint did not report a census: {text}"
            return int(m.group(1))

        populate_model_registry()
        census = _contrast_aware_critics(MODEL_REGISTRY)
        saved = {n: MODEL_REGISTRY[n] for n in census[0]}
        for n, entry in saved.items():
            MODEL_REGISTRY[n] = {
                **entry,
                "capabilities": replace(
                    entry["capabilities"], supports_contrast_conditioning=False
                ),
            }

        name = "_test_extra_unconditioned_critic"
        try:
            before = denominator(
                self._check(self._settings(critic="sense_bridge_patchgan")).fix_hint
            )
            self._plant_critic(name, contrast_aware=False)
            after = denominator(
                self._check(self._settings(critic="sense_bridge_patchgan")).fix_hint
            )
        finally:
            MODEL_REGISTRY.pop(name, None)
            MODEL_REGISTRY.update(saved)
        assert after == before + 1, f"{before} -> {after}: the count is not being recomputed"

    @staticmethod
    def _cycle_bloch(cycle_bloch: dict[str, Any]) -> Any:
        from spectramr.config.schemas.base import CANONICAL_CONFIG_VERSION
        from spectramr.config.settings import TrainingSettings

        return TrainingSettings.settings_from_dict(
            {
                "config_version": CANONICAL_CONFIG_VERSION,
                "model": {"model_type": "unet"},
                "data": {
                    "dataset_type": "nifti_paired",
                    "multi_contrast": {"enabled": True, "contrast_map": {"T2w": 0}},
                },
                "training": {
                    "training_mode": "cycle_bloch",
                    "strategy_class": "spectramr.infrastructure.training.strategies."
                    "cycle_bloch_strategy.CycleBlochStrategy",
                    "cycle_bloch": cycle_bloch,
                },
                "optimization": {},
                "logging": {},
            }
        )

    def test_a_strategy_that_renders_per_contrast_is_the_consumer(self) -> None:
        """The CycleBloch sequence table reads contrast_idx in its physics; the
        unconditioned generator never receives it, so nothing is dropped."""
        r = self._check(
            self._cycle_bloch(
                {
                    "backward_model": "ulf_forward",
                    "tissue_field_tesla": 3.0,
                    "sequences": {"T2w": {"tr_ms": 2000.0, "te_ms": 194.8, "flip_deg": 90.0}},
                }
            )
        )
        assert r.passed and "CycleBlochStrategy" in r.message

    def test_the_same_strategy_without_a_table_is_still_rejected(self) -> None:
        """PLANT: the exemption is the declared table, not the strategy class."""
        r = self._check(
            self._cycle_bloch(
                {
                    "backward_model": "ulf_forward",
                    "tissue_field_tesla": 3.0,
                    "ulf_tr_ms": 2000.0,
                    "ulf_te_ms": 194.8,
                    "ulf_flip_deg": 90.0,
                }
            )
        )
        assert not r.passed and r.severity == "error"


class TestNoAllZeroReconstructionWeightWarning:
    """``check_loss_weights`` was deleted in #1927. It warned "All major
    reconstruction weights (L1, L2, Perceptual, SSIM) are 0.0!" by reading only
    the legacy ``losses.reconstruction.lambda_*`` surface.

    Two measurements condemned it:

    * **It fired on 0 of 660 corpus arms.** ``lambda_l1`` and
      ``lambda_perceptual`` both default to ``10.0``, so the all-zero condition
      needs an author to write every lambda to zero by hand, and none does.
    * **When it did fire, it was wrong.** Declaring the objective through
      ``losses.image_losses`` while writing every legacy reconstruction lambda
      to ``0.0`` is a legal config with a real objective — and it is exactly
      the shape the check calls "no objective". Severity was ``warning`` and
      ``audit`` is ``--strict`` by default (non-negotiable 4), so such an arm
      would have failed its own pre-flight.

    Note what the second bullet does **not** claim. A completed domain-list
    migration does not produce that shape:
    ``scripts/migrations/migrate_loss_lambdas_to_domain_lists.py`` **removes**
    the legacy line rather than zeroing it (``lambda_perceptual`` is the one
    unconditional ``DENY`` entry it keeps as written), and a removed key
    resolves to the schema default ``10.0``. Measured on the corpus: all 60
    migrated ``kspace_filling`` arms carry ``lambda_l1`` **absent**, so a
    migrated arm cannot satisfy the all-zero condition at all. The check was
    *silent* on the 506 domain-only arms, not wrong about them; reaching the
    wrong state takes a hand-written all-zero legacy surface, which is what
    the first test below builds.

    So the check's only two states were *silent* and *wrong*. The
    "does this arm have an objective at all?" invariant is real but has no
    owner in the config layer, which cannot see what a strategy computes
    inline; it is tracked against the ``inline_losses`` declaration work
    (#1918).

    The first test pins the emitted behaviour and stays meaningful whatever
    mechanism a future author reaches for; the second is the tombstone.
    """

    @staticmethod
    def _arm_with_objective_and_zeroed_legacy_lambdas() -> Any:
        """An arm whose objective is declared ONLY through ``image_losses``,
        with every legacy reconstruction lambda hand-written to ``0.0``.

        This is *not* what the domain-list migration emits — that script
        deletes the legacy lines, and a deleted key defaults back to ``10.0``.
        It is the hand-written shape that made the deleted check fire.
        """
        import pathlib
        import tempfile

        import yaml

        from spectramr.config.settings import TrainingSettings

        src = require_repo_file(
            "experiments/inprogress/kspace_filling/experiment_11_sense_bridge_critic.yaml"
        )
        raw = yaml.safe_load(src.read_text())
        losses = raw.setdefault("losses", {})
        losses["image_losses"] = [{"name": "l1", "weight": 1.0}]
        recon = losses.setdefault("reconstruction", {})
        # Every lambda the deleted check read, including its k-space escape hatch.
        for field in (
            "lambda_l1",
            "lambda_l2",
            "lambda_perceptual",
            "lambda_ssim",
            "lambda_complex_l1",
            "lambda_complex_mse",
            "lambda_sobolev_kspace",
            "lambda_log_spectral",
            "lambda_sense_adjoint_l1",
            "lambda_spectral_kspace",
            "lambda_frequency_domain_consistency",
        ):
            recon[field] = 0.0
        tmp = pathlib.Path(tempfile.mkdtemp()) / "arm.yaml"
        tmp.write_text(yaml.safe_dump(raw))
        settings = TrainingSettings.from_yaml(str(tmp))
        # The plant must survive the load: a resolved config is not a read
        # config, and a silently-defaulted lambda would make this vacuous.
        assert settings.losses.reconstruction.lambda_l1 == 0.0
        assert settings.losses.reconstruction.lambda_perceptual == 0.0
        assert [c.name for c in settings.losses.image_losses] == ["l1"]
        return settings

    def test_zeroed_legacy_surface_with_a_domain_objective_is_not_warned(self) -> None:
        settings = self._arm_with_objective_and_zeroed_legacy_lambdas()
        report = ConfigHealthChecker().run_all_checks(settings)
        offenders = [
            r
            for r in report.results
            if not r.passed and "major reconstruction weights" in (r.message or "")
        ]
        assert not offenders, (
            "an arm declaring losses.image_losses=[l1] with the legacy "
            "reconstruction lambdas zeroed HAS an objective; warning about it "
            f"fails the arm's own --strict audit (NN4). Got: "
            f"{[(r.check_name, r.severity, r.message) for r in offenders]}"
        )

    def test_the_deleted_check_is_not_resurrected(self) -> None:
        assert not hasattr(ConfigHealthChecker, "check_loss_weights"), (
            "check_loss_weights is back. It cannot answer 'does this arm have "
            "an objective' from config alone — 25 of 34 empty-weight-table arms "
            "declare inline_losses=frozenset() and 9 leave it None (undeclared), "
            "so a config-layer re-base false-positives on all 34. The invariant "
            "belongs with the strategy-side declaration work (#1918)."
        )


# ---------------------------------------------------------------------------
# reveal_attribution's preconditions live in three different top-level blocks.
#
# The schema validator sees only inside `validation.sampling`, so it catches the
# sampler requirement and nothing else. Reverse mode is in `model`, the mask
# family in `undersampling`, the domain in `model` again -- and this layer is
# the one that may read all of them at once. Without it the arm audits clean,
# trains, and raises at its FIRST validation; and because every failure here is
# architecture-determined rather than data-dependent, EVERY batch raises,
# `val_count` reaches 0, and the F36 guard escalates it to a run-level error.
# ---------------------------------------------------------------------------


class TestRevealAttributionPreconditions:
    @staticmethod
    def _cfg(
        *,
        reveal: bool = True,
        mode: str | None = "replace_freeze_dc",
        accel_type: str = "density_nested",
        direction: str | None = "phase",
        target_domain: str = "kspace",
    ) -> Any:
        kwargs: dict[str, Any] = {}
        if mode is not None:
            kwargs["reverse_sampling_mode"] = mode
        # `model_type` and `data.dataset_type` are what `infer_output_domain`
        # reads; a stub without them resolves to image and fires the domain
        # branch on every case, which is how this helper first hid its own bug.
        return SimpleNamespace(
            validation=SimpleNamespace(sampling=SimpleNamespace(reveal_attribution=reveal)),
            model=SimpleNamespace(
                model_kwargs=kwargs,
                model_type="kspace_cold_diffusion",
                input_type="kspace",
                target_domain=target_domain,
            ),
            data=SimpleNamespace(dataset_type="kspace"),
            undersampling=SimpleNamespace(
                acceleration_type=accel_type, mask_direction=direction
            ),
        )

    def _run(self, cfg):
        return ConfigHealthChecker().check_reveal_attribution_preconditions(cfg)

    def test_off_is_not_this_check_s_business(self):
        assert self._run(self._cfg(reveal=False)).passed

    def test_a_well_formed_arm_passes(self):
        assert self._run(self._cfg()).passed

    def test_additive_is_refused(self):
        """It rewrites the whole plane every step, so no step wrote a given bin."""
        result = self._run(self._cfg(mode="additive"))
        assert not result.passed
        assert "reverse_sampling_mode" in result.message

    def test_an_omitted_mode_is_refused_because_the_default_is_additive(self):
        """The trap: an arm that says nothing gets the mode that cannot partition."""
        result = self._run(self._cfg(mode=None))
        assert not result.passed
        assert "constructor default" in result.message

    @pytest.mark.parametrize(
        "family", ["poisson_disk", "variable_density_2d_gaussian", "radial", "spiral"]
    )
    def test_a_point_pattern_or_trajectory_is_refused(self, family):
        result = self._run(self._cfg(accel_type=family))
        assert not result.passed
        assert "band of lines" in result.message

    def test_a_direction_dependent_family_needs_its_direction(self):
        """`density_nested` is line-structured only once mask_direction is set."""
        assert self._run(self._cfg(direction=None)).passed is False
        assert self._run(self._cfg(direction="phase")).passed is True

    def test_an_image_domain_arm_is_refused(self):
        """The band selector is a k-space line mask; on an image-domain arm it
        would select image PIXELS and return a plausible number."""
        result = self._run(self._cfg(target_domain="image"))
        assert not result.passed
        assert "image space" in result.message

    def test_every_problem_is_reported_not_just_the_first(self):
        """An arm with three wrong declarations should learn all three at once."""
        result = self._run(self._cfg(mode="additive", accel_type="poisson_disk"))
        assert not result.passed
        assert "reverse_sampling_mode" in result.message
        assert "band of lines" in result.message

    def test_the_check_is_registered_in_run_all_checks(self):
        """A check nobody calls is the non-negotiable-16 facade."""
        import inspect

        src = inspect.getsource(ConfigHealthChecker.run_all_checks)
        assert "check_reveal_attribution_preconditions" in src


def _cold_arm(**model_kwargs):
    return SimpleNamespace(
        model=SimpleNamespace(model_type="kspace_cold_diffusion", model_kwargs=model_kwargs)
    )


@pytest.mark.parametrize(
    "model_kwargs",
    [
        {"reverse_sampling_mode": "bogus"},
        {"reverse_sampling_mode": "replace_freeze_dc", "reverse_refine_alpha": 0.5},
        {"reverse_sampling_mode": "reveal_refine_dc"},
        {"reverse_sampling_mode": "reveal_refine_dc", "reverse_refine_alpha": 1.5},
        {"reverse_sampling_mode": "additive_normalized", "reverse_integrity_check": "warn"},
        {"reverse_integrity_check": True},
        {"reverse_sampling_mode": "support_ordered_dc"},
        {"reverse_sampling_mode": "support_ordered_dc", "reverse_support_radius": 0},
        {"reverse_sampling_mode": "replace_freeze_dc", "reverse_support_radius": 2},
        {"reverse_sampling_mode": "replace_freeze_dc", "reverse_decay_envelope": "global"},
        {"reverse_sampling_mode": "replace_freeze_dc", "reverse_projection": "grappa"},
        {"reverse_sampling_mode": "additive", "reverse_projection": "spirit"},
        {"reverse_sampling_mode": "replace_freeze", "reverse_decay_envelope": "per_sample"},
        {
            "reverse_sampling_mode": "replace_freeze_dc",
            "reverse_dc_trust": "fitted_decay",
            "reverse_decay_envelope": "per_sample",
        },
        {
            "reverse_sampling_mode": "replace_freeze_dc",
            "dc_method": "noise_adaptive",
            "reverse_dc_trust": "fitted_decay",
        },
        {"timestep_embedding_scale": "horizon_bnd"},
        {"timestep_embedding_scale": ""},
        {"reverse_sampling_mode": "additive", "reverse_clip_ratio": 1.3},
        {"reverse_clip_ratio": 1.3},
        {"reverse_sampling_mode": "replace_freeze", "dc_method": "soft"},
    ],
)
def test_reverse_sampling_declaration_refuses_planted_shapes(model_kwargs):
    """Each shape the generator refuses at build is refused at load too."""
    result = ConfigHealthChecker().check_reverse_sampling_declaration(_cold_arm(**model_kwargs))
    assert not result.passed and result.severity == "error"


@pytest.mark.parametrize(
    "model_kwargs",
    [
        {"reverse_sampling_mode": "replace_freeze_dc"},
        {"reverse_sampling_mode": "reveal_refine_dc", "reverse_refine_alpha": 0.5},
        {"reverse_sampling_mode": "additive_normalized", "reverse_integrity_check": "raise"},
        {"reverse_integrity_check": "off"},
        {},
        {"reverse_sampling_mode": "support_ordered_dc", "reverse_support_radius": 3},
        {"reverse_sampling_mode": "replace_freeze_dc", "reverse_projection": "joint_tv"},
        {
            "reverse_sampling_mode": "additive_normalized",
            "dc_method": "noise_adaptive",
            "reverse_decay_envelope": "batch_pooled",
            "reverse_dc_trust": "fitted_decay",
        },
        {"timestep_embedding_scale": "unit_interval"},
        {"timestep_embedding_scale": "integer"},
        {"timestep_embedding_scale": "horizon_band"},
        {"reverse_clip_ratio": 1.3, "reverse_integrity_check": "raise"},
    ],
)
def test_reverse_sampling_declaration_accepts_legal_pairs(model_kwargs):
    assert ConfigHealthChecker().check_reverse_sampling_declaration(_cold_arm(**model_kwargs)).passed


@pytest.mark.parametrize(("method", "passed"), [("noise_adaptive", True), ("hard", False)])
def test_reverse_sampling_declaration_judges_the_physics_dc_method(method, passed):
    """The generator's dc_method is physics.data_consistency.method, with no model copy."""
    config = _cold_arm(
        reverse_sampling_mode="additive_normalized",
        reverse_decay_envelope="batch_pooled",
        reverse_dc_trust="fitted_decay",
    )
    config.physics = SimpleNamespace(data_consistency=SimpleNamespace(enabled=True, method=method))
    assert ConfigHealthChecker().check_reverse_sampling_declaration(config).passed is passed


def test_reverse_sampling_declaration_ignores_other_models():
    config = SimpleNamespace(
        model=SimpleNamespace(model_type="unet", model_kwargs={"reverse_sampling_mode": "bogus"})
    )
    assert ConfigHealthChecker().check_reverse_sampling_declaration(config).passed


class TestALossThatAppliesTheForwardOperatorIsBridged:
    """SSDU scores ``F S x_hat`` from an IMAGE prediction, so an image-output arm
    lists it under ``kspace_losses`` with nothing in front. The check used to need
    a ``pre_loss_pred`` adapter declaration that no strategy ever applied (#1777)."""

    @staticmethod
    def _losses(name: str):
        from spectramr.config.schemas.loss import LossConfigSchema

        return SimpleNamespace(
            losses=LossConfigSchema(
                kspace_losses=[{"name": name, "weight": 1.0}],
                policy={"output_domain": "image"},
            ),
            training=SimpleNamespace(),
            adapters=None,
        )

    def test_the_ssdu_losses_declare_it(self) -> None:
        from spectramr.infrastructure.validation.config_health.loss_domain import (
            _applies_forward_operator,
        )

        assert _applies_forward_operator("ssdu")
        assert _applies_forward_operator("multi_mask_ssdu")
        assert not _applies_forward_operator("masked_kspace_l2")
        assert not _applies_forward_operator("not_a_registered_loss")

    def test_ssdu_on_an_image_output_arm_passes(self) -> None:
        checker = ConfigHealthChecker.__new__(ConfigHealthChecker)
        results = checker.check_loss_domain_consistency(self._losses("ssdu"))
        assert all(r.passed for r in results), [r.message for r in results]

    def test_a_kspace_loss_that_does_not_is_still_an_error(self) -> None:
        """The planted violation: an undeclared k-space loss on image output."""
        checker = ConfigHealthChecker.__new__(ConfigHealthChecker)
        results = checker.check_loss_domain_consistency(self._losses("masked_kspace_l2"))
        assert any(not r.passed and r.severity == "error" for r in results)


class TestAStrategyThatFftsTheImagePredictionIsBridged:
    """The VF strategy fft2c's an image prediction before each ``kspace_losses`` entry.

    exp_vf_34 declares ``weighted_kspace_l1`` on an image-output arm; LossBuilder has no
    bridge for that, but ``ConcreteVirtualFiducialStrategy._apply_domain_losses`` is one.
    """

    @staticmethod
    def _run(monkeypatch, strategy_cls, target_domain):
        from spectramr.config.schemas.loss import LossConfigSchema

        monkeypatch.setattr(
            ConfigHealthChecker, "_resolve_strategy_class", staticmethod(lambda _c: strategy_cls)
        )
        config = SimpleNamespace(
            losses=LossConfigSchema(
                kspace_losses=[{"name": "weighted_kspace_l1", "weight": 0.5}],
                policy={"output_domain": "image"},
            ),
            model=SimpleNamespace(target_domain=target_domain),
            training=SimpleNamespace(),
            adapters=None,
        )
        checker = ConfigHealthChecker.__new__(ConfigHealthChecker)
        return checker.check_loss_domain_consistency(config)

    def test_the_vf_strategy_declares_the_bridge(self) -> None:
        from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
            ConcreteVirtualFiducialStrategy,
        )

        assert ConcreteVirtualFiducialStrategy.fft_bridges_kspace_losses is True

    def test_an_image_output_vf_arm_passes(self, monkeypatch) -> None:
        bridging = type("Bridging", (), {"fft_bridges_kspace_losses": True})
        results = self._run(monkeypatch, bridging, "image")
        assert all(r.passed for r in results), [r.message for r in results]

    def test_a_strategy_without_the_bridge_is_still_an_error(self, monkeypatch) -> None:
        """PLANTED: the same arm under a strategy that hands the loss the image."""
        results = self._run(monkeypatch, type("Plain", (), {}), "image")
        assert any(not r.passed and r.severity == "error" for r in results)

    def test_a_kspace_output_model_is_still_an_error(self, monkeypatch) -> None:
        """PLANTED: fft2c of a k-space prediction is not a bridge."""
        bridging = type("Bridging", (), {"fft_bridges_kspace_losses": True})
        results = self._run(monkeypatch, bridging, "kspace")
        assert any(not r.passed and r.severity == "error" for r in results)


class TestMaskDirectionAxisDeclared:
    """``mask_direction: phase`` needs ``data.acquisition`` at audit, not hours in (#2160)."""

    @staticmethod
    def _check(direction, axis, base=4.0, trajectory="cartesian", twin=False):
        acquisition = None if axis is None else SimpleNamespace(phase_encode_axis=axis)
        digital_twin = SimpleNamespace(apply_as_transform=twin)
        config = SimpleNamespace(
            undersampling=SimpleNamespace(mask_direction=direction, base_acceleration=base),
            data=SimpleNamespace(acquisition=acquisition, trajectory=trajectory),
            physics=SimpleNamespace(digital_twin=digital_twin),
        )
        return ConfigHealthChecker.__new__(ConfigHealthChecker).check_mask_direction_axis_declared(
            config
        )

    @pytest.mark.parametrize("direction", ["phase", "readout"])
    def test_an_undeclared_axis_is_an_error(self, direction) -> None:
        """PLANTED: every M4Raw/fastMRI line-mask arm before #2160."""
        result = self._check(direction, None)
        assert not result.passed and result.severity == "error"
        assert "measure_phase_encode_axis" in result.message

    @pytest.mark.parametrize(
        ("direction", "axis", "line"), [("phase", -1, "'x'"), ("phase", -2, "'y'"), ("x", None, "'x'")]
    )
    def test_a_resolvable_direction_passes_and_names_the_axis(self, direction, axis, line) -> None:
        result = self._check(direction, axis)
        assert result.passed and f"line_axis={line}" in result.message

    def test_an_unset_direction_on_a_cartesian_line_mask_is_an_error(self) -> None:
        """PLANTED: a Cartesian line mask at R>1 with no mask_direction (the M4Raw readout bug)."""
        result = self._check(None, -1)
        assert not result.passed and result.severity == "error"
        assert result.yaml_keys == ["undersampling.mask_direction"]

    def test_an_unset_direction_at_r1_passes(self) -> None:
        assert self._check(None, None, base=1.0).passed

    def test_an_unset_direction_on_a_radial_arm_passes(self) -> None:
        assert self._check(None, None, trajectory="radial").passed

    def test_an_unset_direction_on_a_digital_twin_arm_passes(self) -> None:
        assert self._check(None, None, twin=True).passed

    def test_it_runs_in_the_full_report(self) -> None:
        import inspect

        assert "check_mask_direction_axis_declared(config)" in inspect.getsource(
            ConfigHealthChecker.run_all_checks
        )


class TestMaskDirectionIsRead:
    """``mask_direction`` on a bin-wise family at base 1 reaches no reader (#1082)."""

    @staticmethod
    def _check(family, base, direction="phase", model_type="kspace_cold_diffusion"):
        accel = {
            "acceleration_type": family,
            "base_acceleration": base,
            "max_acceleration": 8.0,
            "center_fraction": 0.08,
        }
        if direction is not None:
            accel["mask_direction"] = direction
        doc = {
            "model": {"model_type": model_type},
            "undersampling": accel,
            "training": {"diffusion": {"timesteps": 4}},
        }
        return ConfigHealthChecker.__new__(ConfigHealthChecker).check_mask_direction_is_read(
            TestMaskDirectionIsRead._Settings(doc, accel)
        )

    class _Settings(SimpleNamespace):
        """The settings surface the check reads: a real acceleration block, so the twin
        sees what was declared, and ``model_copy`` as on the frozen settings."""

        def __init__(self, doc: dict, accel: Any) -> None:
            from spectramr.config.schemas.acceleration import AccelerationConfigSchema

            super().__init__(
                undersampling=accel if not isinstance(accel, dict) else AccelerationConfigSchema(**accel),
                model=SimpleNamespace(model_kwargs={}),
                data=DataConfigStub(acquisition=None),
                model_dump=lambda mode=None: doc,
            )

        def model_copy(self, update: dict) -> Any:
            return type(self)(self.model_dump(), update.get("undersampling", self.undersampling))

    def test_the_twin_reads_the_run_settings_without_the_direction(self, monkeypatch) -> None:
        """The twin is built from the run's settings (declared record), direction removed."""
        from spectramr.infrastructure.validation.witness.checks import (
            schedule_certification_common as common,
        )

        seen: list[Any] = []
        monkeypatch.setattr(
            common, "build_process_from_config", lambda doc, settings=None: seen.append(settings)
        )
        assert self._check("random", 1.0).passed
        (settings,) = seen
        assert settings is not None and settings.undersampling.mask_direction is None
        assert "mask_direction" in settings.undersampling.model_fields_set

    @pytest.mark.parametrize("family", ["random", "radial", "variable_density"])
    def test_a_binwise_family_at_base_one_is_an_error(self, family) -> None:
        """PLANTED: the kspace_filling random/radial/variable_density arms before #1082."""
        result = self._check(family, 1.0)
        assert not result.passed and result.severity == "error"
        assert "read by nothing" in result.message

    def test_the_loader_reads_it_above_base_one(self) -> None:
        assert self._check("random", 2.0).passed

    @pytest.mark.parametrize("family", ["density_nested", "equispaced"])
    def test_a_line_family_reads_it(self, family) -> None:
        assert self._check(family, 1.0).passed

    def test_the_verdict_does_not_need_the_phase_encode_axis(self) -> None:
        """The process is built with the direction removed, so an undeclared axis
        (the other check's error) cannot hide or fake this one."""
        assert not self._check("random", 1.0, direction="phase").passed
        assert self._check("density_nested", 1.0, direction="readout").passed

    def test_unset_and_non_diffusion_arms_pass(self) -> None:
        assert self._check("random", 1.0, direction=None).passed
        assert self._check("random", 1.0, model_type="unet").passed

    def test_it_runs_in_the_full_report(self) -> None:
        import inspect

        assert "check_mask_direction_is_read(config)" in inspect.getsource(
            ConfigHealthChecker.run_all_checks
        )


class TestDistributionHeadIsNotAChannelMismatch:
    """A ``[mean, logvar]`` head is exempt only when its STRATEGY declares it (planted both ways)."""

    _HET = (
        "spectramr.infrastructure.training.strategies.heteroscedastic_gan_strategy."
        "HeteroscedasticGANStrategy"
    )
    _GAN = "spectramr.infrastructure.training.strategies.gan.GANTrainingStrategy"

    def _config(self, strategy_class: str) -> Any:
        config = _make_config(
            dataset_type="nifti_paired",
            in_channels=1,
            out_channels=2,
            model_type="swinir",
            strategy_class=strategy_class,
        )
        config.metrics = SimpleNamespace(compute_fid=True)
        return config

    def test_a_plain_gan_with_two_output_channels_still_fails_both_checks(self) -> None:
        checker = ConfigHealthChecker()
        config = self._config(self._GAN)
        assert any("out_channels=2 MISMATCHES" in r.message for r in _errors(checker.check_domain_alignment(config)))
        assert _errors(checker.check_metric_channel_compatibility(config))

    def test_a_declared_distribution_head_passes_both(self) -> None:
        checker = ConfigHealthChecker()
        config = self._config(self._HET)
        assert not any("out_channels" in r.message for r in _errors(checker.check_domain_alignment(config)))
        assert _errors(checker.check_metric_channel_compatibility(config)) == []


class TestLevyDenoiserWidensTheInput:
    """`training.levy_denoising` feeds [y, x_t, log sigma_t]: loaded + out + 1 channels."""

    @staticmethod
    def _cfg(in_channels: int, *, levy: bool):
        from spectramr.config.schemas.training.levy_denoising import (
            LevyDenoisingTrainingConfigSchema,
        )

        return SimpleNamespace(
            model=SimpleNamespace(
                model_type="hermitian_fno", in_channels=in_channels, out_channels=1, model_kwargs={},
                spatial_dims=2, model_fields_set=set(),
            ),
            data=SimpleNamespace(
                dataset_type="nifti_paired",
                coils=SimpleNamespace(processing_mode="rss", num_virtual_coils=None),
                pairing=SimpleNamespace(single_contrast=True, stacked_combine="joint"),
                multi_contrast=SimpleNamespace(enabled=False),
                domain=SimpleNamespace(target_channels=None),
            ),
            training=SimpleNamespace(
                diffusion=None,
                levy_denoising=LevyDenoisingTrainingConfigSchema(alpha=1.7) if levy else None,
            ),
            physics=None,
        )

    def test_three_input_channels_pass_with_the_denoiser(self) -> None:
        results = ConfigHealthChecker().check_domain_alignment(self._cfg(3, levy=True))
        assert _errors(results) == []
        assert any("levy_denoising" in r.message for r in results)

    def test_one_input_channel_fails_with_the_denoiser(self) -> None:
        """Planted violation: the loader width alone, with the denoiser declared."""
        results = ConfigHealthChecker().check_domain_alignment(self._cfg(1, levy=True))
        assert [r.check_name for r in _errors(results)] == ["domain_alignment"]

    def test_three_input_channels_fail_without_the_denoiser(self) -> None:
        """Planted violation: the widened input with no block that widens it."""
        results = ConfigHealthChecker().check_domain_alignment(self._cfg(3, levy=False))
        assert [r.check_name for r in _errors(results)] == ["domain_alignment"]


def test_svd_channel_table_carves_out_m4raw():
    """The m4raw route applies no SVD, so the table must not expect 2 * num_virtual_coils (#392)."""
    from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

    expected, _ = ConfigHealthChecker._derive_expected_channels("svd", "m4raw", 2, 5)
    assert expected is None
    expected, _ = ConfigHealthChecker._derive_expected_channels("svd", "kspace", 2, 4)
    assert expected == 4


class TestCoordinateInputStrategy:
    """A strategy that feeds its network k-space coordinates is outside coil-channel alignment."""

    @staticmethod
    def _run(monkeypatch, strategy_cls) -> list[HealthCheckResult]:
        monkeypatch.setattr(
            ConfigHealthChecker, "_resolve_strategy_class", staticmethod(lambda _c: strategy_cls)
        )
        config = _make_config(
            coil_processing_mode="rss_image", in_channels=2, out_channels=8, model_type="siren"
        )
        return ConfigHealthChecker().check_domain_alignment(config)

    def test_the_kspace_inr_strategy_declares_coordinate_input(self) -> None:
        from spectramr.infrastructure.training.strategies.kspace_inr_strategy import (
            KSpaceINRStrategy,
        )

        assert KSpaceINRStrategy.model_input_is_coordinates is True

    def test_a_coordinate_strategy_passes(self, monkeypatch) -> None:
        coords = type("Coords", (), {"model_input_is_coordinates": True})
        results = self._run(monkeypatch, coords)
        assert _errors(results) == [], [r.message for r in results]

    def test_the_same_channels_under_an_image_strategy_are_an_error(self, monkeypatch) -> None:
        """PLANTED: a 2-in/8-out network on a 1-channel RSS loader, fed the loader's image."""
        assert _errors(self._run(monkeypatch, type("Plain", (), {})))

    def test_an_unresolved_strategy_is_not_exempt(self, monkeypatch) -> None:
        """PLANTED: the exemption needs the class; an unresolvable one keeps the check."""
        assert _errors(self._run(monkeypatch, None))


class TestModelsThatCountComplexCoils:
    """``pma_varnet`` takes one channel per virtual coil; other SVD arms take two."""

    @pytest.mark.parametrize(
        ("model_type", "width", "fails"),
        [
            ("pma_varnet", 4, False),
            ("pma_varnet", 8, True),
            ("standard_unet", 8, False),
            ("standard_unet", 4, True),
        ],
    )
    def test_svd_width_follows_the_model(self, model_type: str, width: int, fails: bool) -> None:
        config = _make_config(
            coil_processing_mode="svd",
            num_virtual_coils=4,
            in_channels=width,
            out_channels=width,
            model_type=model_type,
        )
        assert bool(_errors(ConfigHealthChecker().check_domain_alignment(config))) is fails


class TestAdvertisedOptionsDottedKeys:
    """An OPTION_SCHEMA key ``a.b`` names the nested ``model_kwargs["a"]["b"]`` option."""

    class _Nested:
        OPTION_SCHEMA: ClassVar[dict[str, list[str]]] = {
            "rendering.engine": ["DiffSliceSim"],
            "rendering.physics.slice_profile": ["hamming_windowed_sinc"],
        }

        def __init__(self, rendering: dict | None = None) -> None:
            pass

    def _check(self, monkeypatch: pytest.MonkeyPatch, model_kwargs: dict) -> list:
        from spectramr.models import registry as registry_mod

        monkeypatch.setattr(registry_mod, "get_model_class", lambda name: self._Nested)
        cfg = SimpleNamespace(model=SimpleNamespace(model_type="nested", model_kwargs=model_kwargs))
        return ConfigHealthChecker().check_advertised_options(cfg)

    def test_nested_value_in_set_passes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        results = self._check(monkeypatch, {"rendering": {"engine": "DiffSliceSim"}})
        assert results and all(r.passed for r in results)

    @pytest.mark.parametrize(
        "rendering",
        [
            {"engine": "NoSuchEngine"},
            {"engine": "DiffSliceSim", "physics": {"slice_profile": "gauss"}},
        ],
    )
    def test_nested_value_outside_set_fails(
        self, monkeypatch: pytest.MonkeyPatch, rendering: dict
    ) -> None:
        """Planted violations: an unknown engine (depth 2) and slice profile (depth 3)."""
        results = self._check(monkeypatch, {"rendering": rendering})
        assert [r.check_name for r in results if not r.passed] == ["advertised_options"]

    def test_absent_nested_key_is_skipped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert self._check(monkeypatch, {"rendering": {}}) == []


def test_rss_image_expects_one_channel_per_contrast_under_per_contrast_combine():
    """``pairing.stacked_combine: per_contrast`` serves the stacked M4Raw contrasts as 2 channels."""
    from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

    joint, _ = ConfigHealthChecker._derive_expected_channels("rss_image", "m4raw", 4, 1)
    grouped, _ = ConfigHealthChecker._derive_expected_channels(
        "rss_image", "m4raw", 4, 2, stacked_combine="per_contrast"
    )
    assert (joint, grouped) == (1, 2)


def test_data_efficiency_real_only_cell_passes_without_synthetic_manifest() -> None:
    training = SimpleNamespace(
        strategy_class=None,
        training_mode="data_efficiency_harness",
        settings=[SimpleNamespace(name="R10", n_synthetic=0)],
        real_paired_manifest="real.json",
        synthetic_paired_manifest=None,
    )
    result = ConfigHealthChecker().check_data_efficiency_harness_settings_well_formed(
        SimpleNamespace(training=training)
    )
    assert result.passed, result.message


class TestVendorPromptWidthMatchesTheMap:
    """model_kwargs.n_vendors sizes the prompt table; it must equal the vendor ids the data emits."""

    @staticmethod
    def _cfg(model_nv):
        from types import SimpleNamespace

        mc = SimpleNamespace(vendor_map={"siemens": 0, "ge": 1}, n_vendors=2)
        model = SimpleNamespace(
            model_type="vendor_aware_translation", model_kwargs={"n_vendors": model_nv}
        )
        return SimpleNamespace(data=SimpleNamespace(multi_contrast=mc), model=model)

    def test_a_narrower_prompt_table_is_refused(self):
        result = ConfigHealthChecker().check_vendor_model_support(self._cfg(1))
        assert result.passed is False
        assert "model.model_kwargs.n_vendors=1" in result.message

    def test_a_matching_table_passes(self):
        result = ConfigHealthChecker().check_vendor_model_support(self._cfg(2))
        assert result.passed is True, result.message


class TestMaskAcquirable:
    """On 2D Cartesian data only phase-encode line masks are acquirable, unless acknowledged."""

    _K = "experiments/inprogress/kspace_filling/"

    @staticmethod
    def _arm(path: str, **undersampling):
        from spectramr.config.settings import TrainingSettings

        s = TrainingSettings.from_yaml(path)
        if undersampling:
            s = s.model_copy(update={"undersampling": s.undersampling.model_copy(update=undersampling)})
        return s

    def test_a_disc_mask_on_2d_cartesian_data_is_refused_unless_acknowledged(self):
        """PLANTED: the variable_density arm without its acknowledgement (12.5% of the grid at R8)."""
        vd = self._K + "experiment_11_kspace_cold_diffusion_variable_density.yaml"
        refused = ConfigHealthChecker().check_mask_acquirable(self._arm(vd, allow_non_acquirable_mask=False))
        assert not refused.passed and "point pattern" in refused.message
        assert ConfigHealthChecker().check_mask_acquirable(self._arm(vd)).passed

    def test_the_phase_line_headline_passes(self):
        assert ConfigHealthChecker().check_mask_acquirable(
            self._arm(self._K + "experiment_11_kspace_cold_diffusion.yaml")
        ).passed

    def test_a_readout_line_mask_is_refused(self):
        """PLANTED: a line family whose lines run along the readout."""
        result = ConfigHealthChecker().check_mask_acquirable(
            self._arm(self._K + "experiment_11_kspace_cold_diffusion.yaml", mask_direction="readout")
        )
        assert not result.passed and "readout" in result.message

    def test_the_acknowledgement_on_an_acquirable_mask_is_an_unread_knob(self):
        """PLANTED: rule 8 -- the flag set where it acknowledges nothing."""
        result = ConfigHealthChecker().check_mask_acquirable(
            self._arm(self._K + "experiment_11_kspace_cold_diffusion.yaml", allow_non_acquirable_mask=True)
        )
        assert not result.passed and "acknowledges nothing" in result.message


class TestLoaderLinePattern:
    """The loader draws ``sampling_pattern``; ``acceleration_type`` is not read there."""

    @staticmethod
    def _check(base: float = 2.0, trajectory: str = "cartesian", **block):
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema

        settings = SimpleNamespace(
            data=SimpleNamespace(trajectory=trajectory),
            physics=None,
            undersampling=AccelerationConfigSchema(
                base_acceleration=base, max_acceleration=8.0, mask_direction="phase", **block
            ),
        )
        return ConfigHealthChecker().check_loader_line_pattern(settings)

    @pytest.mark.parametrize("pattern", [None, "variable_density_1d", "sle_kappa"])
    @pytest.mark.parametrize("asked", ["equispaced", "cartesian_equispaced"])
    def test_planted_equispaced_on_the_unread_key(self, pattern, asked):
        """PLANTED: the arm that asked for a lattice here trained on random lines."""
        result = self._check(acceleration_type=asked, sampling_pattern=pattern)
        assert (result.passed, result.severity) == (False, "warning")
        assert "acceleration_type" in result.message and "sampling_pattern" in result.message

    @pytest.mark.parametrize(
        ("base", "pattern", "said"),
        [
            (2.5, "equispaced", "integer acceleration"),
            (2.0, "poisson_disk", "cannot draw"),
            (2.0, "no_such_pattern", "Unknown sampling pattern"),
        ],
    )
    def test_planted_a_pattern_the_loader_cannot_draw(self, base, pattern, said):
        result = self._check(base, sampling_pattern=pattern)
        assert (result.passed, result.severity) == (False, "error") and said in result.message

    def test_a_consistent_or_unmasked_arm_passes(self):
        assert self._check(sampling_pattern="equispaced").passed
        assert self._check(acceleration_type="equispaced", sampling_pattern="equispaced").passed
        assert self._check().passed
        assert self._check(2.5, sampling_pattern="variable_density_1d").passed
        # At base 1 the strategy masks and does read acceleration_type.
        assert self._check(1.0, acceleration_type="equispaced").passed
        assert self._check(trajectory="radial", acceleration_type="equispaced").passed


@pytest.mark.parametrize("spelling", [None, "", "off", "disabled", "none"])
def test_reverse_sampling_declaration_reads_every_no_dc_spelling(spelling):
    """PLANTED: YAML ``dc_method: null`` used to reach the check as the string "None",
    so null under a per-step DC loop passed the audit and failed at build."""
    per_step = _cold_arm(reverse_sampling_mode="replace_freeze_dc", dc_method=spelling)
    assert not ConfigHealthChecker().check_reverse_sampling_declaration(per_step).passed
    unconstrained = _cold_arm(reverse_sampling_mode="replace_freeze_dc", dc_method=spelling, reverse_dc="unconstrained")
    assert ConfigHealthChecker().check_reverse_sampling_declaration(unconstrained).passed


class TestBackboneOwnsDC:
    """A backbone with built-in hard DC takes dc_method hard only (one DC owner)."""

    _ARM = "experiments/inprogress/kspace_filling/experiment_11a_swin_diff_rec.yaml"

    @staticmethod
    def _with_method(method: str):
        from spectramr.config.settings import TrainingSettings

        s = TrainingSettings.from_yaml(TestBackboneOwnsDC._ARM)
        dc = s.physics.data_consistency.model_copy(update={"method": method})
        return s.model_copy(update={"physics": s.physics.model_copy(update={"data_consistency": dc})})

    def test_the_hard_dc_arm_passes(self):
        assert ConfigHealthChecker().check_backbone_owns_dc(self._with_method("hard")).passed

    def test_a_wiener_layer_on_top_of_the_pin_is_refused(self):
        """PLANTED: the loss_v2 swin/varnet arms ran wiener_gain on top of their internal pin."""
        result = ConfigHealthChecker().check_backbone_owns_dc(self._with_method("wiener_gain"))
        assert not result.passed and "swin_diff_rec" in result.message

    def test_the_headline_backbone_is_not_concerned(self):
        from spectramr.config.settings import TrainingSettings

        headline = TrainingSettings.from_yaml("experiments/inprogress/kspace_filling/experiment_11_kspace_cold_diffusion.yaml")
        assert ConfigHealthChecker().check_backbone_owns_dc(headline).passed


class TestColdDiffusionAcquisitionConditioningInert:
    """The cold-diffusion generator reads contrast_idx only; acquisition conditioning is inert there."""

    @staticmethod
    def _cfg(model_type="kspace_cold_diffusion", acquisition_params=None, bloch_grounded=False):
        from types import SimpleNamespace

        mc = SimpleNamespace(acquisition_params=acquisition_params, bloch_grounded=bloch_grounded)
        return SimpleNamespace(model=SimpleNamespace(model_type=model_type), data=SimpleNamespace(multi_contrast=mc))

    def test_acquisition_params_on_a_cold_arm_are_refused(self):
        """PLANTED: TR/TE/TI/FA declared on a cold arm reach no encoder."""
        result = ConfigHealthChecker().check_cold_diffusion_acquisition_conditioning_inert(
            self._cfg(acquisition_params=[{"tr": 500.0}])
        )
        assert not result.passed and "data.multi_contrast.acquisition_params" in result.yaml_keys

    def test_bloch_grounded_on_a_cold_arm_is_refused(self):
        """PLANTED: no BlochSignalEncoder is ever built on the cold path."""
        result = ConfigHealthChecker().check_cold_diffusion_acquisition_conditioning_inert(self._cfg(bloch_grounded=True))
        assert not result.passed and "data.multi_contrast.bloch_grounded" in result.yaml_keys

    def test_a_plain_contrast_conditioned_cold_arm_passes(self):
        assert ConfigHealthChecker().check_cold_diffusion_acquisition_conditioning_inert(self._cfg()).passed

    def test_other_model_types_are_not_concerned(self):
        cfg = self._cfg(model_type="unet", acquisition_params=[{"tr": 500.0}], bloch_grounded=True)
        assert ConfigHealthChecker().check_cold_diffusion_acquisition_conditioning_inert(cfg).passed

    def test_the_headline_arm_passes(self):
        from spectramr.config.settings import TrainingSettings

        headline = TrainingSettings.from_yaml("experiments/inprogress/kspace_filling/experiment_11_kspace_cold_diffusion.yaml")
        assert ConfigHealthChecker().check_cold_diffusion_acquisition_conditioning_inert(headline).passed


class TestGFactorNeedsItsMapsAndRateRouted:
    """``g_factor`` declares coil maps and a rate; the full audit refuses it where neither arrives."""

    @staticmethod
    def _routing_verdict(tmp_path, arm: str):
        from pathlib import Path

        import yaml

        from spectramr.config.settings import TrainingSettings

        raw = yaml.safe_load(Path(arm).read_text(encoding="utf-8"))
        raw["validation"]["scoring"]["compute"].append("g_factor")
        planted = tmp_path / "arm.yaml"
        planted.write_text(yaml.safe_dump(raw), encoding="utf-8")
        report = ConfigHealthChecker().run_all_checks(TrainingSettings.from_yaml(planted))
        return next(r for r in report.results if r.check_name == "context_metrics_routed")

    def test_the_audit_run_refuses_it_on_a_strategy_that_supplies_neither(self, tmp_path):
        verdict = self._routing_verdict(
            tmp_path, "experiments/inprogress/kspace_filling/experiment_11_kspace_cold_diffusion.yaml"
        )
        assert not verdict.passed and verdict.severity == "error"
        assert "g_factor (needs acceleration, coil_maps; missing acceleration, coil_maps)" in (
            verdict.message
        )

    def test_the_audit_run_passes_it_on_the_strategy_that_estimates_the_maps(self, tmp_path):
        verdict = self._routing_verdict(
            tmp_path, "experiments/inprogress/vf/exp_vf_05_csm_boundary_extrap_v2.yaml"
        )
        assert verdict.passed


@pytest.mark.parametrize(("inline", "fails"), [(True, False), (False, True)])
def test_an_unregistered_entry_passes_only_when_the_strategy_computes_it_inline(
    monkeypatch: pytest.MonkeyPatch, inline: bool, fails: bool
) -> None:
    """``pinn`` has no registry entry; ReconstructionTrainingStrategy computes it inline."""
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    cfg = SimpleNamespace(
        losses=SimpleNamespace(
            image_losses=[SimpleNamespace(name="pinn", weight=0.1, enabled=True)],
            kspace_losses=[],
            complex_losses=[],
        )
    )
    chk = ConfigHealthChecker()
    chk._loss_registry = {"l1", "l2"}
    monkeypatch.setattr(chk, "_lazy_load_registries", lambda: None)
    owner = ReconstructionTrainingStrategy if inline else BaseTrainingStrategy
    monkeypatch.setattr(chk, "_resolve_strategy_class", lambda _c: owner)

    failures = [r for r in chk.check_declared_losses_registered(cfg) if not r.passed]
    assert bool(failures) is fails


def test_the_scale_domain_check_fires_where_the_transform_guard_cannot():
    """The transform's refusal is unreachable; this is the owner that can answer.

    ``KSpaceNormalizationSpec`` refuses a ``processing`` block that omits
    ``kspace_scale_domain``, but training hands it ``config.data`` and inference
    hands it ``config.model_dump()`` — pydantic filled the default in both, so
    the only input that trips it is a raw mapping nothing passes.
    ``model_fields_set`` still records what the author typed, which is why the
    question is answerable here and nowhere downstream.
    """
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.config_health_checker import (
        ConfigHealthChecker,
    )

    arm = "experiments/inprogress/kspace_filling/experiment_11_kfn_none.yaml"
    cfg = TrainingSettings.from_yaml(arm)
    declared = ConfigHealthChecker().check_kspace_scale_domain_is_declared(cfg)
    assert "declared as 'image'" in declared.message

    processing = cfg.data.processing.model_copy()
    processing.model_fields_set.discard("kspace_scale_domain")
    data = cfg.data.model_copy(update={"processing": processing})
    undeclared = ConfigHealthChecker().check_kspace_scale_domain_is_declared(
        cfg.model_copy(update={"data": data})
    )
    assert "declares no kspace_scale_domain" in undeclared.message


class TestCohortMetricRefusal:
    """The cohort refusal surfaces in the pre-flight report instead of being absorbed."""

    @staticmethod
    def _check(arm: str):
        from spectramr.config.settings import TrainingSettings

        return ConfigHealthChecker().check_cohort_metric_refusal(TrainingSettings.from_yaml(arm))

    def test_a_cohort_arm_declaring_kspace_error_fails(self):
        """PLANTED: the C0 arm declares kspace_error_combined since 93c32af48c; re-add the retired name."""
        from spectramr.config.settings import TrainingSettings

        arm = TrainingSettings.from_yaml(
            "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml"
        )
        metrics = arm.metrics.model_copy(update={"compute": [*arm.metrics.compute, "kspace_error"]})
        planted = arm.model_copy(update={"metrics": metrics})
        res = ConfigHealthChecker().check_cohort_metric_refusal(planted)
        assert not res.passed and res.severity == "error"
        assert "may not declare kspace_error" in res.message

    def test_an_arm_outside_the_cohort_passes(self):
        res = self._check("experiments/inprogress/transformers/experiment_73_causal_transformer.yaml")
        assert res.passed

    def test_it_refuses_the_run_before_training(self):
        from spectramr.infrastructure.validation.config_health_checker import (
            FATAL_HEALTH_CHECKS,
        )

        assert "cohort_metric_refusal" in FATAL_HEALTH_CHECKS


# ---------------------------------------------------------------------------
# The two shared resolvers the checks call (config_health/support.py)
# ---------------------------------------------------------------------------


class _BoomError(Exception):
    pass


def _factory_raising(exc: Exception):
    class _Factory:
        def get_strategy_class(self, config):
            raise exc

    return _Factory


class TestStrategyClassTolerating:
    def _patch(self, monkeypatch, factory) -> None:
        import spectramr.infrastructure.training.strategy_factory as sf

        monkeypatch.setattr(sf, "TrainingStrategyFactory", factory)

    def test_a_tolerated_exception_is_returned_not_raised(self, monkeypatch) -> None:
        from spectramr.infrastructure.validation.config_health.support import (
            strategy_class_tolerating,
        )

        boom = _BoomError("x")
        self._patch(monkeypatch, _factory_raising(boom))
        assert strategy_class_tolerating(object(), tolerate=(_BoomError,)) == (None, boom)

    def test_an_exception_outside_the_tolerated_set_propagates(self, monkeypatch) -> None:
        from spectramr.infrastructure.validation.config_health.support import (
            strategy_class_tolerating,
        )

        self._patch(monkeypatch, _factory_raising(_BoomError("x")))
        with pytest.raises(_BoomError):
            strategy_class_tolerating(object(), tolerate=(KeyError,))

    def test_a_resolved_class_comes_back_without_an_error(self, monkeypatch) -> None:
        from spectramr.infrastructure.validation.config_health.support import (
            strategy_class_tolerating,
        )

        class _Strategy:
            pass

        class _Factory:
            def get_strategy_class(self, config):
                return _Strategy

        self._patch(monkeypatch, _Factory)
        assert strategy_class_tolerating(object(), tolerate=(Exception,)) == (_Strategy, None)


class TestModelRegistryPolicy:
    def _patch(self, monkeypatch, contents: dict) -> list[int]:
        import spectramr.models.init_registry as init_registry
        import spectramr.models.registry as registry

        calls: list[int] = []
        monkeypatch.setattr(registry, "MODEL_REGISTRY", contents)
        monkeypatch.setattr(init_registry, "populate_model_registry", lambda: calls.append(1))
        return calls

    def test_if_empty_does_not_repopulate_a_filled_registry(self, monkeypatch) -> None:
        from spectramr.infrastructure.validation.config_health.support import model_registry

        calls = self._patch(monkeypatch, {"m": {}})
        assert model_registry(populate="if_empty") == {"m": {}}
        assert calls == []

    def test_if_empty_populates_an_empty_registry(self, monkeypatch) -> None:
        from spectramr.infrastructure.validation.config_health.support import model_registry

        calls = self._patch(monkeypatch, {})
        model_registry(populate="if_empty")
        assert calls == [1]

    def test_always_populates_even_a_filled_registry(self, monkeypatch) -> None:
        from spectramr.infrastructure.validation.config_health.support import model_registry

        calls = self._patch(monkeypatch, {"m": {}})
        model_registry(populate="always")
        assert calls == [1]


def test_the_noop_ibvf_navigator_check_stays_removed() -> None:
    """Its key (`training.ib_vf.navigator_source`) is retired; the check could only pass."""
    import inspect

    from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

    assert not hasattr(ConfigHealthChecker, "check_nav_encoder_input_is_dc_kspace")
    assert "nav_encoder_input_is_dc_kspace" not in inspect.getsource(ConfigHealthChecker.run_all_checks)


@pytest.mark.parametrize(
    ("strategy_class", "extra", "reported"),
    [
        ("diffusion", {"max_stps": 1}, ["training.max_stps"]),
        ("diffusion", {}, []),
        # Declares no vocabulary of its own, so it is not checked.
        ("reconstruction", {"max_stps": 1}, []),
    ],
)
def test_strategy_knobs_check_reports_unread_training_keys_as_info(
    strategy_class: str, extra: dict[str, int], reported: list[str]
) -> None:
    from types import SimpleNamespace

    from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

    training = SimpleNamespace(
        strategy_class=strategy_class, training_mode=None, model_extra=extra
    )
    results = ConfigHealthChecker().check_strategy_knobs_are_read(SimpleNamespace(training=training))
    assert [key for r in results for key in r.yaml_keys] == reported
    assert all(r.passed and r.severity == "info" for r in results)


def test_a_strategys_own_loss_term_is_not_a_declarable_loss() -> None:
    """The loss builder refuses it, so the audit must refuse it first."""
    entry = SimpleNamespace(name="weighted_mse", weight=1.0, enabled=True)
    losses = SimpleNamespace(image_losses=[entry], kspace_losses=[], complex_losses=[])
    results = ConfigHealthChecker().check_declared_losses_registered(SimpleNamespace(losses=losses))
    assert [r for r in results if not r.passed]
