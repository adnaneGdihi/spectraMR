"""Tests for ``ValidationConfigSchema``.

Targets ``spectramr.config.schemas.validation``. Focused on the
``empty_cache_before_validation`` knob added by the wasted-compute audit
(backlog_wasted_compute_audit_2026_05_29 PIPE-2): the per-validation
``torch.cuda.empty_cache()`` is now wired to this flag so memory-headroom runs
can skip the allocator re-grow on the next train step. The default must remain
``True`` (preserving the prior OOM-safe behavior).
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import ClassVar

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.validation import ValidationConfigSchema


def test_empty_cache_before_validation_defaults_true() -> None:
    """Default preserves the prior always-on OOM-safe behavior."""
    cfg = ValidationConfigSchema()
    assert cfg.empty_cache_before_validation is True


def test_empty_cache_before_validation_can_be_disabled() -> None:
    """Memory-headroom runs can opt out of the per-validation empty_cache."""
    cfg = ValidationConfigSchema(empty_cache_before_validation=False)
    assert cfg.empty_cache_before_validation is False


def test_multistep_cold_sampling_defaults_false() -> None:
    """2026-06-08: the opt-in true-multi-step cold sampler must default OFF so
    every existing arm keeps the single-forward validation behaviour unchanged.

    This pins a CHOSEN default, not pydantic's behaviour -- flipping it would
    silently change what every arm validates. It does not, on its own, exercise
    the rename; the test below does that.
    """
    assert ValidationConfigSchema().sampling.enable_multistep_cold is False


def test_the_legacy_spelling_raises_and_names_its_destination() -> None:
    """The rename's posture was promoted ``fold`` -> ``raise``.

    Under ``fold`` the honest test of this rename was legacy-in / canonical-out,
    and that is exactly what this file used to assert. Promoting the record
    inverted it: the legacy declaration must now REFUSE, and say where the key
    went. Same intent, opposite assertion -- which is why a posture promotion
    breaks the tests written to exercise the fold it replaced (2 records in
    cluster job 8012333).

    Matching on the destination path, not just on "raises": a bare raise would
    also pass if the field had simply been deleted, which is a different and
    much worse outcome for a user holding an old config.
    """
    with pytest.raises(ValidationError, match=r"validation\.sampling\.enable_multistep_cold"):
        ValidationConfigSchema(multistep_cold_sampling=True)


def test_multistep_cold_sampling_can_be_enabled() -> None:
    """The _sampled arm opts into the genuine cold_mri reverse loop."""
    cfg = ValidationConfigSchema(sampling={"enable_multistep_cold": True})
    assert cfg.sampling.enable_multistep_cold is True


def _flag_tokens(text: str) -> set[str]:
    """Every CLI-flag-looking token in ``text`` (``-O``, ``--override``, ...)."""
    return set(re.findall(r"(?<![\w-])(--?[A-Za-z][\w-]*)", text))


def _real_cli_flags() -> set[str]:
    """Every option string the real CLI parser accepts, across all subcommands."""
    from spectramr.cli.app import build_parser

    flags: set[str] = set()
    stack = [build_parser()]
    while stack:
        parser = stack.pop()
        for action in parser._actions:
            flags.update(action.option_strings)
            # Only a subparsers action carries a dict of parsers; an ordinary
            # `choices=` is a plain sequence of values and must not be walked.
            choices = getattr(action, "choices", None)
            if isinstance(choices, dict):
                stack.extend(c for c in choices.values() if hasattr(c, "_actions"))
    return flags


def test_the_interval_steps_help_names_a_flag_the_cli_actually_accepts() -> None:
    """A schema description that names a non-existent flag is worse than one
    that names none.

    It is read at exactly the moment an operator is trying to fix a config, and
    it sends them to type something that fails. This exact defect shipped: the
    description told readers to use ``--set training.max_iterations=...`` while
    the CLI only ever accepted ``--override``/``-O``. Nothing caught it because
    no gate crosses prose against argparse -- so this test does.
    """
    from spectramr.config.schemas.validation import ValidationScheduleConfigSchema

    description = ValidationScheduleConfigSchema.model_fields["interval_steps"].description or ""
    assert description, "the interval_steps description went missing"

    real = _real_cli_flags()
    assert "--override" in real and "-O" in real, (
        "the override flag was renamed; this test's own anchor is stale"
    )

    named = _flag_tokens(description)
    unknown = named - real
    assert not unknown, (
        f"interval_steps' description names CLI flags that do not exist: "
        f"{sorted(unknown)}. An operator reading it would type a command that "
        f"fails. Real flags include: {sorted(f for f in real if 'over' in f)}"
    )


class TestValidationCascadeBlock:
    """`validation.cascade.levels` — the declared validation ladder (#1394)."""

    def test_absent_by_default_meaning_the_framework_ladder(self):
        """`None`, not a copy of (2, 8, 32).

        Presence is what distinguishes "the author chose this ladder" from
        "the author said nothing", and a defaulted copy collapses the two —
        a later change to the framework default would then silently move an
        arm that had made no decision, or fail to move one that had.
        """
        from spectramr.config.schemas.validation import ValidationConfigSchema

        assert ValidationConfigSchema().cascade.levels is None

    def test_a_declared_ladder_is_stored_deduped_and_ascending(self):
        from spectramr.config.schemas.validation import ValidationConfigSchema

        cfg = ValidationConfigSchema(cascade={"levels": [8, 2, 8, 4]})
        assert cfg.cascade.levels == [2.0, 4.0, 8.0]

    def test_the_resolver_and_the_schema_agree_on_a_declared_ladder(self):
        """One owner for "is this ladder legal" (non-negotiable 17)."""
        from spectramr.config.schemas.validation import ValidationConfigSchema
        from spectramr.core.cascading_validation import resolve_cascade_levels

        cfg = ValidationConfigSchema(cascade={"levels": [4, 16]})
        assert resolve_cascade_levels(cfg) == (4, 16)

    def test_a_boolean_rung_is_refused_before_pydantic_coerces_it(self):
        """`levels: [true]` would otherwise become the legal ladder `[1.0]`.

        Nothing downstream could tell that apart from a declared R=1 sweep —
        the silent substitution non-negotiable 3 forbids.
        """
        import pytest as _pytest

        from spectramr.config.schemas.validation import ValidationConfigSchema

        with _pytest.raises(ValueError, match="boolean"):
            ValidationConfigSchema(cascade={"levels": [True]})

    @pytest.mark.parametrize("bad", [[], [0.5], [float("inf")]])
    def test_an_illegal_ladder_is_refused_at_load_time(self, bad):
        from spectramr.config.schemas.validation import ValidationConfigSchema

        with pytest.raises(ValueError):
            ValidationConfigSchema(cascade={"levels": bad})

    def test_the_cascade_sub_block_forbids_an_unknown_key(self):
        """New sub-blocks are born strict (`_VAL_SUBBLOCK`)."""
        from spectramr.config.schemas.validation import ValidationConfigSchema

        with pytest.raises(ValueError):
            ValidationConfigSchema(cascade={"levls": [2, 8]})


class TestValidationEnsembleKnobs:
    """``validation.sampling.ensemble_samples`` / ``coverage_k`` (review follow-up item 2).

    Planted refusals first: every rule the schema claims is watched going red.
    """

    def test_defaults_are_a_single_deterministic_sample(self) -> None:
        sampling = ValidationConfigSchema().sampling
        assert sampling.ensemble_samples == 1
        assert sampling.coverage_k == 2.0

    def test_an_ensemble_needs_the_multistep_sampler(self) -> None:
        """N > 1 on the single-step forward would be N identical members."""
        with pytest.raises(ValidationError, match="enable_multistep_cold"):
            ValidationConfigSchema(sampling={"ensemble_samples": 2})

    def test_five_members_are_refused(self) -> None:
        with pytest.raises(ValidationError, match="less than or equal to 4"):
            ValidationConfigSchema(sampling={"enable_multistep_cold": True, "ensemble_samples": 5})

    def test_zero_members_are_refused(self) -> None:
        with pytest.raises(ValidationError, match="greater than or equal to 1"):
            ValidationConfigSchema(sampling={"enable_multistep_cold": True, "ensemble_samples": 0})

    def test_a_nonpositive_coverage_k_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="greater than 0"):
            ValidationConfigSchema(sampling={"coverage_k": 0.0})

    def test_an_ensemble_of_four_loads_with_the_multistep_sampler(self) -> None:
        cfg = ValidationConfigSchema(
            sampling={"enable_multistep_cold": True, "ensemble_samples": 4, "coverage_k": 1.5}
        )
        assert cfg.sampling.ensemble_samples == 4
        assert cfg.sampling.coverage_k == 1.5


class TestRevealAttributionKnob:
    """``validation.sampling.reveal_attribution`` (#2067 follow-up).

    Planted refusal first: the knob partitions the reconstruction by reverse
    step, which a single deterministic forward does not have. Accepting it there
    would emit an all-``nan`` ``val_band_*`` block, which reads as "the bands are
    unmeasurable" rather than "this arm cannot run the diagnostic".
    """

    def test_default_is_off_so_existing_arms_are_unchanged(self) -> None:
        assert ValidationConfigSchema().sampling.reveal_attribution is False

    def test_attribution_without_the_multistep_sampler_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="enable_multistep_cold"):
            ValidationConfigSchema(sampling={"reveal_attribution": True})

    def test_attribution_loads_with_the_multistep_sampler(self) -> None:
        sampling = ValidationConfigSchema(
            sampling={"enable_multistep_cold": True, "reveal_attribution": True}
        ).sampling
        assert sampling.reveal_attribution is True

    def test_the_multistep_sampler_alone_does_not_enable_attribution(self) -> None:
        """Opt-in: the oracle reads the target, so it is never implied."""
        sampling = ValidationConfigSchema(sampling={"enable_multistep_cold": True}).sampling
        assert sampling.reveal_attribution is False


class TestReverseStepTelemetryKnob:
    """``validation.sampling.reverse_step_telemetry``: per-step reverse columns."""

    def test_default_is_off(self) -> None:
        assert ValidationConfigSchema().sampling.reverse_step_telemetry is False

    def test_telemetry_without_the_multistep_sampler_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="enable_multistep_cold"):
            ValidationConfigSchema(sampling={"reverse_step_telemetry": True})

    def test_telemetry_loads_with_the_multistep_sampler(self) -> None:
        sampling = ValidationConfigSchema(
            sampling={"enable_multistep_cold": True, "reverse_step_telemetry": True}
        ).sampling
        assert sampling.reverse_step_telemetry is True

    def test_a_misspelt_key_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="reverse_step_telemetri"):
            ValidationConfigSchema(sampling={"reverse_step_telemetri": True})


class TestCoilManifoldProjectionKnob:
    """`validation.scoring.coil_manifold_projection` (n2n arm F, PAPER.md § 3)."""

    @staticmethod
    def _scoring(**kwargs):
        from spectramr.config.schemas.validation import ValidationScoringConfigSchema

        return ValidationScoringConfigSchema(**kwargs)

    def test_default_is_off_so_existing_arms_score_the_raw_output(self) -> None:
        assert self._scoring().coil_manifold_projection is False

    def test_it_can_be_declared_on(self) -> None:
        assert self._scoring(coil_manifold_projection=True).coil_manifold_projection is True

    def test_a_non_boolean_is_refused(self) -> None:
        import pytest
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="coil_manifold_projection"):
            self._scoring(coil_manifold_projection="rank_one")


class TestRecorruptedInference:
    """`validation.scoring.recorrupted_inference` (#2329, PAPER.md Theorem 4).

    The cross-block half -- refused unless data.target_mode is an R2R mode -- is
    owned by the resolver, ``test_recorrupted_inference.py``.
    """

    @staticmethod
    def _scoring(**knob):
        return ValidationConfigSchema(scoring={"recorrupted_inference": knob}).scoring

    def test_off_by_default(self):
        assert ValidationConfigSchema().scoring.recorrupted_inference is None

    def test_samples_alone_takes_the_trained_strength(self):
        knob = self._scoring(samples=5).recorrupted_inference
        assert (knob.samples, knob.alpha, knob.angle_deg) == (5, None, None)

    @pytest.mark.parametrize(
        "knob",
        [{}, {"samples": 0}, {"samples": 5, "alpha": 0.0}, {"samples": 5, "angle_deg": 90.0}],
        ids=["no_samples", "zero_samples", "zero_alpha", "right_angle"],
    )
    def test_malformed_declarations_are_refused(self, knob):
        with pytest.raises(ValidationError):
            self._scoring(**knob)

    def test_both_strengths_are_refused(self):
        with pytest.raises(ValidationError, match="never both"):
            self._scoring(samples=5, alpha=0.5, angle_deg=30.0)

    def test_an_unknown_key_is_refused(self):
        with pytest.raises(ValidationError, match="draws"):
            self._scoring(samples=5, draws=3)


def test_per_batch_rows_defaults_off_and_is_a_declared_knob() -> None:
    """The per-slice rows are opt-in: a run that did not ask for them writes none."""
    assert ValidationConfigSchema().per_batch_rows is False
    assert ValidationConfigSchema(per_batch_rows=True).per_batch_rows is True
    description = ValidationConfigSchema.model_fields["per_batch_rows"].description
    assert "validation_batches.csv" in description


def test_selection_rule_defaults_to_none() -> None:
    from spectramr.config.schemas.enums import SelectionRule

    cfg = ValidationConfigSchema()
    assert cfg.selection.rule is SelectionRule.NONE
    assert cfg.selection.power_ratio_max == pytest.approx(1.05)


def test_unknown_selection_rule_is_refused_at_load() -> None:
    with pytest.raises(ValidationError):
        ValidationConfigSchema(selection={"rule": "best_guess"})


def test_selection_thresholds_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        ValidationConfigSchema(selection={"rule": "guarded_ring_fidelity", "fabrication_max": 0})


class TestValidationDeclaredOff:
    """``validation.enabled`` has one reader (issue #673); these are its three shapes."""

    def test_absent_block_and_default_mean_on(self) -> None:
        from spectramr.config.schemas.validation import (
            ValidationConfigSchema,
            validation_declared_off,
        )

        assert validation_declared_off(None) is False
        assert validation_declared_off(ValidationConfigSchema()) is False
        assert validation_declared_off(SimpleNamespace()) is False

    def test_explicit_false_means_off(self) -> None:
        from spectramr.config.schemas.validation import (
            ValidationConfigSchema,
            validation_declared_off,
        )

        assert validation_declared_off(ValidationConfigSchema(enabled=False)) is True
        assert validation_declared_off(SimpleNamespace(enabled=False)) is True


def test_validation_is_sharded_across_ranks_unless_declared_otherwise() -> None:
    assert ValidationConfigSchema().loader.shard_across_ranks is True
    assert ValidationConfigSchema(loader={"shard_across_ranks": False}).loader.shard_across_ranks is False


def test_the_validation_input_fingerprint_is_enforced_unless_declared_record() -> None:
    import pydantic

    assert ValidationConfigSchema().gates.input_fingerprint == "enforce"
    assert ValidationConfigSchema(gates={"input_fingerprint": "record"}).gates.input_fingerprint == "record"
    with pytest.raises(pydantic.ValidationError):
        ValidationConfigSchema(gates={"input_fingerprint": "ignore"})


def test_export_kspace_defaults_off_and_needs_named_slices() -> None:
    """The k-space export is opt-in and assembles volumes from per-slice rows."""
    assert ValidationConfigSchema().export_kspace is False
    with pytest.raises(ValidationError, match="per_batch_rows"):
        ValidationConfigSchema(export_kspace=True)
    assert ValidationConfigSchema(export_kspace=True, per_batch_rows=True).export_kspace is True


def test_scoring_compute_dict_form_selects_only_true_entries() -> None:
    """Planted violation: ``{ssim: False}`` used to survive as the key ``ssim``."""
    from spectramr.config.schemas.validation import ValidationScoringConfigSchema

    scoring = ValidationScoringConfigSchema(compute={"psnr": True, "ssim": False})
    assert scoring.compute == ["psnr"]
    assert ValidationScoringConfigSchema(compute=["psnr", "ssim"]).compute == ["psnr", "ssim"]


def test_held_out_severity_axes_default_to_none_and_parse_as_axes() -> None:
    from spectramr.config.schemas.enums import TwinSeverityAxis

    assert ValidationConfigSchema().gates.held_out_severity_axes is None
    grid = {"held_out_severity_eval": True, "held_out_severity_grid": [1.5]}
    gates = ValidationConfigSchema(gates={**grid, "held_out_severity_axes": ["noise", "b0"]}).gates
    assert gates.held_out_severity_axes == [TwinSeverityAxis.NOISE, TwinSeverityAxis.B0]
    with pytest.raises(ValidationError):
        ValidationConfigSchema(gates={**grid, "held_out_severity_axes": ["motoin"]})


@pytest.mark.parametrize(
    "gates",
    [
        {"held_out_severity_axes": ["noise"]},
        {"held_out_severity_axes": ["noise"], "held_out_severity_grid": [1.5]},
        {"held_out_severity_axes": ["noise"], "held_out_severity_eval": True},
    ],
    ids=["no-gate-no-grid", "grid-gate-off", "gate-on-no-grid"],
)
def test_held_out_severity_axes_without_a_gated_grid_are_refused(gates) -> None:
    # The switch validator may refuse the grid or the missing levels first; either names the gate.
    with pytest.raises(ValidationError, match=r"is read only with|declares no levels"):
        ValidationConfigSchema(gates=gates)


def test_held_out_accelerations_load_under_the_gate() -> None:
    gates = ValidationConfigSchema(
        gates={"held_out_severity_eval": True, "held_out_accelerations": [12, 16.5]}
    ).gates
    assert gates.held_out_accelerations == [12.0, 16.5]


@pytest.mark.parametrize(
    ("gates", "match"),
    [
        ({"held_out_accelerations": [12.0]}, "held_out_accelerations is read only with"),
        ({"held_out_severity_eval": True, "held_out_accelerations": []}, "at least 1"),
        ({"held_out_severity_eval": True, "held_out_accelerations": [16, 12]}, "strictly"),
        ({"held_out_severity_eval": True, "held_out_accelerations": [12, 12]}, "strictly"),
        (
            {"held_out_severity_eval": True, "held_out_accelerations": [12, float("inf")]},
            "finite and positive",
        ),
        ({"held_out_severity_eval": True, "held_out_accelerations": [-2.0]}, "finite"),
    ],
    ids=["gate-off", "empty", "descending", "repeated", "infinite", "negative"],
)
def test_held_out_accelerations_of_the_wrong_shape_are_refused(gates, match) -> None:
    with pytest.raises(ValidationError, match=match):
        ValidationConfigSchema(gates=gates)


class TestDivergenceProjection:
    """`validation.scoring.divergence_projection`: typed, positive, closed."""

    def test_absent_by_default(self) -> None:
        assert ValidationConfigSchema().scoring.divergence_projection is None

    def test_the_weight_is_read(self) -> None:
        knob = ValidationConfigSchema(
            scoring={"divergence_projection": {"weight_mm2": 25.0}}
        ).scoring.divergence_projection
        assert knob.weight_mm2 == 25.0

    @pytest.mark.parametrize("block", [{}, {"weight_mm2": 0.0}, {"weight_mm2": 1.0, "steps": 5}])
    def test_a_missing_nonpositive_or_unknown_field_raises(self, block: dict) -> None:
        with pytest.raises(ValidationError):
            ValidationConfigSchema(scoring={"divergence_projection": block})


class TestTestTimeOptimization:
    """`validation.scoring.test_time_optimization`: typed, closed, exclusive with recorrupted_inference."""

    _OK: ClassVar[dict] = {"objective": "bloch_signal", "weight": 1.0, "steps": 5}

    def _scoring(self, **block):
        return ValidationConfigSchema(scoring={"test_time_optimization": block}).scoring

    def test_absent_by_default_and_read_when_declared(self) -> None:
        assert ValidationConfigSchema().scoring.test_time_optimization is None
        knob = self._scoring(**self._OK).test_time_optimization
        assert (knob.objective, knob.weight, knob.steps, knob.learning_rate) == (
            "bloch_signal", 1.0, 5, 0.01
        )

    @pytest.mark.parametrize(
        "patch",
        [
            {"objective": "divergence_free"},
            {"weight": 0.0},
            {"steps": 0},
            {"steps": 1001},
            {"learning_rate": 0.0},
            {"momentum": 0.9},
        ],
    )
    def test_an_unknown_or_out_of_range_value_raises(self, patch: dict) -> None:
        with pytest.raises(ValidationError):
            self._scoring(**{**self._OK, **patch})

    def test_the_two_scoring_estimators_are_exclusive(self) -> None:
        with pytest.raises(ValidationError, match="two scoring estimators"):
            ValidationConfigSchema(
                scoring={
                    "test_time_optimization": self._OK,
                    "recorrupted_inference": {"samples": 5},
                }
            )


class TestValidationDeviceprefetchKnob:
    def test_defaults_to_two(self) -> None:
        assert ValidationConfigSchema().loader.device_prefetch == 2

    @pytest.mark.parametrize("value", [0, 1, 4])
    def test_accepts_non_negative_ints(self, value) -> None:
        cfg = ValidationConfigSchema(loader={"device_prefetch": value})
        assert cfg.loader.device_prefetch == value

    @pytest.mark.parametrize("value", [-1, True, "2", 1.5])
    def test_refuses_everything_else(self, value) -> None:
        with pytest.raises(ValidationError, match="device_prefetch"):
            ValidationConfigSchema(loader={"device_prefetch": value})
