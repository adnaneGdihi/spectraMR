"""Schema-level pins for ``training.vae`` and the KL-annealing alias folding.

``training.vae`` was READ by ``models/losses/computers/unified_vae.py`` but never
DECLARED on ``TrainingStrategyConfigSchema``. Because that schema is
``extra='allow'``, the block was admitted as a raw ``dict`` and every
``getattr(training.vae, "kl_beta_end", None)`` in the resolver returned ``None``
— a knob that validated clean and was never read (pitfall #15).

Independently, the 26 experiment YAMLs carrying the block spell the knobs
``enable_kl_annealing`` / ``kl_anneal_start`` / ``kl_anneal_end`` while the
schema and resolver spell them ``anneal_kl_beta`` / ``kl_beta_start`` /
``kl_beta_end``. ``AliasChoices`` folds both spellings onto one canonical field
so the KL weight keeps a single resolver (pitfall #13b).

Behavioural coverage of the resolved weight lives in
``tests/unit/models/losses/computers/test_unified_vae.py::TestKLAnnealNamingSchism``.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.base import (
    LatentTrainingConfigSchema,
    TrainingStrategyConfigSchema,
)
from spectramr.config.settings import TrainingSettings
from spectramr.domain.exceptions import ConfigurationError

REPO = Path(__file__).resolve().parents[5]

# The literal block shipped by the experiment YAMLs.
_YAML_SPELLING = {
    "enable_kl_annealing": True,
    "kl_anneal_start": 0.0,
    "kl_anneal_end": 1.0,
    "kl_anneal_steps": 10_000,
}


class TestTrainingVaeIsDeclared:
    """`training.vae` must validate into a model, never fall through to a dict."""

    def test_vae_block_is_not_a_raw_dict(self):
        training = TrainingStrategyConfigSchema(training_mode="vae", vae=dict(_YAML_SPELLING))
        assert isinstance(training.vae, LatentTrainingConfigSchema)
        # The pre-fix shape: a dict, against which getattr silently yields None.
        assert not isinstance(training.vae, dict)
        assert getattr(training.vae, "kl_beta_end", None) is not None

    def test_vae_defaults_to_none_when_absent(self):
        training = TrainingStrategyConfigSchema(training_mode="vae")
        assert training.vae is None

    def test_vae_and_latent_are_independent_blocks(self):
        training = TrainingStrategyConfigSchema(
            training_mode="vae",
            vae={"kl_anneal_end": 0.25},
            latent={"kl_beta_end": 0.75},
        )
        assert training.vae.kl_beta_end == pytest.approx(0.25)
        assert training.latent.kl_beta_end == pytest.approx(0.75)


class TestTrainingQualityMatchingIsDeclared:
    """`training.quality_matching` must validate into a model, never a raw dict.

    Same trap as `training.vae` above: this schema is ``extra='allow'``, so an
    unmounted block would be admitted as a dict and every attribute read would
    silently yield ``None`` -- a config that validates clean and does nothing.
    """

    def test_quality_matching_block_is_not_a_raw_dict(self):
        from spectramr.config.schemas.training.quality_matching import (
            QualityMatchingConfig,
        )

        training = TrainingStrategyConfigSchema(
            training_mode="quality_matching",
            quality_matching={
                "axes": ["complex_gaussian"],
                "target": {
                    "source": "literal",
                    "attributes": ["tenengrad_variance"],
                    "override": {"tenengrad_variance": 0.01},
                },
                # Not a geometry test: a literal target with match_spacing on would
                # need an explicit spacing_mm.
                "match_spacing": False,
            },
        )
        assert isinstance(training.quality_matching, QualityMatchingConfig)
        assert not isinstance(training.quality_matching, dict)
        assert getattr(training.quality_matching, "min_gap_closed", None) is not None

    def test_quality_matching_defaults_to_none_when_absent(self):
        training = TrainingStrategyConfigSchema(training_mode="quality_matching")
        assert training.quality_matching is None


class TestKLAnnealAliases:
    """Both spellings populate one canonical field."""

    @pytest.mark.parametrize(
        ("alias", "canonical", "value"),
        [
            ("enable_kl_annealing", "anneal_kl_beta", True),
            ("kl_anneal_start", "kl_beta_start", 0.2),
            ("kl_anneal_end", "kl_beta_end", 0.8),
        ],
    )
    def test_yaml_alias_populates_canonical_field(self, alias, canonical, value):
        cfg = LatentTrainingConfigSchema(**{alias: value})
        assert getattr(cfg, canonical) == value

    @pytest.mark.parametrize(
        ("canonical", "value"),
        [("anneal_kl_beta", True), ("kl_beta_start", 0.2), ("kl_beta_end", 0.8)],
    )
    def test_canonical_name_still_populates(self, canonical, value):
        """populate_by_name=True -- adding aliases must not break existing YAML."""
        cfg = LatentTrainingConfigSchema(**{canonical: value})
        assert getattr(cfg, canonical) == value

    def test_full_yaml_block_resolves_every_knob(self):
        cfg = LatentTrainingConfigSchema(**_YAML_SPELLING)
        assert cfg.anneal_kl_beta is True
        assert cfg.kl_beta_start == pytest.approx(0.0)
        assert cfg.kl_beta_end == pytest.approx(1.0)
        assert cfg.kl_anneal_steps == 10_000

    def test_schema_stays_frozen(self):
        """CLAUDE.md non-negotiable #1 -- config is immutable."""
        cfg = LatentTrainingConfigSchema(**_YAML_SPELLING)
        with pytest.raises((TypeError, ValueError)):
            cfg.kl_beta_end = 0.5


class TestOutputDirIsAuthoritative:
    def test_a_real_arm_keeps_the_output_dir_its_yaml_declares(self) -> None:
        """Resolved through the real loader, not a hand-built stand-in.

        A hand-built schema is a second resolver; this repo has repeatedly had
        one agree with the first until it didn't. `artifacts:` is declared by
        527 tracked arms, so if anything ever consumed it, an arm is where the
        divergence would show.
        """
        import yaml

        arm = REPO / "experiments/inprogress/workflow_baselines/b1_structural_recon_m4raw.yaml"
        if not arm.is_file():
            pytest.skip(f"{arm} not present")
        declared = (yaml.safe_load(arm.read_text()).get("training") or {}).get("output_dir")
        if declared is None:
            pytest.skip("arm does not declare training.output_dir")
        settings = TrainingSettings.from_yaml(str(arm))
        assert settings.training.output_dir == declared


class TestDiffusionBetaFieldsAreDeclared:
    """#799: the class ``training.diffusion`` mounts must carry the beta pair.

    ``DiffusionTrainingStrategy.__init__`` forwards
    ``training.diffusion.beta_start`` / ``beta_end`` to the noise scheduler
    unconditionally. They were declared only on ``TrainingConfigDiffusion``,
    which no arm mounts; ``DiffusionTrainingConfigSchema`` is ``extra='allow'``,
    so an arm that spelled them in YAML worked and every arm that did not raised
    ``AttributeError`` at construction. Only 30 arms in the corpus spell them.
    """

    def test_beta_pair_is_readable_without_being_declared(self) -> None:
        from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

        config = DiffusionTrainingConfigSchema()

        assert config.beta_start == 0.0001
        assert config.beta_end == 0.02

    def test_declared_values_survive(self) -> None:
        from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

        config = DiffusionTrainingConfigSchema(beta_start=1.0e-6, beta_end=0.01)

        assert config.beta_start == 1.0e-6
        assert config.beta_end == 0.01


class TestUniversalTrainingKeysAreDeclared:
    """The three universal `training:` keys that are READ are now fields.

    They previously arrived through `extra="allow"`, so they carried no type and
    the execution ledger classified them as untyped extras — including
    `training_mode`, the key 49 call sites dispatch the whole paradigm on.
    """

    READ_AND_DECLARED = ("training_mode", "input_domain", "output_domain")

    #: Equally universal, and deliberately NOT declared: nothing in `src/` reads
    #: them. Declaring a knob nothing consumes is exactly what non-negotiable #8
    #: forbids, and it would silence the audit for 20 arms running at a batch
    #: size they never asked for and 84 at an AMP setting they never asked for.
    #: Their fix is a fold onto the canonical path, which changes what those
    #: arms compute — issue #887. `enable_mixed_precision` stays absent here
    #: after the 2026-09-03 `inprogress/` drain: the `no_dead_precision_flag`
    #: witness reports the spelling until the other trees drain and a `raise`
    #: rename record can retire it.
    UNREAD_AND_DELIBERATELY_ABSENT = (
        "batch_size",
        "num_workers",
        "max_steps",
        "enable_mixed_precision",
        "enable_gradient_checkpointing",
    )

    def test_the_read_keys_are_declared_fields(self) -> None:
        from spectramr.config.schemas.training.base import (
            TrainingStrategyConfigSchema,
        )

        for key in self.READ_AND_DECLARED:
            assert key in TrainingStrategyConfigSchema.model_fields, (
                f"{key} is read by src/ but arrives as an untyped extra"
            )

    def test_the_unread_keys_stay_undeclared(self) -> None:
        """A field for a knob nothing reads advertises a lie (#8, #887)."""
        from spectramr.config.schemas.training.base import (
            TrainingStrategyConfigSchema,
        )

        wrongly_declared = [
            k
            for k in self.UNREAD_AND_DELIBERATELY_ABSENT
            if k in TrainingStrategyConfigSchema.model_fields
        ]
        assert not wrongly_declared, (
            f"{wrongly_declared} have zero readers in src/; declaring them "
            "makes the audit go quiet without making the knob work. Wire a "
            "reader or fold them onto the canonical path first (#887)."
        )

    def test_output_domain_feature_is_accepted(self) -> None:
        """`SignalDomain` has no `feature` member but 471 corpus arms declare
        it, so this field must NOT be typed as that enum."""
        from spectramr.config.schemas.training.base import (
            TrainingStrategyConfigSchema,
        )

        cfg = TrainingStrategyConfigSchema(output_domain="feature")
        assert cfg.output_domain == "feature"

    def test_declaring_them_does_not_change_what_readers_see(self) -> None:
        from spectramr.config.schemas.training.base import (
            TrainingStrategyConfigSchema,
        )

        cfg = TrainingStrategyConfigSchema(training_mode="diffusion", input_domain="kspace")
        assert cfg.training_mode == "diffusion"
        assert cfg.input_domain == "kspace"
        assert cfg.output_domain is None


_GRAPH_COLD = (
    "spectramr.infrastructure.training.strategies.graph_cold_diffusion_strategy."
    "GraphColdDiffusionStrategy"
)


class TestRicianColdDiffusionKnobs:
    """``degradation: rician`` + its sigma and the validation level are GraphCold-only."""

    def test_rician_needs_its_noise_ceiling(self) -> None:
        from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

        with pytest.raises(ValueError, match="needs rician_sigma_max"):
            DiffusionTrainingConfigSchema(degradation="rician")

    def test_a_noise_ceiling_without_rician_is_refused(self) -> None:
        from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

        with pytest.raises(ValueError, match="read only with degradation: rician"):
            DiffusionTrainingConfigSchema(degradation="kspace_mask", rician_sigma_max=0.1)

    def test_the_validation_level_must_sit_on_the_schedule(self) -> None:
        from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

        with pytest.raises(ValueError, match="must be < timesteps"):
            DiffusionTrainingConfigSchema(timesteps=10, validation_timestep=10)

    def test_the_graph_cold_strategy_accepts_them(self) -> None:
        block = {"degradation": "rician", "rician_sigma_max": 0.2, "validation_timestep": 3}
        cfg = TrainingStrategyConfigSchema(strategy_class=_GRAPH_COLD, diffusion=block)
        assert cfg.diffusion.rician_sigma_max == 0.2
        assert cfg.diffusion.validation_timestep == 3

    @pytest.mark.parametrize(
        "block",
        [
            {"degradation": "rician", "rician_sigma_max": 0.2},
            {"validation_timestep": 3},
        ],
    )
    def test_any_other_strategy_is_refused(self, block) -> None:
        other = "spectramr.infrastructure.training.strategies.diffusion.DiffusionTrainingStrategy"
        with pytest.raises(ValueError, match="read only by GraphColdDiffusionStrategy"):
            TrainingStrategyConfigSchema(strategy_class=other, diffusion=block)

    def test_a_declared_kspace_mask_is_refused_elsewhere(self) -> None:
        other = "spectramr.infrastructure.training.strategies.diffusion.DiffusionTrainingStrategy"
        with pytest.raises(ValueError, match="read only by GraphColdDiffusionStrategy"):
            TrainingStrategyConfigSchema(strategy_class=other, diffusion={"degradation": "kspace_mask"})

    def test_an_unset_degradation_is_legal_everywhere(self) -> None:
        other = "spectramr.infrastructure.training.strategies.diffusion.DiffusionTrainingStrategy"
        cfg = TrainingStrategyConfigSchema(strategy_class=other, diffusion={"timesteps": 10})
        assert cfg.diffusion.degradation is None

    @pytest.mark.parametrize("degradation", ["physical", "gaussian_blur", "kspace_undersample"])
    def test_a_forward_process_only_graphcold_builds_is_refused_elsewhere(self, degradation) -> None:
        other = "spectramr.infrastructure.training.strategies.diffusion.DiffusionTrainingStrategy"
        with pytest.raises(ValueError, match="read only by GraphColdDiffusionStrategy"):
            TrainingStrategyConfigSchema(strategy_class=other, diffusion={"degradation": degradation})

    def test_a_forward_process_is_accepted_by_graphcold(self) -> None:
        cfg = TrainingStrategyConfigSchema(
            strategy_class=_GRAPH_COLD, diffusion={"degradation": "kspace_mask"}
        )
        assert cfg.diffusion.degradation == "kspace_mask"


def test_validate_only_is_a_declared_bool_not_an_allowed_extra() -> None:
    """``training.validate_only`` is typed, so a non-bool spelling fails at load."""
    assert TrainingStrategyConfigSchema().validate_only is False
    assert TrainingStrategyConfigSchema(validate_only=True).validate_only is True
    with pytest.raises(ValueError):
        TrainingStrategyConfigSchema(validate_only="sometimes")


class TestOutputRangeClampIsOptIn:
    def test_the_clamp_is_off_unless_declared(self) -> None:
        from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

        assert DiffusionTrainingConfigSchema.model_fields["enforce_output_range"].default is False


class TestCudnnEnabledIsDeclared:
    """`training.enable_cudnn` is a typed field on the live `training` mount."""

    def test_default_is_true(self) -> None:
        assert TrainingStrategyConfigSchema().enable_cudnn is True

    def test_false_is_accepted(self) -> None:
        cfg = TrainingStrategyConfigSchema(enable_cudnn=False)
        assert cfg.enable_cudnn is False
        assert "enable_cudnn" not in (cfg.model_extra or {})

    def test_non_bool_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            TrainingStrategyConfigSchema(enable_cudnn="not-a-bool")


class TestDeterministicIsDeclared:
    """`training.deterministic` is a typed field on the live `training` mount."""

    def test_default_is_warn(self) -> None:
        assert TrainingStrategyConfigSchema().deterministic == "off"

    def test_legacy_boolean_is_rejected(self) -> None:
        # The corpus was migrated; the schema no longer maps booleans.
        with pytest.raises(ConfigurationError, match=r"training\.deterministic: false.*\"off\""):
            TrainingStrategyConfigSchema(deterministic=False)

    def test_enum_value_is_a_declared_field(self) -> None:
        cfg = TrainingStrategyConfigSchema(deterministic="off")
        assert cfg.deterministic == "off"
        assert "deterministic" not in (cfg.model_extra or {})

    @pytest.mark.parametrize("value", ["maybe", 2, [True]])
    def test_unknown_value_is_rejected(self, value) -> None:
        with pytest.raises(ValidationError):
            TrainingStrategyConfigSchema(deterministic=value)


@pytest.mark.parametrize("block", ["tto", "spectra_tta", "operator_id", "meta_learning"])
def test_typed_sub_block_rejects_a_typo_at_load(block) -> None:
    with pytest.raises(ValidationError, match="a_typo_no_schema_declares"):
        TrainingStrategyConfigSchema(**{block: {"a_typo_no_schema_declares": 1}})


def test_typed_sub_block_arrives_as_its_config_class() -> None:
    from spectramr.config.schemas.training.tto import TTOConfig

    assert TrainingStrategyConfigSchema(tto={"lambda_tv": 0.5}).tto == TTOConfig(lambda_tv=0.5)


def test_multi_parameter_universal_is_read_into_its_schema():
    from spectramr.config.schemas.training.base import MultiParameterTrainingConfigSchema

    read = MultiParameterTrainingConfigSchema(universal={"synthesis": {"weight": 2.0}})
    assert read.universal is not None and read.universal.synthesis is not None
    assert read.universal.synthesis.weight == 2.0
    assert MultiParameterTrainingConfigSchema().universal is None
    assert MultiParameterTrainingConfigSchema().partial_truth is False
