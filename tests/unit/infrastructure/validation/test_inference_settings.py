"""``resolve_inference_settings``: the run's resolved config beside the checkpoint wins (#1379)."""

import pytest

from spectramr.infrastructure.validation.inference_settings import (
    _describe_inference_source,
    resolve_inference_settings,
)


class TestResolveInferenceSettings:
    @staticmethod
    def _reference_yaml():
        import pathlib

        import spectramr.config.schemas as _schemas

        return pathlib.Path(_schemas.__file__).parent / "templates" / "v1.0_reference.yaml"

    @staticmethod
    def _run_dir_with_artifact(tmp_path, yaml_path):
        from spectramr.config.settings import TrainingSettings
        from spectramr.infrastructure.validation.resolved_config_writer import (
            write_resolved_config,
        )

        run = tmp_path / "run"
        run.mkdir()
        write_resolved_config(run, TrainingSettings.from_yaml(str(yaml_path)), run_id="t")
        ckpt = run / "best.pt"
        ckpt.write_bytes(b"")
        return ckpt

    def test_artifact_beside_the_checkpoint_wins_over_the_yaml(self, tmp_path):
        yaml_path = self._reference_yaml()
        ckpt = self._run_dir_with_artifact(tmp_path, yaml_path)
        settings, source = resolve_inference_settings(yaml_path, ckpt)
        assert source["kind"] == "resolved_config" and source["path"].endswith(
            "resolved_config.json"
        )
        assert "diverging_blocks" not in source
        assert settings.model.model_type

    def test_from_yaml_forces_the_yaml(self, tmp_path):
        yaml_path = self._reference_yaml()
        ckpt = self._run_dir_with_artifact(tmp_path, yaml_path)
        _, source = resolve_inference_settings(yaml_path, ckpt, from_yaml=True)
        assert source["kind"] == "yaml" and source["resolved_config"] is not None

    def test_neither_source_raises_with_guidance(self, tmp_path):
        ckpt = tmp_path / "best.pt"
        ckpt.write_bytes(b"")
        with pytest.raises(FileNotFoundError, match=r"resolved_config\.json"):
            resolve_inference_settings(None, ckpt)
        with pytest.raises(FileNotFoundError, match="--from-yaml was set"):
            resolve_inference_settings(None, ckpt, from_yaml=True)

    def test_a_disagreeing_yaml_is_reported_not_used(self, tmp_path, caplog):
        import logging

        import yaml as _yaml

        yaml_path = self._reference_yaml()
        ckpt = self._run_dir_with_artifact(tmp_path, yaml_path)
        doc = _yaml.safe_load(yaml_path.read_text())
        doc["optimization"]["optimizer"]["learning_rate"] = 0.31337
        other = tmp_path / "other.yaml"
        other.write_text(_yaml.safe_dump(doc, sort_keys=False))
        with caplog.at_level(logging.WARNING):
            settings, source = resolve_inference_settings(other, ckpt)
        assert source["kind"] == "resolved_config"
        assert "optimization" in source["diverging_blocks"]
        assert settings.optimization.optimizer.learning_rate != 0.31337
        assert any("disagree" in r.message for r in caplog.records)

    def test_an_artifact_without_the_declared_block_yields_to_the_yaml(self, tmp_path, caplog):
        """Every run directory written before the block: the documented
        ``infer --config`` command keeps working, and the source says why."""
        import json
        import logging

        run = tmp_path / "run"
        run.mkdir()
        (run / "resolved_config.json").write_text(
            json.dumps({"model": {"model_type": "unet"}, "_ledger": {}})
        )
        ckpt = run / "best.pt"
        ckpt.write_bytes(b"")
        yaml_path = self._reference_yaml()
        with caplog.at_level(logging.WARNING):
            settings, source = resolve_inference_settings(yaml_path, ckpt)
        assert source["kind"] == "yaml" and source["resolved_config_predates_declared"] is True
        assert settings.model.model_type
        assert any("predates" in r.message for r in caplog.records)
        assert (
            _describe_inference_source(yaml_path, ckpt, False)["resolved_config_predates_declared"]
            is True
        )
        with pytest.raises(FileNotFoundError, match="predates"):
            resolve_inference_settings(None, ckpt)

    def test_a_yaml_beside_the_artifact_adds_nothing_to_the_ledger(self, tmp_path):
        """The YAML is loaded only to diff it; its records used to land in the run's ledger."""
        from spectramr.config.settings import TrainingSettings
        from spectramr.core.execution_ledger import ExecutionLedger

        yaml_path = self._reference_yaml()
        ckpt = self._run_dir_with_artifact(tmp_path, yaml_path)
        counts = []
        try:
            for config_path in (None, yaml_path):
                ledger = ExecutionLedger.begin_run(source="infer")
                resolve_inference_settings(config_path, ckpt)
                counts.append((len(ledger.substitutions), ledger.defaults_injected))
            # Sensitivity: the YAML load on its own does record, so a leak would show.
            ledger = ExecutionLedger.begin_run(source="yaml")
            TrainingSettings.from_yaml(str(yaml_path))
            assert ledger.defaults_injected > 0
        finally:
            ExecutionLedger.reset()
        assert counts[1] == counts[0]


class TestLegacyCheckpointTimesteps:
    """``--legacy-checkpoint-timesteps T`` lands in ``model_kwargs`` through ``apply_overrides``."""

    @staticmethod
    def _ckpt(tmp_path, model_kwargs, diffusion_timesteps="keep"):
        import yaml

        raw = yaml.safe_load(TestResolveInferenceSettings._reference_yaml().read_text())
        raw["model"]["model_kwargs"] = model_kwargs
        if diffusion_timesteps is None:
            raw["training"].pop("diffusion")
        elif diffusion_timesteps != "keep":
            raw["training"]["diffusion"]["timesteps"] = diffusion_timesteps
        path = tmp_path / "arm.yaml"
        path.write_text(yaml.safe_dump(raw))
        return path, TestResolveInferenceSettings._run_dir_with_artifact(tmp_path, path)

    def test_the_assertion_reaches_model_kwargs_typed_and_is_recorded(self, tmp_path):
        yaml_path, ckpt = self._ckpt(tmp_path, {"timesteps": 29}, 29)
        settings, source = resolve_inference_settings(
            yaml_path, ckpt, legacy_checkpoint_timesteps=29
        )
        value = settings.model.model_kwargs["legacy_checkpoint_timesteps"]
        assert type(value) is int and value == 29
        assert source["legacy_checkpoint_timesteps"] == 29
        assert _describe_inference_source(yaml_path, ckpt, False, 29)["legacy_checkpoint_timesteps"] == 29

    def test_absent_flag_changes_nothing(self, tmp_path):
        yaml_path, ckpt = self._ckpt(tmp_path, {"timesteps": 29}, 29)
        settings, source = resolve_inference_settings(yaml_path, ckpt)
        assert "legacy_checkpoint_timesteps" not in settings.model.model_kwargs
        assert "legacy_checkpoint_timesteps" not in source

    @pytest.mark.parametrize(
        ("kwargs", "diffusion_timesteps", "match"),
        [
            ({"timesteps": 35}, 35, "declares T=35"),  # an equal copy is absorbed into its owner
            ({}, 1000, "declares T=1000"),  # the owner, training.diffusion.timesteps
            ({}, None, "declare no timesteps"),
        ],
    )
    def test_another_ladder_or_no_ladder_raises(self, tmp_path, kwargs, diffusion_timesteps, match):
        from spectramr.domain.exceptions import ConfigurationError

        yaml_path, ckpt = self._ckpt(tmp_path, kwargs, diffusion_timesteps)
        with pytest.raises(ConfigurationError, match=match):
            resolve_inference_settings(yaml_path, ckpt, legacy_checkpoint_timesteps=29)

    def test_a_copy_that_disagrees_with_its_owner_is_refused_at_rebuild(self, tmp_path):
        """The snapshot's model_kwargs copy (35) and training.diffusion.timesteps (1000) disagree."""
        yaml_path, ckpt = self._ckpt(tmp_path, {"timesteps": 35}, 1000)
        with pytest.raises(ValueError, match="the snapshot cannot say which one the run used"):
            resolve_inference_settings(yaml_path, ckpt, legacy_checkpoint_timesteps=29)

    def test_the_owner_alone_carries_the_ladder(self, tmp_path):
        """An arm without the model_kwargs copy is checked against training.diffusion.timesteps."""
        yaml_path, ckpt = self._ckpt(tmp_path, {}, 29)
        settings, _ = resolve_inference_settings(yaml_path, ckpt, legacy_checkpoint_timesteps=29)
        assert settings.model.model_kwargs["legacy_checkpoint_timesteps"] == 29

    @pytest.mark.parametrize("value", [0, -1, True, 29.0, "29"])
    def test_an_invalid_value_is_rejected_by_the_validator(self, value):
        from spectramr.infrastructure.validation.inference_settings import legacy_override_defects

        assert legacy_override_defects({"model": {"model_kwargs": {"timesteps": 29}}}, value)


class TestPeGapRule:
    """``--pe-gap-rule R`` lands in ``model_kwargs`` and is refused where no pe_gap plane is built."""

    @staticmethod
    def _ckpt(tmp_path, model_type, model_kwargs=None):
        import yaml

        raw = yaml.safe_load(TestResolveInferenceSettings._reference_yaml().read_text())
        raw["model"]["model_type"] = model_type
        raw["model"]["model_kwargs"] = model_kwargs or {}
        path = tmp_path / "arm.yaml"
        path.write_text(yaml.safe_dump(raw))
        return path, TestResolveInferenceSettings._run_dir_with_artifact(tmp_path, path)

    def test_the_rule_reaches_model_kwargs_and_is_recorded(self, tmp_path):
        yaml_path, ckpt = self._ckpt(tmp_path, "kspace_cold_diffusion")
        settings, source = resolve_inference_settings(yaml_path, ckpt, pe_gap_rule="column")
        assert settings.model.model_kwargs["kspace_pe_gap_rule"] == "column"
        assert source["pe_gap_rule"] == "column"
        described = _describe_inference_source(yaml_path, ckpt, False, None, "column")
        assert described["pe_gap_rule"] == "column"

    def test_absent_flag_changes_nothing(self, tmp_path):
        yaml_path, ckpt = self._ckpt(tmp_path, "kspace_cold_diffusion")
        settings, source = resolve_inference_settings(yaml_path, ckpt)
        assert "kspace_pe_gap_rule" not in settings.model.model_kwargs
        assert "pe_gap_rule" not in source

    @pytest.mark.parametrize(
        ("model_type", "model_kwargs"),
        [
            ("standard_unet", {}),
            ("kspace_cold_diffusion", {"kspace_geometry_planes": ["support", "acquired"]}),
        ],
    )
    def test_an_arm_without_a_pe_gap_plane_raises(self, tmp_path, model_type, model_kwargs):
        from spectramr.domain.exceptions import ConfigurationError

        yaml_path, ckpt = self._ckpt(tmp_path, model_type, model_kwargs)
        with pytest.raises(ConfigurationError, match=r"--pe-gap-rule column: .*no pe_gap plane"):
            resolve_inference_settings(yaml_path, ckpt, pe_gap_rule="column")

    def test_an_unknown_rule_is_rejected_by_the_validator(self):
        from spectramr.infrastructure.validation.inference_settings import pe_gap_override_defects

        assert pe_gap_override_defects("kspace_cold_diffusion", {}, "row")
        assert pe_gap_override_defects("kspace_cold_diffusion", {}, "column") == []


class TestReverseOverride:
    """``--reverse-mode`` / ``--reverse-observed-input`` land in ``model_kwargs`` and the source."""

    @staticmethod
    def _ckpt(tmp_path, model_type="kspace_cold_diffusion"):
        import yaml

        raw = yaml.safe_load(TestResolveInferenceSettings._reference_yaml().read_text())
        raw["model"]["model_type"] = model_type
        raw["model"]["model_kwargs"] = {}
        raw.setdefault("physics", {}).setdefault("data_consistency", {})["method"] = "noise_adaptive"
        raw["training"]["diffusion"]["sampler"] = "cold_mri"
        path = tmp_path / "arm.yaml"
        path.write_text(yaml.safe_dump(raw))
        return path, TestResolveInferenceSettings._run_dir_with_artifact(tmp_path, path)

    def test_both_flags_reach_model_kwargs_and_are_recorded(self, tmp_path):
        yaml_path, ckpt = self._ckpt(tmp_path)
        settings, source = resolve_inference_settings(
            yaml_path,
            ckpt,
            reverse_mode="replace_freeze_dc_t0",
            reverse_observed_input="measurement",
        )
        kwargs = settings.model.model_kwargs
        assert kwargs["reverse_sampling_mode"] == "replace_freeze_dc_t0"
        assert kwargs["reverse_observed_input"] == "measurement"
        expected = {
            "reverse_sampling_mode": "replace_freeze_dc_t0",
            "reverse_observed_input": "measurement",
        }
        assert {k: source[k] for k in expected} == expected
        described = _describe_inference_source(
            yaml_path, ckpt, False, None, None, "replace_freeze_dc_t0", "measurement"
        )
        assert {k: described[k] for k in expected} == expected

    def test_absent_flags_change_nothing(self, tmp_path):
        yaml_path, ckpt = self._ckpt(tmp_path)
        settings, source = resolve_inference_settings(yaml_path, ckpt)
        assert "reverse_sampling_mode" not in settings.model.model_kwargs
        assert "reverse_sampling_mode" not in source and "reverse_observed_input" not in source

    def test_infer_and_predict_refuse_a_multi_step_loop_on_a_score_prior(self, tmp_path):
        """Planted: the resolver infer/predict share runs the score-prior rule on the override."""
        import yaml

        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.models.generators.backbone_capabilities import score_prior_backbones

        yaml_path, ckpt = self._ckpt(tmp_path)
        raw = yaml.safe_load(yaml_path.read_text())
        raw["model"]["model_kwargs"]["backbone"] = {"type": sorted(score_prior_backbones())[0]}
        yaml_path.write_text(yaml.safe_dump(raw))
        with pytest.raises(ConfigurationError, match="single_call_dc"):
            resolve_inference_settings(
                yaml_path, ckpt, from_yaml=True, reverse_mode="replace_freeze_dc"
            )

    def test_an_illegal_combination_raises_before_any_model_loads(self, tmp_path):
        from spectramr.domain.exceptions import ConfigurationError

        yaml_path, ckpt = self._ckpt(tmp_path)
        with pytest.raises(ConfigurationError, match="is read only by"):
            resolve_inference_settings(
                yaml_path, ckpt, reverse_mode="single_call_dc", reverse_observed_input="measurement"
            )


def _tiny_generator(**extra):
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    return KSpaceColdDiffusionGenerator(
        in_channels=2, out_channels=2, base_channels=8, num_layers=2, attention_type="none",
        backbone={"type": "complex_unet"}, force_pure_kspace=True, timesteps=29, sampling_steps=29,
        **extra,
    )


def test_the_reverse_override_reaches_the_generator_s_resolved_loop(tmp_path):
    """Reachability: the overridden kwargs are what the generator's sampler is configured from."""
    yaml_path, ckpt = TestReverseOverride._ckpt(tmp_path)
    settings, _ = resolve_inference_settings(
        yaml_path, ckpt, reverse_mode="replace_freeze_dc_t0", reverse_observed_input="measurement"
    )
    kwargs = settings.model.model_kwargs
    gen = _tiny_generator(
        dc_method=settings.physics.data_consistency.method,
        kspace_log_scaled=False,
        reverse_sampling_mode=kwargs["reverse_sampling_mode"],
        reverse_observed_input=kwargs["reverse_observed_input"],
        train_identity_rung=True,  # the terminal call at t=0 needs the schedule open at 0
    )
    assert gen._reverse_mode == "replace_freeze_dc_t0"
    assert gen._reverse_physics.observed_input == "measurement"


def test_the_resolved_kwarg_lets_an_unstamped_checkpoint_load(tmp_path):
    """Unstamped + no flag: the guard names the flag; with the flag's kwarg it loads."""
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.models.generators.kspace_horizon_stamp import HORIZON_KEY

    yaml_path, ckpt = TestLegacyCheckpointTimesteps._ckpt(tmp_path, {"timesteps": 29}, 29)
    settings, _ = resolve_inference_settings(yaml_path, ckpt, legacy_checkpoint_timesteps=29)
    state = _tiny_generator().state_dict()
    del state[HORIZON_KEY]
    with pytest.raises(ConfigurationError, match="--legacy-checkpoint-timesteps 29"):
        _tiny_generator().load_state_dict(dict(state))
    asserted = settings.model.model_kwargs["legacy_checkpoint_timesteps"]
    model = _tiny_generator(legacy_checkpoint_timesteps=asserted)
    model.load_state_dict(dict(state))
    assert int(model.state_dict()[HORIZON_KEY]) == 29


def test_a_stamped_checkpoint_from_another_ladder_still_raises_under_the_flag():
    from spectramr.domain.exceptions import ConfigurationError

    stamped_35 = _tiny_generator().state_dict()
    stamped_35["diffusion_num_timesteps"].fill_(35)
    with pytest.raises(ConfigurationError, match="T=35 ladder"):
        _tiny_generator(legacy_checkpoint_timesteps=29).load_state_dict(stamped_35)
    _tiny_generator(legacy_checkpoint_timesteps=29).load_state_dict(_tiny_generator().state_dict())
