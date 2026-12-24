class TestDeterministicKnobDefault:
    """``training.deterministic`` defaults to off (2026-06 determinism SSOT; the enum replaced the boolean).

    The canonical train path has always FORCED full determinism (a hardcoded
    cudnn override in ``main.py``), while the schema default said ``False`` —
    so the knob was a pitfall-#15 silent no-op. Wiring the knob preserves the
    forced behaviour by flipping the default to True; setting ``False`` in
    YAML is now an honoured opt-out for speed.
    """

    def test_deterministic_defaults_off(self):
        from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

        assert TrainingStrategyConfigSchema.model_fields["deterministic"].default == "off"
