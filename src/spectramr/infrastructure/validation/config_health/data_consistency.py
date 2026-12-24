"""DC knobs inert, DC method physics."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.model_kwarg_claims import settings_states_readership
from spectramr.infrastructure.physics.dc_settings import inert_dc_knobs, resolve_effective_dc
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult

#: Why the legacy inert-knob check stands down for a class stating its readership.
_WITNESS_REPORTS_IT = (
    "the model class declares a closed kwargs_params, so the "
    "model_kwargs_reach_the_constructor witness reports its DC-inert knobs."
)


class DataConsistencyHealthChecks:
    """DC knobs inert, DC method physics."""

    def check_dc_knobs_inert_by_method(self, config: TrainingSettings) -> HealthCheckResult:
        """DC knobs this arm declares that its resolved ``dc_method`` cannot read.

        Stands down for a model class that declares a closed ``kwargs_params``: the
        ``model_kwargs_reach_the_constructor`` witness reports those knobs as INERT fates.

        The fate's static UNREAD read answers only for parameters a constructor never
        mentions, so it cannot see a knob that is inert **by method**. This is the report.

        ``dc_weight`` is not a universal blend fraction. It is ``lambda_init``
        for :class:`SoftDataConsistency`, ``beta`` for
        :class:`NoiseAdaptiveDataConsistency`, ``hf_lambda`` for
        :class:`TargetAwareFSDC` and ``weight`` for
        :class:`SimpleDataConsistency`. :class:`HardDataConsistency` takes **no
        weight argument**: its blend is ``(1 - m) * recon + m * obs``, which is
        weight 1.0 by construction. The reverse path agrees -- ``p_sample`` and
        ``_apply_observed_dc`` branch on ``dc_method == "hard"`` before reaching
        the ``dc_weight`` term -- so a declared weight is inert under ``hard`` at
        training *and* at sampling.

        The fix is therefore to **delete the key**, never to make hard DC honour
        it; honouring it would silently convert hard DC into soft DC.

        Only values differing from the schema default are reported. Every
        declared Pydantic field is emitted by ``model_dump``, so a presence test
        would be a tautology, and a defaulted value is not a choice the author
        made.

        **Advisory, and the corpus IS counted.** Census 2026-08-26 over all 647
        arms under ``experiments/inprogress`` (647 loaded, 0 unloadable):
        **54 arms (8.3%) declare a DC knob their method cannot read** -- all 54
        are ``dc_weight``, across 2 cohorts (``kspace_filling`` 53,
        ``cold_diffusion`` 1), at values 0.5 and 0.3. 133 arms resolve to
        ``dc_method: hard``, so the other 79 declare the default 1.0 and are
        correctly silent. No arm declares an inert noise knob: the two that set
        non-default noise levels resolve to a method that falls through to
        ``SimpleDataConsistency``, which accepts them.

        A ``warning`` exits 2 under the strict smoke wrapper (pitfall #10), so
        raising severity now would take down 54 arms for a defect none of them
        introduced. Ratchet to ``warning`` once that corpus reaches zero.
        """
        check_name = "dc_knobs_inert_by_method"
        if settings_states_readership(config):
            return HealthCheckResult(
                passed=True,
                check_name=check_name,
                message=_WITNESS_REPORTS_IT,
                severity="info",
            )
        findings = inert_dc_knobs(config)
        if not findings:
            return HealthCheckResult(
                passed=True,
                check_name=check_name,
                message="no declared DC knob is inert under the resolved dc_method.",
                severity="info",
            )

        resolved = resolve_effective_dc(config)
        detail = " / ".join(
            f"{knob}={value!r} is inert ({reason})" for knob, value, reason in findings
        )
        return HealthCheckResult(
            passed=True,  # advisory while the 54-arm corpus is non-zero
            check_name=check_name,
            message=(
                f"{detail}. The value is stamped into provenance and reads as a "
                f"chosen experimental variable, but changes nothing."
            ),
            severity="info",
            category="physics_contract",
            yaml_keys=[f"physics.data_consistency.{k}" for k, _, _ in findings],
            fix_hint=(
                f"Delete the key. Do NOT expect dc_method={resolved.method!r} to "
                f"apply it -- hard DC replaces the acquired bins rather than "
                f"blending toward them, so weight 1.0 is structural. Use "
                f"dc_method: soft (or noise_adaptive / target_aware_fsdc) if a "
                f"tunable trust temperature is what the arm actually wants."
            ),
        )

    def check_dc_method_physics_consistency(self, config: TrainingSettings) -> HealthCheckResult:
        """Cross-check ``model.model_kwargs.dc_method`` against ``physics.data_consistency``.

        Anchor: experiment_11_kspace_cold_diffusion mosaic triage 2026-05-28.

        Three states matter to the user:

        1. ``physics.data_consistency.enabled=true`` AND model's
           ``dc_method`` is one of the disable sentinels
           (``null`` / ``""`` / ``"none"`` / ``"off"`` / ``"disabled"``)
           — the user toggled both knobs in opposite directions; one of
           them silently wins (after the 2026-05-28 fix the disable
           wins). Either intent is reasonable, but the YAML reads as
           contradictory and the warning makes the resolution visible.

        2. ``physics.data_consistency.enabled=false`` AND model's
           ``dc_method`` is set to something other than a disable
           sentinel — same contradiction, opposite direction. The
           model still applies DC because the SSOT reconciliation in
           ``ModelBuilder.build_generator`` overwrites the model-side
           ``dc_method`` only when ``physics.data_consistency.enabled``
           is true; otherwise the model-side value takes effect.

        3. Both agree — silent pass.

        The SSOT reconciliation lives in
        ``infrastructure/training/builders/model_builder.py:150-189``.
        """
        model = getattr(config, "model", None)
        physics = getattr(config, "physics", None)
        if model is None or physics is None:
            return HealthCheckResult(
                passed=True,
                check_name="dc_method_physics_consistency",
                message="model or physics section absent.",
                severity="info",
            )
        dc = getattr(physics, "data_consistency", None)
        if dc is None:
            return HealthCheckResult(
                passed=True,
                check_name="dc_method_physics_consistency",
                message="physics.data_consistency absent.",
                severity="info",
            )
        phys_enabled = bool(getattr(dc, "enabled", False))
        model_kwargs = dict(getattr(model, "model_kwargs", {}) or {})
        model_dc_method = model_kwargs.get("dc_method", "__unset__")

        from spectramr.infrastructure.physics.dc_settings import is_disabled_dc_method

        model_dc_disabled = model_dc_method != "__unset__" and is_disabled_dc_method(
            model_dc_method
        )
        model_dc_explicit_method = model_dc_method != "__unset__" and not model_dc_disabled

        if phys_enabled and model_dc_disabled and model_dc_method != "__unset__":
            return HealthCheckResult(
                passed=False,
                check_name="dc_method_physics_consistency",
                message=(
                    f"physics.data_consistency.enabled=true but "
                    f"model.model_kwargs.dc_method={model_dc_method!r} "
                    "is a disable sentinel. The 2026-05-28 dispatcher "
                    "fix in KSpaceColdDiffusionGenerator honours the "
                    "explicit disable, so DC will NOT be applied "
                    "despite physics.data_consistency claiming it is."
                ),
                severity="warning",
                category="config_consistency",
                yaml_keys=[
                    "model.model_kwargs.dc_method",
                    "physics.data_consistency.enabled",
                    "physics.data_consistency.method",
                ],
                fix_hint=(
                    "Pick ONE source of truth. To use the physics block, "
                    "either delete model_kwargs.dc_method or set it to "
                    "match physics.data_consistency.method. To disable DC, "
                    "delete the physics.data_consistency block (or set "
                    "physics.data_consistency.enabled=false)."
                ),
            )
        if (not phys_enabled) and model_dc_explicit_method:
            return HealthCheckResult(
                passed=False,
                check_name="dc_method_physics_consistency",
                message=(
                    f"physics.data_consistency.enabled=false but "
                    f"model.model_kwargs.dc_method={model_dc_method!r} "
                    "(non-disable). The model will apply DC despite the "
                    "physics block disabling it."
                ),
                severity="warning",
                category="config_consistency",
                yaml_keys=[
                    "model.model_kwargs.dc_method",
                    "physics.data_consistency.enabled",
                ],
                fix_hint=(
                    "Pick ONE source of truth. To keep DC, set "
                    "physics.data_consistency.enabled=true (the SSOT "
                    "reconciliation will then mirror its method/weight "
                    "into the model). To disable DC, set "
                    "model_kwargs.dc_method=null."
                ),
            )
        return HealthCheckResult(
            passed=True,
            check_name="dc_method_physics_consistency",
            message="model.dc_method and physics.data_consistency agree.",
            severity="info",
        )
