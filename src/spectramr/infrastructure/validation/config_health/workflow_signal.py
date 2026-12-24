"""Signal domain."""

from spectramr.config.settings import TrainingSettings
from spectramr.domain.workflows.declaration import declared_regime, declared_signal_domain
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class WorkflowSignalHealthChecks:
    """Signal domain."""

    def check_workflow_signal_domain(self, config: TrainingSettings) -> HealthCheckResult:
        """Reject a model that consumes a signal the regime does not produce.

        ``WorkflowProfile.signal_domains`` declares what the regime's signal
        **is** — ``mri_spectroscopy`` yields a ``spectrum`` (an FID), the MR
        image/k-space regimes yield ``image``/``kspace``/``complex_image``. A
        model declares what it **consumes** in ``ModelCapabilities.input_domain``.
        Those are the same question asked from two ends, so a disjoint pair is a
        real mismatch: an image-reconstruction UNet pointed at a free induction
        decay, which would train happily and mean nothing.

        This was the last field on ``WorkflowProfile`` that was declared but
        never asserted — the same shape as ``forward_operator`` before the ledger
        walked it, and as PARTIAL before its branch existed. It was skipped in
        the original pass for false-positive risk; the risk was real and is what
        determines the direction checked here.

        **``input_domain``, deliberately not ``output_domain``.** ``signal_domains``
        is about the acquisition, not the prediction. The parameter-mapping arms
        all *emit* something other than their regime's signal —
        ``MRSQuantificationStrategy`` consumes a ``spectrum`` and emits
        ``[B, 4M, H, W]`` resonance maps (domain ``image``); perfusion consumes a
        DCE series and emits ``(Ktrans, ve, vp)``. Checking the output would
        reject the very arms these regimes exist for.

        Skips when either side is unannotated, never guesses — the escape hatch
        ``check_data_model_compatibility`` already establishes. Fires only on a
        *disjoint* pair, so a model that handles several domains passes if any
        one of them fits.
        """
        name = declared_regime(config)
        if name is None:
            return HealthCheckResult(
                passed=True,
                check_name="workflow_signal_domain",
                message="No workflow declared; signal-domain check skipped.",
                severity="info",
            )

        from spectramr.domain.workflows import WORKFLOW_PROFILES
        from spectramr.infrastructure.validation.spec_card import _derive_model_form

        profile = WORKFLOW_PROFILES.get(name)
        declared = profile.signal_domains if profile else frozenset()
        if not declared:
            return HealthCheckResult(
                passed=True,
                check_name="workflow_signal_domain",
                message=f"Regime {name.value!r} declares no signal domains.",
                severity="info",
            )

        # `workflow.signal_domain` NARROWS the regime's set to the one this arm
        # says it consumes. Checked against the profile first: a domain the
        # regime does not produce is wrong regardless of what the model is, and
        # this comparison needs no model annotation, so it must not sit behind
        # the "model declares no input_domain -> skip" branch below.
        arm_domain = declared_signal_domain(config)
        if arm_domain is not None:
            if arm_domain.value not in declared:
                return HealthCheckResult(
                    passed=False,
                    check_name="workflow_signal_domain",
                    message=(
                        f"workflow.signal_domain={arm_domain.value!r} is not "
                        f"produced by {name.value!r}, which yields "
                        f"{sorted(declared)}."
                    ),
                    severity="error",
                    category="workflow",
                    yaml_keys=["workflow.regime", "workflow.signal_domain"],
                    fix_hint=(
                        f"Declare one of {sorted(declared)}, or pick the regime "
                        "whose signal this arm actually consumes."
                    ),
                )
            # Narrowed: the model is now held to the ONE domain the arm claims,
            # not to the regime's whole set. `signal_domain` means *consumes*
            # (== ModelCapabilities.input_domain), never *emits* — reading it as
            # emits would reject every parameter-mapping arm, which is the
            # false positive this check's `input_domain` choice exists to avoid.
            declared = frozenset({arm_domain.value})

        model_form = _derive_model_form(config)
        caps = model_form.get("capabilities") if model_form.get("present") else None
        consumed = getattr(caps, "input_domain", None) if caps else None
        if consumed is None:
            return HealthCheckResult(
                passed=True,
                check_name="workflow_signal_domain",
                message=(
                    f"model_type={model_form.get('model_type')!r} declares no "
                    "input_domain; signal-domain check skipped."
                ),
                severity="info",
            )

        consumed_set = set(consumed) if isinstance(consumed, tuple) else {consumed}
        if consumed_set & set(declared):
            return HealthCheckResult(
                passed=True,
                check_name="workflow_signal_domain",
                message=(
                    f"model input_domain {sorted(consumed_set)} matches "
                    f"{name.value!r} signal_domains {sorted(declared)}."
                ),
                severity="info",
            )

        return HealthCheckResult(
            passed=False,
            check_name="workflow_signal_domain",
            message=(
                f"Regime {name.value!r} produces {sorted(declared)}, but "
                f"model_type={model_form.get('model_type')!r} consumes "
                f"{sorted(consumed_set)} — the two are disjoint, so this model "
                "cannot be reading this regime's signal."
            ),
            severity="error",
            category="workflow",
            yaml_keys=["workflow.regime", "model.model_type"],
            fix_hint=(
                f"Pick a model whose input_domain includes one of "
                f"{sorted(declared)}, or a regime whose signal this model "
                "consumes. If the model genuinely handles both, add the domain "
                "to its ModelCapabilities.input_domain tuple."
            ),
        )
