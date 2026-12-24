"""Physics block, DC needs k-space, k-space scale domain."""

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.coil_plan import coil_mode_of
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class PhysicsConfigHealthChecks:
    """Physics block, DC needs k-space, k-space scale domain."""

    def check_physics_config(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Flag INERT physics on a k-space reconstruction/diffusion arm.

        The pre-#933 gate asked ``physics is None`` — unsatisfiable, since
        the schema always constructs a ``PhysicsConfigSchema`` (measured
        0/38 on a 216-arm sample), so the check could never fire. The
        answerable question is whether the physics block that DOES get
        constructed does anything: with data consistency disabled and no
        undersampling/sampling-mask block declared, a k-space forward model
        has nothing to condition the reconstruction on.

        Only k-space reconstruction/diffusion needs the physics block
        (sampling masks, coil maps, data-consistency operators). Image-
        domain super-resolution / denoising on NIfTI works fine without
        it — flagging those would be a noisy false positive.

        Blast radius (measured 2026-08-12 over 647 ``experiments/inprogress``
        arms, local CPU run — never a substitute for the cluster audit):
        120 arms are recon/diffusion-on-k-space (applicable), and 2 are
        physics-inert by this predicate — but at least one of the two is a
        DELIBERATE no-physics control, not a bug: ``workflow_baselines/
        b0_structural_denoise_m4raw.yaml`` documents in its own header "the
        only task on this cluster whose degradation is PHYSICALLY REAL... No
        acceleration, no physics block, no DC, no coil maps, no adapters"
        and declares ``workflow.task: denoising``. The check's premise —
        recon/diffusion on k-space needs DC or a sampling mask — does not
        hold for a documented denoising/restoration task, where the
        degradation being modelled is thermal noise, not missing k-space
        samples. Landing this at ``severity="error"`` would fire on
        legitimate, documented, intentional use.
        ``task == "denoising"`` cannot be used as a blanket exemption either
        — the second flagged arm (``quality_matching/exp_qm_02b_restore_
        on_real.yaml``) is the same no-undersampling posture but declares
        ``workflow.task: reconstruction``, so a task-keyed allowlist would
        need to characterise more than one spelling and risks becoming its
        own guess. Given the brief's own conditional ("land as error ONLY IF
        each flagged arm genuinely has inert physics"), that condition is
        not met, so this lands ``severity="info"`` (advisory-first, the
        brief's other branch) rather than error. ``passed`` stays ``False``
        for the inert case — the finding itself (DC off, no undersampling
        block) is a definite structural fact, unlike the ``passed=True``
        "not yet measured" idiom used elsewhere in this file; only whether
        that fact is a BUG is undecided, and ``severity="info"`` is what
        keeps an undecided finding from blocking under ``--strict`` (see
        ``HealthCheckReport.passed`` / ``.warnings`` — both gate on
        ``severity``, not ``passed``, so ``info`` never blocks in either
        audit mode regardless of ``passed``). A task-aware exemption (or an
        explicit per-arm opt-out, mirroring
        ``synthetic_forward_probe_skip``) is the tracked ratchet-to-error
        follow-up once someone characterises the no-physics-task vocabulary
        properly, rather than guessing it under this task's scope.
        """
        results: list[HealthCheckResult] = []

        strategy_class = config.training.strategy_class if config.training else ""
        dataset_type = config.data.dataset_type if config.data is not None else None

        is_recon_or_diff = strategy_class is not None and any(
            m in strategy_class.lower() for m in ["diffusion", "reconstruction"]
        )
        operates_on_kspace = dataset_type == "kspace" or (
            config.data is not None
            and coil_mode_of(config.data) in ("rss", "svd", "flatten")
            and not self._is_image_domain_dataset(dataset_type)
        )

        if not (is_recon_or_diff and operates_on_kspace):
            return results

        physics = config.physics
        dc_enabled = bool(getattr(getattr(physics, "data_consistency", None), "enabled", False))
        # "No sampling mask" is BLOCK ABSENCE, matching
        # ``check_acceleration_present``'s notion of the canonical
        # ``undersampling:`` block -- not ``undersampling.sampling_pattern``,
        # a rarely-set v6.1 alias (46/48 candidates that merely lacked the
        # alias DID declare an undersampling block, which would have made
        # the predicate over-broad).
        accel = getattr(config, "undersampling", None)
        physics_inert = not dc_enabled and accel is None

        if physics_inert:
            results.append(
                HealthCheckResult(
                    # advisory until a documented no-physics-task vocabulary
                    # exists to exempt legitimate denoising/restoration
                    # controls (see docstring) — 1+/2 flagged arms measured
                    # 2026-08-12 are deliberate, not bugs.
                    passed=False,
                    check_name="physics_config",
                    message=(
                        f"physics config is inert for k-space "
                        f"strategy='{strategy_class}' (dataset_type='{dataset_type}'): "
                        "physics.data_consistency.enabled is False and no "
                        "undersampling: block is declared. Nothing constrains "
                        "the reconstruction to the acquired measurements. "
                        "This may be intentional for a denoising/restoration "
                        "arm whose degradation is not k-space undersampling — "
                        "verify before treating this as a bug."
                    ),
                    severity="info",
                    category="physics_config",
                    yaml_keys=[
                        "physics.data_consistency.enabled",
                        "undersampling",
                    ],
                    fix_hint=(
                        "If this arm should be constrained by acquisition "
                        "physics: enable physics.data_consistency.enabled, "
                        "or declare an undersampling: block (e.g. "
                        "base_acceleration: 4). If this is a deliberate "
                        "no-physics denoising/restoration control (degradation "
                        "= noise, not undersampling), no action is needed."
                    ),
                )
            )
        else:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="physics_config",
                    message="physics config is live for this k-space arm.",
                    severity="info",
                    category="physics_config",
                )
            )

        return results

    def check_data_consistency_requires_kspace(self, config: TrainingSettings) -> HealthCheckResult:
        """``physics.data_consistency.enabled=true`` requires k-space data.

        DC layers project the model output onto the measured k-space —
        if the data isn't k-space (or readily FFT-able from image), the
        DC step has no measured k-space to project against and the
        layer falls back to no-op.
        """
        from spectramr.infrastructure.validation.spec_card import _derive_data_form

        physics = getattr(config, "physics", None)
        if physics is None:
            return HealthCheckResult(
                passed=True,
                check_name="data_consistency_kspace",
                message="No physics section.",
                severity="info",
            )
        dc = getattr(physics, "data_consistency", None)
        if dc is None or not getattr(dc, "enabled", False):
            return HealthCheckResult(
                passed=True,
                check_name="data_consistency_kspace",
                message="DC disabled; not applicable.",
                severity="info",
            )
        data_form = _derive_data_form(config)
        domain = data_form.get("domain_inferred")
        # k-space, complex_image, and image-domain (with implicit FFT in DC)
        # are all valid. Pure pde_grid / mesh / latent are not.
        valid_domains = {"kspace", "complex_image", "image"}
        if domain in valid_domains:
            return HealthCheckResult(
                passed=True,
                check_name="data_consistency_kspace",
                message=f"DC enabled; data domain={domain!r} compatible.",
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name="data_consistency_kspace",
            message=(
                f"physics.data_consistency.enabled=true but data domain is "
                f"{domain!r}. DC needs k-space (or image to FFT into k-space) "
                "to project against measurements."
            ),
            severity="error",
            category="physics_contract",
            yaml_keys=["physics.data_consistency.enabled", "data.dataset_type"],
            fix_hint=(
                "Either disable physics.data_consistency or switch the "
                "dataset to a k-space / image source."
            ),
        )

    def check_kspace_scale_domain_is_declared(self, config: TrainingSettings) -> HealthCheckResult:
        """An undeclared scale domain is a silent choice of normalisation.

        ``KSpaceNormalizationSpec._read_declared_knobs`` already refuses a
        ``processing`` block that omits this knob, with a message naming #572.
        That refusal is unreachable in production: training hands it
        ``config.data`` and inference hands it ``config.model_dump()``, and
        pydantic has filled the default in both, so the only caller it can fire
        on is a raw YAML mapping that nothing passes. The check therefore has to
        ask the question here, where ``model_fields_set`` still records whether
        the author typed it.

        Advisory rather than blocking: 109 of the 185 configs that enable
        normalisation omit it, so raising would be a corpus migration. The
        polarity matches the workflow block -- absent is advisory, wrong is
        hard.
        """
        check_name = "kspace_scale_domain_is_declared"
        processing = getattr(getattr(config, "data", None), "processing", None)
        if processing is None or not getattr(processing, "enable_kspace_normalization", False):
            return HealthCheckResult(
                passed=True,
                check_name=check_name,
                message="k-space normalization is off; the scale domain does not apply.",
                severity="info",
            )
        declared = getattr(processing, "model_fields_set", set())
        resolved = getattr(processing, "kspace_scale_domain", None)
        if "kspace_scale_domain" in declared:
            return HealthCheckResult(
                passed=True,
                check_name=check_name,
                message=f"data.processing.kspace_scale_domain declared as {resolved!r}.",
                severity="info",
            )
        return HealthCheckResult(
            passed=True,
            check_name=check_name,
            message=(
                f"data.processing enables k-space normalization but declares no "
                f"kspace_scale_domain, so it resolves to the schema default "
                f"{resolved!r}. 'image' is the Parseval-compliant choice when "
                f"losses and metrics are graded in the image domain; an arm that "
                f"takes the default while its siblings declare 'image' is scored "
                f"on differently normalised predictions."
            ),
            severity="info",
            category="schema",
            yaml_keys=["data.processing.kspace_scale_domain"],
            fix_hint=(
                "Declare data.processing.kspace_scale_domain explicitly. Match "
                "the arm's declared metadata.baseline."
            ),
        )
