"""AMP/clip, diffusion precision, lion lr."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import strategy_class_tolerating


class PrecisionHealthChecks:
    """AMP/clip, diffusion precision, lion lr."""

    def check_amp_grad_clip_interaction(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Warn when AMP + manual unscale_ + gradient clipping race conditions are likely.

        The 6 ``unscale_() called twice`` failures from the last smoke
        come from the AMP wrapper unscaling once for clipping and once
        for the optimizer step without an intermediate ``update()``.
        We can't fully prove the race statically, but we can flag the
        risk-prone combination and let Tier 2 (synthetic forward probe)
        confirm.
        """
        results: list[HealthCheckResult] = []
        opt_cfg = getattr(config, "optimization", None)
        if opt_cfg is None:
            return results
        use_amp = bool(getattr(opt_cfg.precision, "enabled", False))
        clip = bool(getattr(opt_cfg.gradient.clip, "enabled", False))
        clip_value = getattr(opt_cfg.gradient.clip, "value", None)
        if not use_amp:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="amp_grad_clip_interaction",
                    message="AMP disabled; double-unscale risk is not applicable.",
                    severity="info",
                    category="amp_grad_clip_interaction",
                )
            )
            return results
        if clip and (clip_value is None or float(clip_value) <= 0):
            results.append(
                HealthCheckResult(
                    passed=False,
                    check_name="amp_grad_clip_interaction",
                    message=(
                        "AMP + enable_gradient_clipping=true but gradient_clip_value "
                        f"is {clip_value!r}. The AMP scaler will unscale_ once for "
                        "clipping; if no positive clip threshold is set, the wrapper "
                        "may attempt unscale_ a second time before update() — the "
                        "exact pattern that produced 6 smoke failures last run."
                    ),
                    severity="warning",
                    category="amp_grad_clip_interaction",
                    yaml_keys=[
                        "optimization.precision.enabled",
                        "optimization.gradient.clip.enabled",
                        "optimization.gradient.clip.value",
                    ],
                    fix_hint=(
                        "Set optimization.gradient.clip.value to a positive number "
                        "(e.g. 1.0), OR disable optimization.gradient.clip.enabled, "
                        "OR disable optimization.precision.enabled."
                    ),
                )
            )
        else:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="amp_grad_clip_interaction",
                    message="AMP + gradient clipping settings look consistent.",
                    severity="info",
                    category="amp_grad_clip_interaction",
                )
            )
        return results

    def check_lion_learning_rate_scale(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Lion needs a much smaller LR than AdamW, and diverges without one.

        Lion's update is a SIGN, so every parameter moves by exactly ``lr``
        regardless of gradient magnitude. An AdamW-scale learning rate therefore
        does not train worse -- it diverges. Warning rather than error because
        the useful range is a rule of thumb (roughly 3-10x smaller), not a
        constant, and an arm may legitimately be probing it.
        """
        check_name = "lion_learning_rate_scale"
        optimization = getattr(config, "optimization", None)
        optimizer_type = str(getattr(optimization.optimizer, "type", "") or "").lower()
        if optimizer_type != "lion":
            return HealthCheckResult(
                True,
                check_name,
                f"optimizer_type={optimizer_type!r} is not lion; n/a.",
                "info",
            )
        lr = float(getattr(optimization.optimizer, "learning_rate", 0.0) or 0.0)
        #: Above this, an AdamW-tuned LR has almost certainly been copied across.
        threshold = 3e-4
        if lr <= threshold:
            return HealthCheckResult(
                True, check_name, f"lion learning_rate={lr:g} is in range.", "info"
            )
        return HealthCheckResult(
            False,
            check_name,
            f"optimizer_type='lion' with learning_rate={lr:g}. Lion's update is a "
            "sign, so every parameter moves by exactly lr; an AdamW-scale rate "
            f"(> {threshold:g}) diverges rather than merely training worse.",
            "warning",
            category="lion_learning_rate_scale",
            yaml_keys=[
                "optimization.optimizer.type",
                "optimization.optimizer.learning_rate",
            ],
            fix_hint="Use roughly 3-10x smaller than the AdamW LR, with weight "
            "decay correspondingly larger.",
        )

    @staticmethod
    def _resolves_to_diffusion_strategy(config: TrainingSettings) -> bool:
        """Whether this arm's RESOLVED training strategy is a diffusion objective.

        Two signals, unioned, both derived at runtime. Neither is sufficient
        alone -- measured over all 204 ``training_mode`` keys:

        * ``issubclass(DiffusionTrainingStrategy)`` misses **15**: the whole
          cold-diffusion family plus ``flow_matching``, ``rectified_flow``,
          ``x_diffusion`` and the riemannian variants inherit straight from
          ``BaseTrainingStrategy``.
        * a ``"diffusion"`` substring on the strategy qualname misses **9**:
          ``edm`` (Elucidated Diffusion Models), ``i2sb``,
          ``stochastic_interpolants``, ``twin_dps``,
          ``bloch_schrodinger_bridge``, ``coord_kspace_gen``, ``padnet``,
          ``flow_matching``, ``vf_consistency_distillation`` -- diffusion
          objectives whose class and module names say nothing.

        A third signal was tried and **rejected**: ``training.diffusion is not
        None`` adds 14 arms, all false positives (PINN, FNO, Vision-Mamba and
        VAE reconstruction arms that merely carry the sub-block) and zero true
        ones. In a check that hard-errors, over-capture blocks AMP on arms
        legitimately entitled to it, which is worse than under-capture.

        Keying on the resolved strategy rather than a ``model_type`` substring
        is deliberate: the substring form is the defect #806 removed from
        ``AMPPolicy.should_use_amp``.

        The durable fix is a declaration, not this inference: collapse this to a
        lookup on ``StrategyCapabilities.paradigm`` (issue #810).
        """
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.infrastructure.training.strategies.diffusion import (
            DiffusionTrainingStrategy,
        )

        strategy_cls, error = strategy_class_tolerating(config, tolerate=(ConfigurationError,))
        if error is not None:
            # An unresolvable strategy (e.g. a retired key) is a different check's finding.
            return False

        if isinstance(strategy_cls, type) and issubclass(strategy_cls, DiffusionTrainingStrategy):
            return True
        qualname = f"{strategy_cls.__module__}.{strategy_cls.__name__}".lower()
        return "diffusion" in qualname

    def check_diffusion_precision_policy(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Diffusion arms must train in fp32 -- no autocast, fp16 or bf16.

        Not a hypothetical ratchet. When this check was written, **12 arms in
        ``experiments/inprogress/`` resolved AMP ON while training a diffusion
        objective** (11 fp16, 1 bf16); PR #809 is what emptied it.

        They were invisible because ``optimization.use_amp`` is a ``RENAMES``
        entry that folds onto ``optimization.precision.enabled``: a grep for the
        canonical key reports 0 while the legacy spelling is live. This check
        asks ``resolve_amp_precision`` -- the resolver ``BaseTrainingStrategy``
        and ``build_deepspeed_config`` already use -- so it sees both spellings
        and the third state (``dtype: 'float32'`` disables AMP even when
        ``enabled`` is true).

        bf16 is refused alongside fp16. bf16 is the *safer* half-precision, and
        elsewhere in this file it is the recommended fix
        (``check_deepspeed_precision_coherent``), but the policy here is fp32
        for diffusion and a check that allowed one half-precision path would
        leave the constraint half-enforced.
        """
        from spectramr.infrastructure.training.mixed_precision import (
            resolve_amp_precision,
        )

        check_name = "diffusion_precision_policy"

        if not self._resolves_to_diffusion_strategy(config):
            return HealthCheckResult(
                True,
                check_name,
                "Not a diffusion training strategy; n/a.",
                "info",
            )

        precision = config.optimization.precision
        amp_enabled, resolved = resolve_amp_precision(precision.enabled, precision.dtype)
        if not amp_enabled:
            return HealthCheckResult(
                True,
                check_name,
                f"Diffusion arm trains in fp32 (precision.enabled="
                f"{precision.enabled}, dtype={precision.dtype!r}).",
                "info",
            )

        return HealthCheckResult(
            False,
            check_name,
            f"Diffusion arm resolves AMP ON ({resolved}). The noise/score-"
            "prediction objective trains in full fp32 in this framework. Note "
            "the legacy `optimization.use_amp` folds onto "
            "`optimization.precision.enabled`, so this fires on either "
            "spelling.",
            "error",
            category="diffusion_precision_policy",
            yaml_keys=[
                "optimization.precision.enabled",
                "optimization.precision.dtype",
            ],
            fix_hint=(
                "Set optimization.precision: {enabled: false, dtype: float32}. "
                "If the arm also declares the legacy `optimization.use_amp`, "
                "REPLACE it -- the schema raises when the two disagree."
            ),
        )
