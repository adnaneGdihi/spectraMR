"""Topology, optimizer, precision, optimizer registry."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class DeepSpeedHealthChecks:
    """Topology, optimizer, precision, optimizer registry."""

    def check_deepspeed_topology_coherent(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """The declared ZeRO topology must be one DeepSpeed can actually run.

        Two arrangements pass every schema check and then behave as something
        other than what the arm claims:

        * **Offload without a stage that owns the state.** ZeRO-1 partitions
          optimizer state and ZeRO-0 partitions nothing, so
          ``offload_optimizer: cpu`` at stage 0 offloads an empty partition:
          the arm advertises CPU offload as its memory story, pays none of the
          transfer cost, and gets none of the saving.
        * **Parameter offload below stage 3.** ``offload_param`` is only
          meaningful once parameters are partitioned, which is stage 3 alone.

        A warning rather than an error: the run is valid and will train, and an
        arm may be deliberately sweeping stages with a fixed offload block. The
        claim is what is wrong, and the audit's job is to say so before the
        cluster time is spent.
        """
        check_name = "deepspeed_topology_coherent"
        parallel = getattr(config, "parallel", None)
        strategy = getattr(parallel, "strategy", "none") if parallel else "none"
        if strategy != "deepspeed":
            return HealthCheckResult(
                True,
                check_name,
                f"strategy={strategy!r} is not deepspeed; n/a.",
                "info",
            )
        ds = getattr(parallel, "deepspeed", None)
        stage = getattr(ds, "zero_stage", 0) if ds else 0
        offload_optimizer = getattr(ds, "offload_optimizer", "none") if ds else "none"
        offload_param = getattr(ds, "offload_param", "none") if ds else "none"

        problems: list[str] = []
        if offload_optimizer != "none" and stage < 1:
            problems.append(
                f"offload_optimizer={offload_optimizer!r} at zero_stage={stage}: "
                "optimizer state is not partitioned below stage 1, so there is "
                "nothing to offload"
            )
        if offload_param != "none" and stage < 3:
            problems.append(
                f"offload_param={offload_param!r} at zero_stage={stage}: "
                "parameters are only partitioned at stage 3, so this is inert"
            )
        if problems:
            return HealthCheckResult(
                False,
                check_name,
                "DeepSpeed topology advertises offloading that this stage cannot "
                "perform: " + "; ".join(problems) + ".",
                "warning",
                category="deepspeed_topology_incoherent",
                yaml_keys=[
                    "parallel.deepspeed.zero_stage",
                    "parallel.deepspeed.offload_optimizer",
                    "parallel.deepspeed.offload_param",
                ],
                fix_hint=(
                    "Raise zero_stage to match the offload you want (>=1 for "
                    "optimizer, 3 for param), or set the offload back to 'none'."
                ),
            )
        return HealthCheckResult(
            True,
            check_name,
            f"zero_stage={stage} is coherent with the declared offloading.",
            "info",
        )

    def check_deepspeed_optimizer_supported(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """The built optimizer must be one DeepSpeed accepts under this ZeRO setup.

        ``deepspeed.initialize`` asserts on an unsupported client optimizer at
        ``zero_stage >= 1`` and raises on any client optimizer other than
        DeepSpeedCPUAdam / DeepSpeedCPULion under ``offload_optimizer``; this repo
        rebuilds Adam/AdamW as DeepSpeedCPUAdam and refuses the rest. Both fire
        inside the engine, after the model, data and physics are built; this
        reports them at audit time. The rules live in
        :mod:`spectramr.infrastructure.distributed.deepspeed_backend.optimizer_support`.
        """
        check_name = "deepspeed_optimizer_supported"
        parallel = getattr(config, "parallel", None)
        strategy = getattr(parallel, "strategy", "none") if parallel else "none"
        if strategy != "deepspeed":
            return HealthCheckResult(
                True, check_name, f"strategy={strategy!r} is not deepspeed; n/a.", "info"
            )
        ds = getattr(parallel, "deepspeed", None)
        stage = getattr(ds, "zero_stage", 0) if ds else 0
        offload = getattr(ds, "offload_optimizer", "none") if ds else "none"
        optimization = getattr(config, "optimization", None)
        declared = getattr(optimization, "optimizer", None)
        name = str(getattr(declared, "type", "") or "")
        from spectramr.infrastructure.distributed.deepspeed_backend.optimizer_support import (
            zero_optimizer_problems,
        )
        from spectramr.infrastructure.training.optimizer_registry import OptimizerRegistry

        optimizer_cls = OptimizerRegistry.get(name) if name else None
        if optimizer_cls is None:
            return HealthCheckResult(
                True,
                check_name,
                f"optimizer {name!r} does not resolve; check_optimizer_registered owns that.",
                "info",
            )
        problems = zero_optimizer_problems(
            optimizer_cls, zero_stage=stage, offload_optimizer=offload
        )
        if problems:
            return HealthCheckResult(
                False,
                check_name,
                "DeepSpeed would refuse this optimizer: " + " ".join(problems),
                "error",
                category="deepspeed_optimizer_unsupported",
                yaml_keys=[
                    "optimization.optimizer.type",
                    "parallel.deepspeed.zero_stage",
                    "parallel.deepspeed.offload_optimizer",
                ],
                fix_hint=(
                    "Use adam / adamw / adagrad. Under offload_optimizer use adam or "
                    "adamw: they are rebuilt as DeepSpeedCPUAdam."
                ),
            )
        return HealthCheckResult(
            True,
            check_name,
            f"{optimizer_cls.__name__} is accepted at zero_stage={stage}, "
            f"offload_optimizer={offload!r}.",
            "info",
        )

    def check_optimizer_registered(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """``optimization.optimizer.type`` must resolve in the optimizer registry.

        The enum and the registry are asserted in lockstep at import, so this
        normally passes trivially. It earns its place on the ladder because the
        failure it catches is *misdiagnosed* otherwise: a
        ``@register_optimizer`` in a module nothing imports is dead, and the
        symptom is the name vanishing from ``list_available()``. The runtime
        then reports "unknown optimizer", which reads as a typo in the YAML and
        sends the user to edit a config that was correct all along.
        """
        check_name = "optimizer_registered"
        optimization = getattr(config, "optimization", None)
        declared = getattr(optimization.optimizer, "type", None)
        if not declared:
            return HealthCheckResult(True, check_name, "no optimizer_type declared; n/a.", "info")
        try:
            from spectramr.infrastructure.training.optimizer_registry import (
                OptimizerRegistry,
            )

            available = set(OptimizerRegistry.list_available())
        except Exception as exc:  # pragma: no cover - import-time registry break
            return HealthCheckResult(
                False,
                check_name,
                f"optimizer registry could not be imported: {exc}",
                "error",
                category="optimizer_registry_broken",
                yaml_keys=["optimization.optimizer.type"],
            )
        name = str(declared)
        if name in available:
            return HealthCheckResult(
                True, check_name, f"optimizer_type={name!r} is registered.", "info"
            )
        return HealthCheckResult(
            False,
            check_name,
            f"optimizer_type={name!r} is not registered. Available: {sorted(available)}.",
            "error",
            category="optimizer_not_registered",
            yaml_keys=["optimization.optimizer.type"],
            fix_hint=(
                "If the name looks correct, this is an IMPORT problem, not a "
                "typo: the @register_optimizer decorator lives in a module that "
                "nothing imports. Check "
                "infrastructure/training/optimizers/__init__.py."
            ),
        )

    def check_deepspeed_precision_coherent(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """DeepSpeed fp16 is incompatible with complex/k-space arms.

        ``get_autocast_context`` deliberately disables autocast for complex+fp16
        because there is no ``complex16``. DeepSpeed fp16 casts module weights to
        half *from inside the engine*, where that guard cannot see it -- so the
        one arm class the guard exists for is exactly the one it stops
        protecting.
        """
        check_name = "deepspeed_precision_coherent"
        parallel = getattr(config, "parallel", None)
        strategy = getattr(parallel, "strategy", "none") if parallel else "none"
        if strategy != "deepspeed":
            return HealthCheckResult(
                True,
                check_name,
                f"strategy={strategy!r} is not deepspeed; n/a.",
                "info",
            )

        optimization = getattr(config, "optimization", None)
        use_amp = bool(getattr(optimization.precision, "enabled", False))
        amp_dtype = getattr(optimization.precision, "dtype", None)
        is_fp16 = use_amp and amp_dtype in (None, "float16")
        if not is_fp16:
            return HealthCheckResult(
                True, check_name, f"amp_dtype={amp_dtype!r} is not fp16; n/a.", "info"
            )

        model = getattr(config, "model", None)
        target_domain = str(getattr(model, "target_domain", "") or "").lower()
        physics = getattr(config, "physics", None)
        kspace = getattr(physics, "kspace", None) if physics else None
        kspace_recon = bool(getattr(kspace, "enable_kspace_recon", False))
        if "kspace" not in target_domain and not kspace_recon:
            return HealthCheckResult(
                True, check_name, "Not a complex/k-space arm; fp16 is fine.", "info"
            )

        return HealthCheckResult(
            False,
            check_name,
            "parallel.strategy='deepspeed' with fp16 on a k-space/complex arm. "
            "DeepSpeed casts weights to half inside the engine, where the "
            "complex+fp16 autocast guard cannot see it; complex64 activations "
            "against half weights produce NaNs, not a slowdown.",
            "error",
            category="deepspeed_precision_coherent",
            yaml_keys=["parallel.strategy", "optimization.precision.dtype"],
            fix_hint="Set optimization.precision.dtype: 'bfloat16' (or disable AMP).",
        )
