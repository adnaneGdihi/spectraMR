"""Sharded compile, parallel compat."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import strategy_class_tolerating


class DistributedHealthChecks:
    """Sharded compile, parallel compat."""

    def check_compile_with_sharded_strategy(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Whether this strategy can be compiled at all, and where.

        The premise this check was written against is retired. It reported a
        warning for ``fsdp``/``deepspeed`` because ``ModelBuilder.compile()`` ran
        before the wrap, giving ``FSDP(torch.compile(m))``; compilation is now
        placed per strategy, so that ordering is fixed rather than warned about.

        It also missed ``ddp`` and ``dp`` entirely, which meant the one
        combination with a measurable cost -- ``DDP(compile(m))`` forfeits
        DDPOptimizer, and with it the allreduce/backward overlap -- passed
        review in silence.

        The table in ``builders/compile_placement`` is the single owner of the
        decision; this reads it so the audit and the runtime cannot disagree
        about which combinations are legal. Only a refusal errors: those are
        measured crashes, knowable statically, and they should not cost a GPU
        allocation to discover.
        """
        check_name = "compile_with_sharded_strategy"
        optimization = getattr(config, "optimization", None)
        parallel = getattr(config, "parallel", None)
        from spectramr.infrastructure.training.builders.compile_placement import (
            resolve_compile_placement,
        )

        strategy = getattr(parallel, "strategy", "none") if parallel else "none"
        # getattr on the block, not attribute access: `optimization` is None on
        # partial configs and this used to raise AttributeError out of a health
        # check, which is the one thing a health check must never do.
        compile_cfg = getattr(optimization, "compile", None)
        if not getattr(compile_cfg, "enabled", False):
            return HealthCheckResult(
                True, check_name, "optimization.compile.enabled is off; n/a.", "info"
            )

        zero_stage = getattr(getattr(parallel, "deepspeed", None), "zero_stage", None)
        try:
            placement = resolve_compile_placement(strategy, zero_stage=zero_stage)
        except ValueError as exc:  # a strategy with no declared placement
            return HealthCheckResult(
                False,
                check_name,
                str(exc),
                "error",
                category="compile_with_sharded_strategy",
                yaml_keys=["optimization.compile.enabled", "parallel.strategy"],
            )

        if placement.refused:
            return HealthCheckResult(
                False,
                check_name,
                placement.refusal,
                "error",
                category="compile_with_sharded_strategy",
                yaml_keys=[
                    "optimization.compile.enabled",
                    "parallel.strategy",
                    "parallel.deepspeed.zero_stage",
                ],
                fix_hint=(
                    "Set optimization.compile.enabled: false and use DeepCompile instead: "
                    "parallel.deepspeed.compile.enabled: true with passes: [z3] at "
                    "zero_stage 3, or [z1] at stage 1/2. Dropping to a lower zero_stage "
                    "does NOT make torch.compile the right tool here -- every sharded "
                    "stage has a DeepCompile pass."
                ),
            )
        # The one combination the table knows is broken and the optimizer
        # cannot diagnose. Where the strategy must wrap before the optimizer
        # exists (fsdp, deepspeed), compilation lands first, so
        # `_resolve_param_groups` matches its keys against `_orig_mod.<name>`
        # and raises blaming the key rather than the wrapper (#2174). Knowable
        # from the YAML alone, so it costs an audit rather than a GPU
        # allocation and a confusing traceback.
        param_groups = getattr(
            getattr(getattr(config, "optimization", None), "optimizer", None),
            "param_groups",
            None,
        )
        if placement.optimizer_sees_wrapper and param_groups:
            return HealthCheckResult(
                False,
                check_name,
                f"optimization.compile.enabled=true with parallel.strategy={strategy!r} places "
                f"compilation at {placement.stage!r}, which is BEFORE the optimizer is built -- "
                f"so the optimizer introspects a compiled module whose parameters are named "
                f"'_orig_mod.<...>'. optimizer.param_groups keys "
                f"({sorted(param_groups)}) are matched against those names and a key that "
                f"matches nothing raises, blaming the key rather than the wrapper (#2174).",
                "error",
                category="compile_with_sharded_strategy",
                yaml_keys=[
                    "optimization.compile.enabled",
                    "parallel.strategy",
                    "optimization.optimizer.param_groups",
                ],
                fix_hint=(
                    "Drop optimization.optimizer.param_groups for this arm, or run it on a "
                    "strategy that compiles after the optimizer exists (none, ddp), or set "
                    "optimization.compile.enabled: false."
                ),
            )
        if placement.advisory:
            return HealthCheckResult(
                True,
                check_name,
                placement.advisory,
                "info",
                category="compile_with_sharded_strategy",
                yaml_keys=["optimization.compile.enabled", "parallel.strategy"],
                always_report=True,
            )
        # The resolved SELECTION, not just the placement: `apply_to` decides
        # which models are compiled at all, and an arm that meant to compile its
        # generator and named nothing gets every model instead.
        selection = getattr(compile_cfg, "apply_to", None)
        applies_to = ", ".join(selection) if selection else "every model"
        return HealthCheckResult(
            True,
            check_name,
            f"compile is placed at {placement.stage!r} for strategy={strategy!r}, "
            f"applied to {applies_to}.",
            "info",
            category="compile_with_sharded_strategy",
            always_report=True,
        )

    def check_strategy_parallel_compat(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """The training strategy must have declared the parallel backend it runs under.

        The same verdict ``TrainingEnvironmentDirector`` enforces at build time,
        surfaced by ``audit`` so a refused arm is caught before it is submitted.
        An undeclared strategy on a *replicated* backend is informational: it is
        how most arms run today and cannot be a warning without failing every
        ``--strict`` audit of them.
        """
        check_name = "strategy_parallel_compat"
        parallel = getattr(config, "parallel", None)
        strategy = getattr(parallel, "strategy", "none") if parallel else "none"
        if strategy == "none":
            return HealthCheckResult(True, check_name, "single-process; n/a.", "info")
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.infrastructure.distributed.strategy_compat import (
            check_strategy_for_parallel,
        )

        strategy_cls, error = strategy_class_tolerating(config, tolerate=(ConfigurationError,))
        if error is not None:
            return HealthCheckResult(
                True, check_name, f"strategy unresolved ({error}); n/a.", "info"
            )
        verdict = check_strategy_for_parallel(config, strategy_cls)
        if verdict.refused:
            return HealthCheckResult(
                False,
                check_name,
                verdict.message,
                "error",
                category="strategy_parallel_incompatible",
                yaml_keys=["parallel.strategy", "training.strategy_class"],
                fix_hint=(
                    "Use parallel.strategy: none (or a backend the strategy declares), "
                    "or audit the strategy and declare parallel_compat on the class."
                ),
            )
        return HealthCheckResult(True, check_name, verdict.message, "info")
