"""Extra installed, DeepCompile."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.distributed.deepspeed_backend.runtime_deepcompile import (
    deepcompile_op_build_error,
)
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class DeepSpeedInstallHealthChecks:
    """Extra installed, DeepCompile."""

    def check_deepspeed_extra_installed(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """``strategy: 'deepspeed'`` requires the ``[deepspeed]`` extra.

        Catches the missing dependency at audit time (~100 ms) instead of after
        the whole training environment has been built on a cluster node. Uses
        ``find_spec`` so the check never pays DeepSpeed's import cost -- it
        probes CUDA and can JIT-build ops.
        """
        import importlib.util

        check_name = "deepspeed_extra_installed"
        parallel = getattr(config, "parallel", None)
        strategy = getattr(parallel, "strategy", "none") if parallel else "none"
        if strategy != "deepspeed":
            return HealthCheckResult(
                True,
                check_name,
                f"strategy={strategy!r} is not deepspeed; n/a.",
                "info",
            )
        if importlib.util.find_spec("deepspeed") is not None:
            return HealthCheckResult(True, check_name, "deepspeed is importable.", "info")
        return HealthCheckResult(
            False,
            check_name,
            "parallel.strategy='deepspeed' but the deepspeed package is not "
            "importable -- the run would fail after building the whole training "
            "environment.",
            "error",
            category="deepspeed_extra_required",
            yaml_keys=["parallel.strategy"],
            fix_hint="pip install -e '.[deepspeed]'",
        )

    def check_deepcompile_supported(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """DeepCompile needs torch>=2.6 on CUDA, and conflicts with torch.compile.

        Two failures, both of which otherwise surface only as reduced throughput:

        * **Unsupported stack.** ``is_deepcompile_supported()`` gates on torch
          version and accelerator; below it the engine simply does not apply the
          passes.
        * **Stacked with ``optimization.compile.enabled``.** ``ModelBuilder.compile``
          runs ``torch.compile`` in Stage A, *before* ``deepspeed.initialize``,
          so DeepCompile would be asked to insert ZeRO passes into a graph it
          never traced. The two are alternatives, not layers -- DeepCompile
          exists precisely because compiling the module first leaves the
          collectives opaque.
        """
        check_name = "deepcompile_supported"
        parallel = getattr(config, "parallel", None)
        strategy = getattr(parallel, "strategy", "none") if parallel else "none"
        ds = getattr(parallel, "deepspeed", None) if parallel else None
        compile_cfg = getattr(ds, "compile", None)
        if strategy != "deepspeed" or compile_cfg is None or not compile_cfg.enabled:
            return HealthCheckResult(True, check_name, "DeepCompile not enabled; n/a.", "info")

        if getattr(
            getattr(getattr(config, "optimization", None), "compile", None),
            "enabled",
            False,
        ):
            return HealthCheckResult(
                False,
                check_name,
                "optimization.compile.enabled and "
                "parallel.deepspeed.compile.enabled are both set. torch.compile "
                "runs BEFORE deepspeed.initialize, so DeepCompile would receive "
                "an already-compiled module and could not rewrite the ZeRO "
                "collectives -- which is the only thing it is for.",
                "error",
                category="deepcompile_conflicts_with_torch_compile",
                yaml_keys=[
                    "optimization.compile.enabled",
                    "parallel.deepspeed.compile.enabled",
                ],
                fix_hint="Set optimization.compile.enabled: false; DeepCompile subsumes it.",
            )

        try:
            from deepspeed.compile.util import is_deepcompile_supported

            supported = bool(is_deepcompile_supported())
        except Exception:
            # The extra's absence is check_deepspeed_extra_installed's job; not
            # answering twice keeps one failure to one message.
            return HealthCheckResult(
                True,
                check_name,
                "deepspeed not importable here; support probe skipped (see "
                "deepspeed_extra_installed).",
                "info",
            )

        if not supported:
            return HealthCheckResult(
                False,
                check_name,
                "DeepCompile is enabled but is_deepcompile_supported() is False "
                "on this host (it requires torch>=2.6 and a CUDA accelerator). "
                "The passes would not be applied.",
                "error",
                category="deepcompile_unsupported_stack",
                yaml_keys=["parallel.deepspeed.compile.enabled"],
                fix_hint="Upgrade torch to >=2.6 on a CUDA host, or set "
                "parallel.deepspeed.compile.enabled: false.",
            )
        # The `dc` op is JIT-built on first use (get_deepcompile_handle), so a
        # supported stack can still fail the run; build it here and fail the audit.
        error = deepcompile_op_build_error()
        if error is not None:
            return HealthCheckResult(
                False,
                check_name,
                f"DeepCompile is supported, but its `dc` op failed to build: {error}",
                "error",
                category="deepcompile_op_build_failed",
                yaml_keys=["parallel.deepspeed.compile.enabled"],
                fix_hint="Fix the CUDA/torch extension build on this host, or set "
                "parallel.deepspeed.compile.enabled: false.",
            )
        return HealthCheckResult(
            True, check_name, "DeepCompile is supported and its `dc` op builds.", "info"
        )
