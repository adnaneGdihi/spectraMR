"""Bf16/Ampere, pin_memory, mamba kernel."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import model_registry


class AcceleratorSupportHealthChecks:
    """Bf16/Ampere, pin_memory, mamba kernel."""

    def check_pin_memory_no_cuda(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Flag pin_memory=True declared on a CPU-only run.

        PyTorch warns and wastes pinned host memory when ``pin_memory``
        is enabled without an accelerator. This check looks at the
        config's declared device — actual CUDA availability is a
        runtime concern, but a config explicitly setting ``device=cpu``
        with pin_memory enabled is a clear misconfiguration.
        """
        check_name = "pin_memory_no_cuda"
        data = getattr(config, "data", None)
        # `run.device` since phase 4b. The old `config.device` read resolved to
        # "" for every config, so the `device != "cpu"` guard below short-circuited
        # to a passing "n/a" and this check never ran -- while line 6651 already
        # read the CANONICAL `data.loader.pin_memory`. Half the check was migrated.
        _run = getattr(config, "run", None)
        device = (getattr(_run, "device", None) or getattr(config, "device", "") or "").lower()
        if data is None or device != "cpu":
            return HealthCheckResult(True, check_name, "n/a", "info")
        pin_memory = getattr(getattr(data, "loader", None), "pin_memory", None)
        if pin_memory is True:
            return HealthCheckResult(
                False,
                check_name,
                (
                    "data.pin_memory=true with device='cpu'. "
                    "pin_memory is a no-op on CPU and emits a PyTorch warning."
                ),
                "warning",
                category="pin_memory_no_cuda",
                yaml_keys=["data.pin_memory", "device"],
                fix_hint="Either remove data.pin_memory or set device='cuda'.",
            )
        return HealthCheckResult(True, check_name, "no pin_memory/device conflict", "info")

    def check_bf16_requires_ampere(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """bf16 below sm_80 is emulated, and torch reports that as supported.

        ``torch.cuda.is_bf16_supported()`` defaults to ``including_emulation=True``
        and answers **True** on a V100, because that branch only checks a bf16
        tensor can be created. The target clusters are sm_70. So a gate written
        against the obvious probe would confirm bf16 on exactly the hardware it
        needed to reject; this reads the compute capability instead.

        **Severity is deliberate.** ``audit`` is ``--strict`` and warnings exit 2
        (non-negotiable 4), while the audit legitimately runs on a login node
        whose GPU differs from the compute node's, or which has none. So an
        *unverifiable* answer must not gate: it reports at ``info`` with
        ``always_report`` and names the env var that makes it decidable. Only a
        capability this machine could actually read produces an error. The
        runtime gate in ``mixed_precision.assert_amp_dtype_supported`` is the
        enforcer, and it cannot be fooled by where the audit ran.
        """
        from spectramr.core.device_capabilities import (
            TARGET_CAPABILITY_ENV,
            probe_device_capabilities,
        )
        from spectramr.infrastructure.training.mixed_precision import (
            resolve_amp_precision,
        )

        check_name = "bf16_requires_ampere"
        optimization = getattr(config, "optimization", None)
        precision = getattr(optimization, "precision", None)
        try:
            enabled, resolved = resolve_amp_precision(
                bool(getattr(precision, "enabled", False)),
                getattr(precision, "dtype", None),
            )
        except ValueError:  # the schema owns the vocabulary; it already raised
            return HealthCheckResult(True, check_name, "AMP dtype is invalid; n/a.", "info")

        parallel = getattr(config, "parallel", None)
        fsdp = getattr(parallel, "fsdp", None)
        fsdp_bf16 = bool(getattr(fsdp, "enabled", False)) and (
            getattr(fsdp, "mixed_precision", None) == "bf16"
        )
        # FSDP's own override applies only when sharding is on; the global bf16 above
        # already covers an FSDP arm that follows optimization.precision.
        if not ((enabled and resolved == "bf16") or fsdp_bf16):
            return HealthCheckResult(
                True, check_name, "bf16 is not the resolved AMP dtype; n/a.", "info"
            )

        caps = probe_device_capabilities()
        declared_by = (
            "optimization.precision.dtype"
            if enabled and resolved == "bf16"
            else "parallel.fsdp.mixed_precision"
        )
        keys = ["optimization.precision.dtype", "parallel.fsdp.mixed_precision"]

        if caps.device_type != "cuda" or "capability" in caps.incomplete:
            return HealthCheckResult(
                True,
                check_name,
                f"bf16 declared ({declared_by}), but this machine cannot report a CUDA "
                f"compute capability (device_type={caps.device_type!r}, source={caps.source}). "
                f"Native bf16 needs sm_80+ and the run RAISES below that, so this is "
                f"unverified rather than passed. Declare the target with "
                f"{TARGET_CAPABILITY_ENV}=<major>.<minor> to decide it here.",
                "info",
                category="bf16_capability",
                yaml_keys=keys,
                always_report=True,
            )
        if caps.native_bf16:
            return HealthCheckResult(
                True,
                check_name,
                f"bf16 on sm_{caps.capability_str} (native).",
                "info",
            )
        return HealthCheckResult(
            False,
            check_name,
            f"bf16 declared ({declared_by}) on a device with compute capability "
            f"{caps.capability_str} (source={caps.source}), which has no native bf16 -- "
            f"torch would emulate it, slower than fp16 and numerically unlike the "
            f"declaration. Supported here: {list(caps.amp_dtypes)}.",
            "error",
            category="bf16_capability",
            yaml_keys=keys,
            fix_hint=(
                "Use optimization.precision.dtype: float32 for complex/k-space arms "
                "(fp16 autocast is a no-op there), or float16 otherwise. Ampere or "
                "newer is what bf16 needs."
            ),
        )

    def check_mamba_models_require_mamba_ssm(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Models that build a ``MambaBlock`` or import ``mamba_ssm`` need the kernel.

        The route comes from the static scan of the registered class, so
        ``tall_sr`` is covered without Mamba in its name. The ``mamba`` label
        stays a trigger: its stand-ins build no kernel, and dropping it would
        un-gate them silently (pitfall #16).
        """
        from spectramr.infrastructure.validation.mamba_kernel_scan import (
            mamba_kernel_route,
        )
        from spectramr.models.blocks import mamba_block

        check_name = "mamba_models_require_mamba_ssm"
        model_type = str(getattr(getattr(config, "model", None), "model_type", "") or "")
        registered = model_registry(populate="always").get(model_type)
        route = mamba_kernel_route(registered["class"]) if registered else None
        if "mamba" not in model_type.lower() and route is None:
            return HealthCheckResult(
                True,
                check_name,
                f"model_type={model_type!r} does not construct a MambaBlock.",
                "info",
            )
        if mamba_block._mamba_ssm_importable():
            return HealthCheckResult(
                True,
                check_name,
                f"mamba_ssm is importable for Mamba model_type={model_type!r}.",
                "info",
            )
        # `make install-mamba`, not the bare pip line: upstream downloads a
        # prebuilt wheel whose gencode list has no sm_70, so the import this check
        # tests would succeed while a V100 dies at the first kernel launch.
        install_hint = (
            "Install the official kernel: `make install-mamba` (needs CUDA + nvcc); "
            "verify with `python scripts/install_mamba_extra.py --verify-only`, which "
            "checks the built architectures and not just that `import mamba_ssm` works."
        )
        if mamba_block._mamba_fallback_allowed():
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"model_type={model_type!r} needs the mamba_ssm kernel (Mamba-labelled "
                    "or builds a MambaBlock) but mamba_ssm is "
                    "not importable AND SPECTRAMR_ALLOW_MAMBA_FALLBACK is set: the run "
                    "will train a Gated-Conv+GRU approximation, NOT a true SSM — "
                    "results are not scientifically 'Mamba' (pitfall #16)."
                ),
                "warning",
                category="mamba_models_require_mamba_ssm",
                yaml_keys=["model.model_type"],
                fix_hint=install_hint + " Then unset SPECTRAMR_ALLOW_MAMBA_FALLBACK.",
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                f"model_type={model_type!r} needs the mamba_ssm kernel (Mamba-labelled "
                "or builds a MambaBlock) but the official "
                "mamba_ssm selective-scan kernel is not importable — MambaBlock "
                "raises at construction (the GRU fallback is disabled by default)."
            ),
            "error",
            category="mamba_models_require_mamba_ssm",
            yaml_keys=["model.model_type"],
            fix_hint=install_hint,
        )
