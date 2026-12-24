"""Torch.compile on complex models."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import model_registry


class CompileComplexHealthChecks:
    """Torch.compile on complex models."""

    @staticmethod
    def _complex_arm_signals(config: TrainingSettings) -> list[str]:
        """Signals that this arm carries genuine ``complex64`` tensors.

        Four, unioned; measured contribution over the 642 ``inprogress/`` arms
        (234 complex, 408 real -- the signals overlap heavily):

        ==============================  =====
        ``capabilities.input/output_domain`` in {kspace, complex_image}   180
        ``physics.kspace.enable_kspace_recon``                            133
        ``model.target_domain`` contains "kspace"                          21
        ``capabilities.accepts_complex is True``                           16
        ==============================  =====

        The last one is the *declarative* signal and would be the whole answer if
        it were populated. It is not: ``accepts_complex`` is ``None`` on **484 of
        589** registered models, ``False`` on 89, ``True`` on 16. So it is used
        as one signal among four rather than trusted alone, and the reason this is
        an inference rather than a lookup.

        The middle two are the same signals ``check_deepspeed_precision_coherent``
        already uses to identify a complex/k-space arm; kept consistent on
        purpose so the two checks cannot disagree about what "complex" means.

        NOT a signal: using ``ComplexConv2d``. Measured -- that layer stores real
        and imaginary parts as separate REAL tensors and performs one fused real
        ``F.conv2d`` against a block weight matrix, returning ``float32``. It
        compiles cleanly under ``fullgraph=True``. "Uses complex arithmetic" and
        "carries complex dtype" are different properties, and only the second one
        is what Inductor cannot codegen.
        """
        signals: list[str] = []

        model = getattr(config, "model", None)
        capabilities = None
        try:
            MODEL_REGISTRY = model_registry(populate="always")  # noqa: N806
            entry = MODEL_REGISTRY.get(str(getattr(model, "model_type", "")).lower())
            if isinstance(entry, dict):
                capabilities = entry.get("capabilities")
        except Exception:  # pragma: no cover - registry unavailable
            capabilities = None

        if getattr(capabilities, "accepts_complex", None) is True:
            signals.append("model.capabilities.accepts_complex")

        domains: set[str] = set()
        for attr in ("input_domain", "output_domain"):
            value = getattr(capabilities, attr, None)
            if isinstance(value, str):
                domains.add(value)
            elif value:
                domains.update(str(v) for v in value)
        if domains & {"kspace", "complex_image"}:
            signals.append("model.capabilities.input/output_domain")

        target_domain = str(getattr(model, "target_domain", "") or "").lower()
        if "kspace" in target_domain:
            signals.append("model.target_domain")

        physics = getattr(config, "physics", None)
        kspace = getattr(physics, "kspace", None) if physics else None
        if bool(getattr(kspace, "enable_kspace_recon", False)):
            signals.append("physics.kspace.enable_kspace_recon")

        return signals

    def check_compile_with_complex_model(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """``torch.compile`` on a complex/k-space arm is a false throughput claim.

        This does NOT crash, and that is the whole problem. Measured on
        torch 2.11 against this repo's own ``fft2c``/``ifft2c`` round-trip at
        ``complex64``: compilation SUCCEEDS, under ``fullgraph=True``, and is
        numerically correct (max abs error 3.2e-07). Inductor simply emits

            UserWarning: Torchinductor does not support code generation for
            complex operators. Performance may be worse than eager.

        and falls back to eager for every complex operator.

        So the arm declares ``compile.enabled: true``, the audit accepts it,
        provenance stamps a compiled run, and the complex regions execute
        eagerly -- *possibly slower than not compiling at all*, since the
        guard/graph-break machinery is not free. That is pitfall #16 with a
        paper trail arguing it worked, and it is the same failure the DeepSpeed
        backend's ``_activate_deepcompile`` exists to prevent: "a run that
        silently falls back to eager is reporting throughput numbers that belong
        to a different configuration".

        Severity is ``error`` rather than ``warning`` because the declaration is
        not merely suboptimal -- it is untrue about what ran, and nothing
        downstream can tell. No arm in the corpus is affected today (234 complex
        arms, 0 with compile enabled), so this is a ratchet: it prevents the
        combination rather than fixing existing ones.

        If a future arm genuinely wants compilation for its real-valued majority
        while accepting eager complex regions, that is an owner decision to relax
        this check with a per-arm opt-out -- not something to leave implicit.
        """
        check_name = "compile_with_complex_model"

        compile_cfg = getattr(getattr(config, "optimization", None), "compile", None)
        torch_compile = bool(getattr(compile_cfg, "enabled", False))

        # DeepCompile counts. It compiles the ENGINE graph rather than the
        # module, but it hands that graph to the same code generator --
        # `deepspeed/compile/backend.py` calls `torch._inductor.compile`, and the
        # CUDA accelerator's `get_compile_backend()` is "inductor" -- so the
        # complex-op fallback is identical.
        #
        # This gate used to read `optimization.compile.enabled` alone, which made
        # it structurally unable to fire on a DeepCompile arm: the two are
        # mutually exclusive (`check_deepcompile_supported`), so a DeepCompile
        # arm has torch.compile OFF by construction and the check returned "n/a".
        # Live for the kspace_filling cohort, where 70 of 73 arms are DeepSpeed
        # ZeRO-2 with complex k-space signals.
        deepspeed_cfg = getattr(getattr(config, "parallel", None), "deepspeed", None)
        deep_compile = bool(getattr(getattr(deepspeed_cfg, "compile", None), "enabled", False))

        if not (torch_compile or deep_compile):
            return HealthCheckResult(True, check_name, "no compilation is enabled; n/a.", "info")
        compiler = "optimization.compile" if torch_compile else "DeepCompile"

        signals = self._complex_arm_signals(config)
        if not signals:
            return HealthCheckResult(
                True,
                check_name,
                f"Real-valued arm; {compiler} is fine.",
                "info",
            )

        # A GAN often pairs a real-valued model with one that works on k-space.
        # ``apply_to`` names the models that are compiled, so the others stay eager and
        # nothing is claimed about them. The arm-level signals cannot say WHICH model is
        # complex, so naming a subset is the user's assertion that the compiled ones are
        # real-valued -- except where the registry says the generator itself is complex.
        apply_to = list(getattr(compile_cfg, "apply_to", None) or []) if torch_compile else []
        generator_is_complex = any(sig.startswith("model.capabilities") for sig in signals)
        if apply_to and not ("generator" in apply_to and generator_is_complex):
            return HealthCheckResult(
                True,
                check_name,
                f"optimization.compile.apply_to={apply_to} compiles only those models on an "
                f"arm with k-space signals ({', '.join(signals)}); the others stay eager. "
                "Confirm the compiled models never see complex tensors.",
                "info",
                category="compile_with_complex_model",
                yaml_keys=["optimization.compile.apply_to"],
                always_report=True,
            )

        if bool(getattr(compile_cfg, "allow_complex", False)):
            # The opt-out the docstring above anticipated. It is only reachable
            # WITH `regional` -- the schema refuses the pair otherwise -- because
            # it rests on the physics SSOT being fenced out of every graph
            # (`core.compile_fences`), so the compiled regions provably hold no
            # complex tensors. Measured on a real-backbone/complex-physics model:
            # unfenced 1 graph / 19 ops with the complex ops inside, fenced
            # 2 graphs / 9 ops with them excluded.
            return HealthCheckResult(
                True,
                check_name,
                "optimization.compile.allow_complex is set on a complex/k-space arm "
                f"(signals: {', '.join(signals)}). The physics ops are fenced out of "
                "the compiled graph, so only the real-valued regions compile -- at the "
                "cost of one graph break per fence. Confirm the arm is actually faster "
                "than eager before relying on it.",
                "info",
                category="compile_with_complex_model",
                yaml_keys=["optimization.compile.allow_complex"],
                always_report=True,
            )

        return HealthCheckResult(
            False,
            check_name,
            f"{compiler} is enabled on a complex/k-space arm "
            f"(signals: {', '.join(signals)}). Torchinductor cannot generate "
            "code for complex operators -- it does not fail, it falls back to "
            "eager and warns once, so the run would report a compiled "
            "configuration while executing the complex regions eagerly, "
            "possibly slower than eager throughout.",
            "error",
            category="compile_with_complex_model",
            yaml_keys=[
                "optimization.compile.enabled",
                "parallel.deepspeed.compile.enabled",
                "model.target_domain",
            ],
            fix_hint=(
                (
                    "Set optimization.compile.enabled: false. To compile the "
                    "real-valued majority anyway, set compile.regional: true and "
                    "compile.allow_complex: true, which fences the physics ops out "
                    "of the graph."
                    if torch_compile
                    # No regional opt-out here, and that is not an omission:
                    # DeepCompile compiles the whole engine graph, so there is no
                    # per-region boundary for the fences to sit on.
                    else "Set parallel.deepspeed.compile.enabled: false. DeepCompile has "
                    "no regional mode -- it compiles the whole engine graph, so the "
                    "physics fences that make optimization.compile.allow_complex "
                    "honest have nowhere to apply."
                )
                + " Complex arms get their throughput from bfloat16 AMP, "
                "optimizer.fused and ZeRO instead -- see docs/training_throughput.rst."
            ),
        )
