"""Field cocycle, Bloch synth."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class BlochArmHealthChecks:
    """Field cocycle, Bloch synth."""

    def check_field_cocycle_arm(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Tier-1 guards for the cocycle-consistent unified operator (idea 4.2).

        Enforces the three preconditions that keep the arm scientifically coherent:
        (1) a non-trivial fidelity/adversarial term so identity+cocycle cannot
        collapse to ``G=Id`` (pitfall #20); (2) the reference field lies in range;
        (3) the generator is the registered *unified* single model (no per-field
        routing) — the static form of the Task-3 anti-ensemble requirement.
        """
        results: list[HealthCheckResult] = []
        training = getattr(config, "training", None)
        mode = self._paradigm(config)
        strat = (getattr(training, "strategy_class", "") or "") if training else ""
        if "field_cocycle" not in (mode, strat):
            return [
                HealthCheckResult(
                    True,
                    "field_cocycle_arm",
                    "not a field_cocycle arm.",
                    "info",
                )
            ]
        cfg = getattr(training, "field_cocycle", None)

        def _w(name: str, default: float) -> float:
            return float(getattr(cfg, name, default)) if cfg is not None else default

        cocycle = _w("cocycle_weight", 1.0)
        identity = _w("identity_weight", 0.5)
        # With losses.gan declared the strategy reads the resolved weight table, not the training block.
        losses = getattr(config, "losses", None)
        adv_keys = ["training.field_cocycle.adversarial_weight"]
        if getattr(losses, "gan", None) is not None:
            from spectramr.models.losses.weights import build_loss_weight_table

            spec = build_loss_weight_table(losses).get("adversarial")
            adversarial = float(spec.weight) if spec is not None else 0.0
            adv_keys = ["losses.gan.lambda_adv", "losses.gan.enable_adversarial"]
        else:
            adversarial = _w("adversarial_weight", 1.0)
        # (1) fidelity/adversarial must carry weight — paired L1 is always on in the
        # strategy, so the operative additional guard is a resolved adversarial weight > 0.
        if (cocycle + identity) > 0 and adversarial <= 0:
            results.append(
                HealthCheckResult(
                    False,
                    "field_cocycle_fidelity_nonzero",
                    "cocycle/identity terms are active but the resolved adversarial weight is 0; "
                    "identity+cocycle alone admit the trivial G=Id solution.",
                    "error",
                    category="degenerate_solution",
                    yaml_keys=adv_keys,
                    fix_hint="give the adversarial term a weight > 0 (losses.gan.lambda_adv with "
                    "enable_adversarial: true, or training.field_cocycle.adversarial_weight when "
                    "no losses.gan is declared); the paired L1 is always on and the adversarial "
                    "term breaks the tie.",
                )
            )
        else:
            results.append(
                HealthCheckResult(
                    True,
                    "field_cocycle_fidelity_nonzero",
                    "a non-trivial fidelity/adversarial term is present.",
                    "info",
                )
            )
        # (2) reference field in range (config validator also enforces; belt+braces).
        ref = _w("reference_field_tesla", 3.0)
        fmin = _w("field_min_tesla", 0.1)
        fmax = _w("field_max_tesla", 7.0)
        if not (fmin <= ref <= fmax):
            results.append(
                HealthCheckResult(
                    False,
                    "field_cocycle_reference_in_range",
                    f"reference_field_tesla={ref} is outside [{fmin}, {fmax}].",
                    "error",
                    category="config",
                    yaml_keys=["training.field_cocycle.reference_field_tesla"],
                    fix_hint="the trivialising reference field must lie within the log-field axis.",
                )
            )
        else:
            results.append(
                HealthCheckResult(
                    True,
                    "field_cocycle_reference_in_range",
                    f"reference_field_tesla={ref} ∈ [{fmin}, {fmax}].",
                    "info",
                )
            )
        # (3) single-model / anti-ensemble: the generator must be a registered model
        # advertising is_unified_single_model=True.
        model_type = getattr(getattr(config, "model", None), "model_type", None)
        unified = False
        try:
            from spectramr.models.registry import get_model_class

            unified = bool(
                getattr(get_model_class(str(model_type)), "is_unified_single_model", False)
            )
        except Exception:
            # Registry not populated in this context: fall back to the known unified
            # generator name so the guard still fires on an obviously-wrong model.
            unified = model_type == "field_cocycle_generator"
        if not unified:
            results.append(
                HealthCheckResult(
                    False,
                    "field_cocycle_single_model",
                    f"model_type={model_type!r} does not advertise "
                    "is_unified_single_model=True; Task 3 forbids per-field routing / "
                    "functional ensembles.",
                    "error",
                    category="facade",
                    yaml_keys=["model.model_type"],
                    fix_hint="use the unified field_cocycle_generator (one conditioned "
                    "generator realises every ordered field pair).",
                )
            )
        else:
            results.append(
                HealthCheckResult(
                    True,
                    "field_cocycle_single_model",
                    f"model_type={model_type!r} is a unified single model.",
                    "info",
                )
            )
        return results

    def check_bloch_synth_arm(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Tier-1 guards for the relaxometry + Bloch-synthesis arm (idea 2.1).

        (1) identifiability: at least 3 source contrasts AND ``model.in_channels``
        matching the stacked count (Proposition 3, J>=3); (2) the dispersion envelope
        is physiological. Target-field range and the ``segmenter='none' => seg=0`` rule
        are enforced at config-load by ``BlochSynthConfig``.
        """
        results: list[HealthCheckResult] = []
        training = getattr(config, "training", None)
        mode = self._paradigm(config)
        strat = (getattr(training, "strategy_class", "") or "") if training else ""
        if "bloch_synth" not in (mode, strat):
            return [HealthCheckResult(True, "bloch_synth_arm", "not a bloch_synth arm.", "info")]
        cfg = getattr(training, "bloch_synth", None)
        contrasts = list(getattr(cfg, "source_contrasts", []) or []) if cfg else []
        in_ch = getattr(getattr(config, "model", None), "in_channels", None)
        n = len(contrasts)
        if n < 3:
            results.append(
                HealthCheckResult(
                    False,
                    "bloch_synth_source_contrast_count",
                    f"only {n} source contrast(s) declared; the relaxometry inversion "
                    "is under-determined (Proposition 3 needs J>=3).",
                    "error",
                    category="hypothesis_untestable",
                    yaml_keys=["training.bloch_synth.source_contrasts"],
                    fix_hint="declare at least 3 source contrasts (e.g. "
                    "[T1w, T2w, FLAIR]) and set model.in_channels to match.",
                )
            )
        elif in_ch is not None and int(in_ch) != n:
            results.append(
                HealthCheckResult(
                    False,
                    "bloch_synth_source_contrast_count",
                    f"model.in_channels={in_ch} != len(source_contrasts)={n}; the "
                    "encoder input would not match the stacked contrast tensor.",
                    "error",
                    category="config",
                    yaml_keys=[
                        "model.in_channels",
                        "training.bloch_synth.source_contrasts",
                    ],
                    fix_hint=f"set model.in_channels: {n}.",
                )
            )
        else:
            results.append(
                HealthCheckResult(
                    True,
                    "bloch_synth_source_contrast_count",
                    f"{n} source contrasts, model.in_channels={in_ch} (J>=3 identifiable).",
                    "info",
                )
            )
        # dispersion envelope sanity (physiological ~ [0.2, 0.5]).
        bounds = getattr(cfg, "dispersion_beta_bounds", (0.3, 0.4)) if cfg else (0.3, 0.4)
        lo, hi = float(bounds[0]), float(bounds[1])
        if lo < 0.2 or hi > 0.5:
            results.append(
                HealthCheckResult(
                    False,
                    "bloch_synth_dispersion_bounds",
                    f"dispersion_beta_bounds=({lo}, {hi}) exceed the physiological "
                    "envelope ~[0.2, 0.5] (Rooney et al.).",
                    "warning",
                    category="physics",
                    yaml_keys=["training.bloch_synth.dispersion_beta_bounds"],
                    fix_hint="keep beta bounds within the measured field-dispersion range.",
                )
            )
        else:
            results.append(
                HealthCheckResult(
                    True,
                    "bloch_synth_dispersion_bounds",
                    f"dispersion_beta_bounds=({lo}, {hi}) ∈ physiological envelope.",
                    "info",
                )
            )
        # seg-consistency ramp with no segmenter is an inert facade (#16): the static
        # seg=0 rule is config-load-enforced, but a loss_schedule ramp on it is not.
        backend = str(getattr(cfg, "segmenter_backend", "label_dice") or "label_dice")
        sched = getattr(config, "loss_schedule", None)
        if backend == "none" and sched is not None and getattr(sched, "enabled", False):
            seg_targets = {
                getattr(r, "target", None) for r in getattr(sched, "rules", []) or []
            } & {"seg_consistency", "segmentation_dice"}
            if seg_targets:
                results.append(
                    HealthCheckResult(
                        False,
                        "bloch_synth_seg_ramp_requires_segmenter",
                        f"loss_schedule ramps {sorted(seg_targets)} but "
                        "segmenter_backend='none', so the seg-consistency term is a "
                        "no-op (returns 0) — an advertised-but-inert curriculum.",
                        "error",
                        category="facade",
                        yaml_keys=[
                            "training.bloch_synth.segmenter_backend",
                            "loss_schedule.rules",
                        ],
                        fix_hint="set segmenter_backend: label_dice (or drop the seg ramp).",
                    )
                )
        return results
