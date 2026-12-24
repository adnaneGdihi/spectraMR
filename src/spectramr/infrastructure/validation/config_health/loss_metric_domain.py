"""Loss block + metric domain vs loss output."""

from spectramr.infrastructure.training.utils.metric_transform import (  # noqa: I001
    IMPLEMENTED_METRIC_TRANSFORMS,
    declared_metric_transforms,
    resolve_metric_transform,
)
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class LossMetricDomainHealthChecks:
    """Loss block + metric domain vs loss output."""

    def check_metric_domain_matches_loss_output(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """Flag a metric domain that conflicts with the loss output domain — unbridged.

        Layer-1(c) of the dimension-contract plan. A k-space loss output graded by
        image-domain metrics is fine *iff* a transform (e.g. ``ifft_sense_adjoint``)
        bridges the domains first — so this check ONLY flags a declared
        ``metrics.domain`` that differs from ``losses.output_domain`` with no
        transform that will actually run. Conservative + info-level to avoid
        false-positives on the common transform-bridged pattern.

        "Will actually run" is asked of ``resolve_metric_transform`` — the same
        resolver ``MetricsMixin._apply_metric_transforms`` dispatches from. It
        used to be asked of ``bool(metrics.transform)``, which is how 236 arms
        bought an exemption from this check with a knob that had no reader: the
        declaration granted the pass, and then no transform bridged anything
        (#931). A name the dispatcher cannot execute is now its own failure —
        that config raises at validation time rather than grading the wrong
        quantity in silence (pitfall #9).
        """
        losses = getattr(config, "losses", None)
        loss_out = losses.policy.output_domain if losses else None
        metrics = getattr(config, "metrics", None)
        metric_domain = getattr(metrics, "domain", None) if metrics else None
        validation = getattr(config, "validation", None)
        resolution = resolve_metric_transform(validation, metrics)

        # Every declaration, not just the precedence winner. This check is about
        # ``metrics.domain``, and the path that reads ``metrics.domain`` is the
        # same one that dispatches ``metrics.transform`` -- so that key DOES
        # bridge here even though the validation path ignores it. What it may
        # not do is bridge with a name no branch implements.
        declared = declared_metric_transforms(validation, metrics)
        undispatchable = [
            (source, name) for source, name in declared if name not in IMPLEMENTED_METRIC_TRANSFORMS
        ]
        if undispatchable:
            return HealthCheckResult(
                passed=False,
                check_name="metric_domain_matches_loss_output",
                message=(
                    "Metric transform "
                    + ", ".join(f"{n!r} at {s}" for s, n in undispatchable)
                    + " is not implemented — no branch dispatches it, so it "
                    "silently graded the untransformed tensors. Implemented: "
                    f"{sorted(IMPLEMENTED_METRIC_TRANSFORMS)}."
                ),
                severity="error",
                category="dimension_contract",
                yaml_keys=[source for source, _ in undispatchable],
                fix_hint=(
                    "Remove the key if the output is already in the metric "
                    f"domain, or name one of {sorted(IMPLEMENTED_METRIC_TRANSFORMS)}. "
                    "Do NOT assume ifft_mag_combine meant ifft_magnitude: on an "
                    "image-domain output an IFFT produces a Fourier magnitude, "
                    "not a coil combine."
                ),
            )

        bridged = bool(declared) and not resolution.suppressed
        if bridged and loss_out and metric_domain and str(metric_domain) == str(loss_out):
            # A transform firing where the domains ALREADY agree is not a bridge
            # — it moves the metric OUT of the domain both sides declared. The
            # inverse of the facade this check used to grant, and the failure
            # mode that made aliasing ifft_mag_combine unsafe for 112 arms.
            return HealthCheckResult(
                passed=True,  # info during rollout, like the mismatch branch
                check_name="metric_domain_matches_loss_output",
                message=(
                    f"Metric domain and loss output domain already agree "
                    f"({loss_out}), yet a transform still runs "
                    + ", ".join(f"{n!r} at {s}" for s, n in declared)
                    + " — it moves the metric out of the domain both sides "
                    "declared."
                ),
                severity="info",
                category="dimension_contract",
                yaml_keys=[source for source, _ in declared] + ["metrics.domain"],
                fix_hint=("Drop the transform, or correct whichever domain declaration is wrong."),
            )

        if not loss_out or not metric_domain or bridged:
            # No declared conflict, or a transform bridges the two domains.
            return HealthCheckResult(
                passed=True,
                check_name="metric_domain_matches_loss_output",
                message="Metric/loss domains consistent or bridged by a transform.",
                severity="info",
            )
        if str(metric_domain) == str(loss_out):
            return HealthCheckResult(
                passed=True,
                check_name="metric_domain_matches_loss_output",
                message=f"Metric domain matches loss output domain ({loss_out}).",
                severity="info",
            )
        return HealthCheckResult(
            passed=True,  # info during rollout
            check_name="metric_domain_matches_loss_output",
            message=(
                f"Metric domain {metric_domain!r} differs from loss output domain "
                f"{loss_out!r} with no transform to bridge them — metrics may "
                "grade the wrong physical quantity."
            ),
            severity="info",
            category="dimension_contract",
            yaml_keys=[
                "metrics.domain",
                "validation.scoring.output_transform",
                "losses.output_domain",
            ],
            fix_hint=(
                "Set validation.scoring.output_transform (e.g. ifft_sense_adjoint) "
                "to bridge k-space→image, or align metrics.domain with "
                "losses.output_domain."
            ),
        )

    def check_loss_domain_block_match(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Block-level ``@register_loss(domain=)`` check.

        For each loss declared under a ``losses.*_losses`` list, resolve its
        registered contract through ``get_loss_capabilities`` -- the single
        retrieval surface -- and reject a placement whose domain cannot match.

        Surfaced by R20 (silent fallback): a kspace loss placed under
        image_losses compiles fine but produces meaningless gradients.

        Three outcomes, and the distinction between the last two is the point:

        * a concrete ``domain`` that differs from the block's  -> ERROR
        * ``domain_agnostic``  -> pass, permanently. ``l1``, ``l2``, ``bce`` and
          the other elementwise distances are defined on any tensor, and the
          corpus declares ``l1`` under ``image_losses`` 334 times AND under
          ``kspace_losses`` 7 times. Both are correct.
        * no annotation at all -> pass, provisionally. 104 of 214 registrations
          carry no domain, so this branch is where the check has no opinion
          rather than a favourable one.

        The agnostic branch is written out rather than left to fall through the
        unannotated one. It used to be incidental -- "agnostic" simply failed to
        map onto the ``Domain`` literal and arrived as ``None`` -- so tightening
        the unannotated branch would have silently started rejecting the
        generic losses.
        """
        results: list[HealthCheckResult] = []
        losses_cfg = getattr(config, "losses", None)
        if losses_cfg is None:
            return results
        try:
            from spectramr.config.schemas.loss import LOSS_LIST_DOMAINS
            from spectramr.models.losses.registry import (
                compatible_domains,
                get_loss_capabilities,
            )
        except Exception as e:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="loss_domain_block_match",
                    message=f"LossRegistry not importable; skipping ({e}).",
                    severity="info",
                )
            )
            return results
        any_mismatch = False
        for block_attr, expected in LOSS_LIST_DOMAINS.items():
            block = getattr(losses_cfg, block_attr, None) or []
            for entry in block:
                name = getattr(entry, "name", None) or (
                    entry.get("name") if isinstance(entry, dict) else None
                )
                if not name:
                    continue
                caps = get_loss_capabilities(name)
                if caps is None:
                    # Unregistered, or registered with no metadata. Reachability
                    # is check_loss_names_are_registered's job, not this one.
                    continue
                if caps.domain_agnostic:
                    continue
                if caps.domain is None:
                    continue
                if caps.domain == expected.value:
                    continue
                if expected.value in compatible_domains(name):
                    continue
                any_mismatch = True
                results.append(
                    HealthCheckResult(
                        passed=False,
                        check_name="loss_domain_block_match",
                        message=(
                            f"Loss '{name}' is registered with domain="
                            f"{caps.domain!r} but is declared under "
                            f"losses.{block_attr} (which grades in "
                            f"{expected.value!r}). Either move it to the "
                            "matching block or update its decorator's "
                            "compatible_with list."
                        ),
                        severity="error",
                        category="loss_misconfiguration",
                        yaml_keys=[f"losses.{block_attr}"],
                        fix_hint=(
                            f"Move '{name}' to the list grading in "
                            f"{caps.domain!r}, or pass "
                            f"compatible_with=[{expected.value!r}] in its "
                            "@register_loss decorator."
                        ),
                    )
                )
        if not any_mismatch:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="loss_domain_block_match",
                    message="All loss-block placements match registered domains.",
                    severity="info",
                )
            )
        return results
