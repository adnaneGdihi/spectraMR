"""Loss-domain consistency."""

from typing import Any

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


def _applies_forward_operator(loss_name: str) -> bool:
    """Does the registered loss take an IMAGE prediction and apply ``A`` to it itself?

    Declared on the class (``applies_forward_operator``), never inferred from the
    name: an image-output arm's ``kspace_losses`` entry is unbridged unless the loss
    says it makes the k-space it scores. An unregistered name answers no.
    """
    from spectramr.models.losses.registry import LossRegistry

    try:
        loss_cls = LossRegistry.get_loss_class(loss_name)
    except Exception:  # an unknown loss is the loss-registry check's finding
        return False
    return bool(getattr(loss_cls, "applies_forward_operator", False))


def _ei_anchor_scores(config: Any, loss_names: list[str]) -> bool:
    """Does the EI strategy expand the image output through ``A`` before these losses?"""
    from spectramr.infrastructure.training.strategies.equivariant_imaging_ops import (
        anchor_scores_kspace_losses,
    )

    return anchor_scores_kspace_losses(config, loss_names)


class LossDomainHealthChecks:
    """Loss-domain consistency."""

    def check_loss_domain_consistency(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Flag image-domain losses declared in a kspace-output config (and vice-versa).

        v6.0 declarative loss schema groups losses into ``image_losses``,
        ``kspace_losses``, ``complex_losses``. The combination must
        agree with ``losses.output_domain``. Mixing them silently breaks
        the validation metrics (the FID-on-multi-coil failure in the
        last smoke run is the prototype).
        """
        results: list[HealthCheckResult] = []
        losses_cfg = getattr(config, "losses", None)
        if losses_cfg is None:
            return results
        output_domain = losses_cfg.policy.output_domain if losses_cfg else None
        if not output_domain:
            return results

        # NB: the canonical output_domain value for complex output is
        # ``complex_image`` — that is what LossBuilder._build_list_based_losses
        # honours (it raises on any other value). The old ``complex`` key was
        # dead (no config could legally carry it) and meant a phase-aware arm
        # declaring ``output_domain: complex_image`` + ``complex_losses`` was
        # falsely flagged as a domain mismatch (smoke 2026-05-25: twin_dps,
        # ib_infonce). Key on the value the builder accepts.
        compat = {
            "image": ("image_losses",),
            "kspace": ("kspace_losses",),
            "complex_image": ("complex_losses",),
        }
        # Anything in a non-matching list is flagged. Severity depends on
        # direction:
        # - image_losses on a kspace-output model is an ERROR (the path
        #   needs to know how to invert k-space to image and that's fragile).
        # - kspace_losses on an image-output model is INFO: the schema
        #   docstring at LossConfigSchema.kspace_losses explicitly
        #   documents that an FFT bridge is inserted automatically, so
        #   this is the supported pattern, not a smell.
        # - complex_losses on an image-output model is INFO for the same
        #   reason (complex_losses docstring documents the cast).
        # Per LossBuilder._build_list_based_losses bridge matrix
        # (loss_builder.py:429-514) — mirror it EXACTLY so the audit never
        # contradicts what the builder actually does:
        #   output_domain=kspace:        image→iFFT-mag, complex→iFFT-complex
        #   output_domain=image:         complex→cast-to-complex (native-ish);
        #                                kspace is the ONLY fragile combo
        #                                (must self-FFT; no adapter bridges it)
        #   output_domain=complex_image: image→magnitude-extract, kspace→FFT
        # The only genuinely-unbridged combo left flagged as error is
        # (image, kspace_losses), matching the builder's own warning.
        bridged_combos = {
            ("kspace", "image_losses"),
            ("kspace", "complex_losses"),
            ("image", "complex_losses"),
            ("complex_image", "image_losses"),
            ("complex_image", "kspace_losses"),
        }
        # DELIBERATELY NOT LOSS_LIST_DOMAINS (#1924). Every other "walk the
        # declared lists" loop in this file is derived from that SSOT; this one is
        # not, because it is not a walk -- it is the mirror of LossBuilder's bridge
        # matrix above, and that matrix defines NO bridge into a latent: the encoder
        # that would produce one is a learned map, not a transform (see
        # LossConfigSchema.latent_losses). ``latent_losses`` is legal only with
        # ``output_domain: latent``, a combination ``compat`` does not list, so
        # adding it here would flag every correct latent arm as a domain mismatch.
        # The schema validator owns that pairing instead. If a latent bridge is ever
        # defined, add it to ``compat``/``bridged_combos`` FIRST, then to this loop.
        for attr_name in ("image_losses", "kspace_losses", "complex_losses"):
            entries = getattr(losses_cfg, attr_name, None) or []
            # F-LOSSDOMAIN-ENABLED / 2026-05-20 — only consider losses
            # whose ``enabled`` flag is True (or absent / non-explicit).
            # An ``enabled: false`` entry documents an off-by-default
            # auxiliary loss and should NOT trip the loss-domain check
            # — it never fires at runtime, so it cannot be "silently
            # ignored or break the metric path". Previously the check
            # looked at list membership alone, forcing the user to
            # delete-rather-than-comment any cross-domain placeholder.
            entries = [e for e in entries if getattr(e, "enabled", True)]
            if not entries:
                continue
            domain_of_attr = attr_name.replace("_losses", "")
            if attr_name not in compat.get(output_domain, ()):
                names = [getattr(e, "name", "<unknown>") for e in entries]
                auto_bridged = (output_domain, attr_name) in bridged_combos or (
                    (output_domain, attr_name) == ("image", "kspace_losses")
                    and (
                        all(_applies_forward_operator(name) for name in names)
                        or _ei_anchor_scores(config, names)
                        or self._strategy_fft_bridges_kspace_losses(config)
                    )
                )
                severity = "info" if auto_bridged else "error"
                if auto_bridged:
                    message = (
                        f"losses.output_domain={output_domain!r} with "
                        f"losses.{attr_name} ({names}): bridged, by LossBuilder per "
                        "schema contract, by a loss that applies the forward "
                        "operator to the image itself, by the EI anchor that "
                        "scores F S x_hat, or by a strategy that fft2c's the "
                        "image prediction before its k-space losses."
                    )
                    fix_hint = None
                else:
                    message = (
                        f"losses.output_domain={output_domain!r} but "
                        f"losses.{attr_name} is non-empty ({names}). "
                        f"Losses in {attr_name} produce {domain_of_attr}-domain "
                        "signals — they will be silently ignored or break the "
                        "metric path."
                    )
                    fix_hint = (
                        f"Move the {names} entries into "
                        f"losses.{output_domain}_losses, OR set "
                        f"losses.output_domain to {domain_of_attr!r}."
                    )
                results.append(
                    HealthCheckResult(
                        passed=auto_bridged,
                        check_name="loss_domain_consistency",
                        message=message,
                        severity=severity,
                        category="loss_domain_consistency",
                        yaml_keys=[f"losses.{attr_name}", "losses.output_domain"],
                        fix_hint=fix_hint,
                    )
                )

        if not results:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="loss_domain_consistency",
                    message=f"All loss declarations match output_domain={output_domain!r}.",
                    severity="info",
                    category="loss_domain_consistency",
                )
            )
        return results
