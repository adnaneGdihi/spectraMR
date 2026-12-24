"""Metadata, vae pretrain field, badge gates."""

from spectramr.config.schemas.data.constants import is_paired_nifti_dataset_type
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class ScientificMetadataHealthChecks:
    """Metadata, vae pretrain field, badge gates."""

    @staticmethod
    def _expected_outcome_results(meta: object) -> list[HealthCheckResult]:
        """``metadata.expected_outcome`` reads a result against ``metadata.baseline``.

        ``comparable`` stands on its own; ``floor`` and ``ceiling`` describe the
        arm's expected position relative to a comparator, so they need one. A
        floor with no baseline is a marker nothing can check.
        """
        outcome = getattr(meta, "expected_outcome", None)
        if outcome is None:
            return []
        baseline = getattr(meta, "baseline", None)
        if outcome in ("floor", "ceiling") and not baseline:
            return [
                HealthCheckResult(
                    passed=False,
                    check_name="scientific_metadata_expected_outcome",
                    message=(
                        f"metadata.expected_outcome={outcome!r} names a position relative to a "
                        "comparator, and metadata.baseline is not declared."
                    ),
                    severity="warning",
                    fix_hint=(
                        "Declare metadata.baseline (the metadata.name of the arm this one is "
                        "a floor/ceiling of), or set expected_outcome to 'comparable'."
                    ),
                )
            ]
        against = f" against baseline {baseline!r}" if baseline else ""
        return [
            HealthCheckResult(
                passed=True,
                check_name="scientific_metadata_expected_outcome",
                message=f"metadata.expected_outcome={outcome!r}{against}.",
                severity="info",
            )
        ]

    def check_scientific_metadata(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Guard the headline scientific-coherence metadata (2026-06 validation campaign).

        Active only when ``metadata.primary_metric`` is set (the first-class field
        added alongside ``hypothesis`` / ``baseline`` in ``ExperimentMetadataSchema``),
        so configs that don't use it are unaffected — forward-looking prevention of
        the *metric-mismatch* failure mode (179 findings in the inprogress sweep): a
        declared headline metric that the run never actually computes, or that
        disagrees with the metric used for model selection.
        """
        import re as _re

        results: list[HealthCheckResult] = []
        meta = getattr(config, "metadata", None)
        # TrainingSettings.metadata is ExperimentMetadataSchema (mounted 2026-09-02);
        # the dict shape it used to carry is gone with it.
        results.extend(self._expected_outcome_results(meta))
        primary = getattr(meta, "primary_metric", None)
        if not primary:
            return results

        def _base(name: object) -> str:
            s = str(name)
            if s.startswith("val_"):
                s = s[4:]
            return _re.sub(r"_\d+x$", "", s)

        val_cfg = getattr(config, "validation", None)
        declared = list((val_cfg.scoring.compute if val_cfg else None) or [])
        declared_bases = {_base(m) for m in declared}

        # ADVISORY only (severity="info", passed=True so it never gates the audit):
        # metadata.primary_metric is a free-form human label, often a loose family
        # name ("psnr") vs the precise emitted key ("val_robust_mri_psnr"), so a
        # hard equality check produces benign false positives (~34/148 configs in
        # the inprogress sweep). We surface a coherence hint without breaking smoke
        # (avoids the "migration warning breaks configs" trap). Skip prose values.
        primary_base = _base(primary)
        # A cascade aggregate (``val_<m>_mean``, ``_mean_partial``, ``val_<m>_vs_zf_mean``) is
        # emitted from the configured ``<m>``; a metric whose own name ends in ``_mean`` still
        # matches as itself.
        aggregate_base = _re.sub(r"(_vs_zf)?_mean(_partial)?$", "", primary_base)
        is_token = (" " not in str(primary)) and ("(" not in str(primary))
        not_emitted = bool(
            is_token
            and declared_bases
            and primary_base not in declared_bases
            and aggregate_base not in declared_bases
        )
        if not_emitted:
            message = (
                f"metadata.primary_metric={primary!r} is not in validation.metrics "
                f"({declared}); confirm the strategy actually emits it — otherwise "
                "the declared headline metric has no source (metric-mismatch)."
            )
            fix_hint = (
                "Add the metric to validation.metrics, or set metadata.primary_metric "
                "to a metric the resolved strategy emits."
            )
        else:
            message = f"metadata.primary_metric={primary!r} declared."
            fix_hint = None
        results.append(
            HealthCheckResult(
                passed=True,
                check_name="scientific_metadata_primary_metric",
                message=message,
                severity="info",
                category="scientific_metadata",
                yaml_keys=["metadata.primary_metric", "validation.metrics"],
                fix_hint=fix_hint,
            )
        )
        return results

    def check_vae_pretrain_autoencodes_single_field(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """A ``vae_pretrain`` arm on paired data must autoencode ONE field.

        Guards the 2026-07 ldm_two_stage_ulf_to_hf failure: a stage-1 VAE that
        sets a *translation* direction (``ulf_to_hf`` / ``hf_to_ulf``) on paired
        data trains ``Dec(Enc(input)) → different-field target`` — a degradation
        network, not an autoencoder — which corrupts the frozen stage-2 latent.
        The ``metadata.tags.type == "vae_pretrain"`` tag is the discriminator
        that SPARES the legitimate paired VAE *translators* (``complex_vae`` /
        ``disentangled_vae``), which use ``ulf_to_hf`` on purpose.
        """
        check_name = "vae_pretrain_autoencodes_single_field"
        training = getattr(config, "training", None)  # noqa: F841
        data = getattr(config, "data", None)
        mode = self._paradigm(config)
        ds_type = (getattr(data, "dataset_type", "") or "").lower()
        if mode not in ("vae", "vqvae") or not is_paired_nifti_dataset_type(ds_type):
            return HealthCheckResult(True, check_name, "Not a paired VAE arm — check N/A.", "info")
        meta = getattr(config, "metadata", None)
        tags_val = meta.get("tags") if isinstance(meta, dict) else getattr(meta, "tags", None)
        tag_type = (
            tags_val.get("type") if isinstance(tags_val, dict) else getattr(tags_val, "type", None)
        )
        if str(tag_type or "").lower() != "vae_pretrain":
            return HealthCheckResult(
                True,
                check_name,
                f"Paired VAE tagged {tag_type!r} (not vae_pretrain) — "
                "translation direction is intentional; check N/A.",
                "info",
            )
        bmode = (data.pairing.bidirectional_mode or "").lower()
        if bmode not in ("hf_to_hf", "ulf_to_ulf"):
            return HealthCheckResult(
                False,
                check_name,
                f"vae_pretrain on paired data with bidirectional_mode={bmode!r} "
                "trains Dec(Enc(input)) against a different-field target = a "
                "degradation/translation network, not an autoencoder; this "
                "corrupts the frozen stage-2 autoencoder.",
                "error",
                category="scientific_coherence",
                yaml_keys=[
                    "training.strategy_class",
                    "data.bidirectional_mode",
                    "metadata.tags.type",
                ],
                fix_hint=(
                    "Set data.bidirectional_mode: hf_to_hf (autoencode HF) or "
                    "ulf_to_ulf — input≡target, opposite arm dropped."
                ),
            )
        return HealthCheckResult(
            True,
            check_name,
            f"vae_pretrain autoencodes a single field (bidirectional_mode={bmode}).",
            "info",
        )

    def check_validation_badge_gates_complete(self, config: TrainingSettings) -> HealthCheckResult:
        """Validation badge must declare every required gate or it can never pass."""
        check_name = "validation_badge_gates_complete"
        cert = getattr(config, "certification", None)
        badge = getattr(cert, "badge", None) if cert else None
        if badge is None or not getattr(badge, "enabled", False):
            return HealthCheckResult(True, check_name, "validation badge disabled.", "info")
        required = {
            "iqm",
            "downstream",
            "hallucination",
            "conformal_coverage",
            "pathology_recall",
            "pac_bayes",
        }
        declared = set(getattr(badge, "gates", []) or [])
        missing = required - declared
        if missing:
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"validation.badge.gates is missing required gates: "
                    f"{sorted(missing)}. The regulatory-package CLI will reject "
                    f"the badge as incomplete."
                ),
                "error",
                category="incomplete_badge",
                yaml_keys=["certification.badge.gates"],
            )
        return HealthCheckResult(True, check_name, "all required gates declared.", "info")
