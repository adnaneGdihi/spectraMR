"""LCAH hypernetwork, DL-BAE dispersion."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.physics.dispersion import magnitude_stack_unknowns
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class ContrastAgnosticHealthChecks:
    """LCAH hypernetwork, DL-BAE dispersion."""

    def check_acq_hypernetwork_config(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Tier-1 checks for LCAH (contrast/field-agnostic bundle M3).

        Only fires when ``training.acq_hypernetwork`` is present. Validates:

        * ``acq_vector_present`` (ERROR) — the data pipeline actually emits the
          acquisition vector the hypernetwork is conditioned on. Without it the
          run trains a constant FiLM and the certificate means nothing;
        * ``spectral_norm_enabled`` (WARNING) — the Lipschitz certificate is
          *void* without spectral normalisation, so an ablation is allowed but
          must be visible.
        """
        results: list[HealthCheckResult] = []
        training = getattr(config, "training", None)
        acq = getattr(training, "acq_hypernetwork", None) if training else None
        if acq is None:
            return results

        def _get(name: str, default=None):
            if isinstance(acq, dict):
                return acq.get(name, default)
            return getattr(acq, name, default)

        acquisition_key = str(_get("acquisition_key", "acquisition") or "acquisition")
        # The per-sample (TE, TR, TI, FA, B0) seam is
        # ``data.acquisition_metadata`` — the same block AcquisitionEmbedding and
        # BlochConsistencyLoss consume. `multi_contrast.acquisition_params`
        # carries fixed per-CLASS rows instead, which is enough to condition an
        # arm whose protocol is constant per contrast.
        data = getattr(config, "data", None)
        acq_meta = getattr(data, "acquisition_metadata", None) if data else None
        per_sample = bool(getattr(acq_meta, "enabled", False))
        multi_contrast = getattr(data, "multi_contrast", None) if data else None
        per_class = bool(getattr(multi_contrast, "acquisition_params", None))
        exposes = per_sample or per_class
        route = (
            "data.acquisition_metadata.enabled"
            if per_sample
            else ("data.multi_contrast.acquisition_params" if per_class else "none")
        )
        results.append(
            HealthCheckResult(
                passed=exposes,
                check_name="acq_vector_present",
                message=(
                    f"Acquisition vector route: {route}; LCAH conditions on "
                    f"batch['{acquisition_key}']."
                ),
                severity="info" if exposes else "error",
                category="acq_hypernetwork",
                yaml_keys=[
                    "data.acquisition_metadata.enabled",
                    "data.multi_contrast.acquisition_params",
                    "training.acq_hypernetwork.acquisition_key",
                ],
                fix_hint=(
                    None
                    if exposes
                    else (
                        "Set data.acquisition_metadata.enabled: true (per-sample "
                        "TE/TR/TI/FA/B0), or declare "
                        "data.multi_contrast.acquisition_params for a "
                        "fixed-per-contrast protocol. Without either, the "
                        "hypernetwork trains a constant FiLM."
                    )
                ),
            )
        )

        # The network is built from model.model_kwargs, so that is what the check reads.
        model_kwargs = getattr(getattr(config, "model", None), "model_kwargs", None) or {}
        spectral_norm = bool(model_kwargs.get("use_spectral_norm", True))
        results.append(
            HealthCheckResult(
                passed=spectral_norm,
                check_name="spectral_norm_enabled",
                message=(
                    "Spectral norm on; Lipschitz certificate valid."
                    if spectral_norm
                    else "use_spectral_norm=false — the LCAH certificate is VOID for this arm."
                ),
                severity="info" if spectral_norm else "warning",
                category="acq_hypernetwork",
                yaml_keys=["model.model_kwargs.use_spectral_norm"],
                fix_hint=(
                    None
                    if spectral_norm
                    else (
                        "Set model.model_kwargs.use_spectral_norm: true, or keep "
                        "it off deliberately and do not report a certified radius."
                    )
                ),
            )
        )
        return results

    def check_dispersion_bloch_ae_config(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Tier-1 checks for DL-BAE (contrast/field-agnostic bundle M4).

        Only fires when ``training.dispersion_bloch_ae`` is present. Validates:

        * ``dispersion_identifiability`` (ERROR) — one magnitude per field must
          determine the ``2P+3`` latent constants per voxel, so the arm needs
          ``M >= 2P+3`` *distinct* fields (#2417). Below that the fit is
          rank-deficient and the recovered latent is meaningless, which no amount
          of training fixes;
        * ``dispersion_protocol_declared`` (ERROR) — ``model.model_kwargs`` names
          one positive TR and TE per field, since the render depends on both (#1712);
        * ``dispersion_monotonicity_weight_positive`` (WARNING) — with the
          hinge disabled the fit may land on a physically impossible
          ``dT1/dB0 < 0``, voiding cross-field extrapolation.
        """
        results: list[HealthCheckResult] = []
        training = getattr(config, "training", None)
        dl = getattr(training, "dispersion_bloch_ae", None) if training else None
        if dl is None:
            return results

        def _get(name: str, default=None):
            if isinstance(dl, dict):
                return dl.get(name, default)
            return getattr(dl, name, default)

        model = getattr(config, "model", None)
        kwargs = getattr(model, "model_kwargs", None)
        kwargs = kwargs if isinstance(kwargs, dict) else {}
        n_pools = int(kwargs.get("num_pools", 1) or 1)
        fields = tuple(kwargs.get("fields_present") or ())
        distinct = len({float(b) for b in fields})
        required = magnitude_stack_unknowns(n_pools)
        identifiable = distinct >= required
        results.append(
            HealthCheckResult(
                passed=identifiable,
                check_name="dispersion_identifiability",
                message=(
                    f"num_pools={n_pools} has {required} unknowns per voxel and needs "
                    f"M >= {required} distinct fields; fields_present supplies {distinct}."
                ),
                severity="info" if identifiable else "error",
                category="dispersion_bloch_ae",
                yaml_keys=[
                    "model.model_kwargs.num_pools",
                    "model.model_kwargs.fields_present",
                ],
                fix_hint=(
                    None
                    if identifiable
                    else (
                        f"Add fields so fields_present names >= {required} distinct B0 "
                        "values, or reduce num_pools (one pool needs 5 fields)."
                    )
                ),
            )
        )

        n_render = len(fields)
        bad = []
        for key in ("repetition_times_s", "echo_times_s"):
            times = kwargs.get(key)
            ok = isinstance(times, list | tuple) and len(times) == n_render
            if not (ok and all(isinstance(t, int | float) and t > 0 for t in times)):
                bad.append(key)
        results.append(
            HealthCheckResult(
                passed=not bad,
                check_name="dispersion_protocol_declared",
                message=(
                    "per-field TR/TE declared for every field."
                    if not bad
                    else f"model.model_kwargs {bad} must name one positive time (s) per "
                    f"field ({n_render}); the render has no default protocol."
                ),
                severity="info" if not bad else "error",
                category="dispersion_bloch_ae",
                yaml_keys=[f"model.model_kwargs.{k}" for k in bad],
                fix_hint=(
                    None
                    if not bad
                    else "Declare the acquisition TR and TE of each field, in fields_present order."
                ),
            )
        )

        mono_weight = float(_get("monotonicity_weight", 1.0) or 0.0)
        mono_on = mono_weight > 0.0
        results.append(
            HealthCheckResult(
                passed=mono_on,
                check_name="dispersion_monotonicity_weight_positive",
                message=(
                    f"monotonicity_weight={mono_weight} enforces dT1/dB0 >= 0."
                    if mono_on
                    else "monotonicity_weight=0 — dT1/dB0 >= 0 is NOT enforced."
                ),
                severity="info" if mono_on else "warning",
                category="dispersion_bloch_ae",
                yaml_keys=["training.dispersion_bloch_ae.monotonicity_weight"],
                fix_hint=(
                    None
                    if mono_on
                    else (
                        "Set training.dispersion_bloch_ae.monotonicity_weight > 0, or "
                        "keep it at 0 deliberately and do not claim cross-field transfer."
                    )
                ),
            )
        )
        return results
