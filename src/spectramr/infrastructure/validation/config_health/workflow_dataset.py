"""Dataset signal domain."""

from typing import Any

from spectramr.config.settings import TrainingSettings
from spectramr.domain.workflows.declaration import declared_regime
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


def _has_enabled_pre_model_adapter(adapters: Any) -> bool:
    """True when ``adapters`` declares at least one ENABLED ``pre_model`` step.

    The narrow form of "an adapter may bridge the data domain". Only ``pre_model`` sits
    between the dataset and the model, so only it can change what domain the model
    receives; the other three hooks (``post_model``,
    ``pre_loss_target``, ``pre_metric``) run after the model has already consumed the
    input. A step with ``enabled: false`` is declared-but-skipped and bridges nothing.

    Tolerates a test double (``SimpleNamespace``, a plain dict) as well as the real
    ``AdaptersConfigSchema``, and treats "cannot tell" as "no adapter", so an
    unrecognised shape leaves the check ARMED rather than silently disarming it.
    """
    if adapters is None:
        return False
    steps = (
        adapters.get("pre_model")
        if isinstance(adapters, dict)
        else getattr(adapters, "pre_model", None)
    )
    if not steps:
        return False
    for step in steps:
        enabled = (
            step.get("enabled", True) if isinstance(step, dict) else getattr(step, "enabled", True)
        )
        if enabled:
            return True
    return False


class WorkflowDatasetHealthChecks:
    """Dataset signal domain."""

    def check_workflow_dataset_signal_domain(self, config: TrainingSettings) -> HealthCheckResult:
        """Reject a model that consumes a domain THIS dataset cannot materialise.

        The dataset-level companion to :meth:`check_workflow_signal_domain`. That
        check compares the model's ``input_domain`` against the *regime's*
        ``signal_domains`` — a permissive set of everything the regime *can* be
        (``mri_structural`` spans ``{image, kspace, complex_image}``). A k-space model
        pointed at magnitude-only mrixfields data passes it, because ``kspace`` is a
        legal structural domain in the abstract — yet the mrixfields loader never
        produces k-space, so that arm is dead on arrival.

        This check closes that gap: it compares the model's ``input_domain`` against
        the domain the *dataset_type* actually materialises
        (``data.dataset_type_domains.resolve_signal_domains_for``). A disjoint pair
        is a real mismatch the regime-level check cannot see.

        Resolved per ARM, not per ``dataset_type``: ``coil_processing_mode``
        (``rss_image`` / ``magnitude``) applies the IFFT inside the dataset's own
        transform pipeline, so those arms serve images however ``dataset_type``
        reads.

        Skips (never guesses) when: no workflow, the model declares no
        ``input_domain``, the ``dataset_type`` is unannotated, **or the arm declares
        adapters** — a ``pre_model`` adapter (e.g. ``fft_image_to_kspace``) can
        legitimately bridge an image dataset to a k-space model, and reasoning about
        that bridge is the adapter-chain composer's job, not this check's.
        """
        name = declared_regime(config)
        if name is None:
            return HealthCheckResult(
                passed=True,
                check_name="workflow_dataset_signal_domain",
                message="No workflow declared; dataset-signal-domain check skipped.",
                severity="info",
            )

        # A pre_model adapter may bridge the domain (e.g. fft_image_to_kspace), and the
        # adapter-chain composer owns that. Only pre_model, and only if it has at least
        # one ENABLED step: `adapters is not None` skipped on any adapters object at all,
        # so `adapters: {pre_metric: [...]}`, an all-disabled chain, or even `adapters: {}`
        # silently disarmed the check. That is a rule whose escape hatch is wider than
        # its rationale — the four non-pre_model hooks run after the model has already
        # consumed the data, so they cannot bridge its input domain.
        if _has_enabled_pre_model_adapter(getattr(config, "adapters", None)):
            return HealthCheckResult(
                passed=True,
                check_name="workflow_dataset_signal_domain",
                message=(
                    "Arm declares an enabled pre_model adapter that may bridge the data "
                    "domain; dataset-signal-domain check skipped (see adapter-chain "
                    "composer)."
                ),
                severity="info",
            )

        from spectramr.data.dataset_type_domains import resolve_signal_domains_for
        from spectramr.infrastructure.validation.spec_card import _derive_model_form

        data_cfg = getattr(config, "data", None)
        dataset_type = getattr(data_cfg, "dataset_type", None)
        # Arm-aware, not type-keyed: ``coil_processing_mode: rss_image`` moves the
        # IFFT inside the dataset's transform pipeline, so a `kspace` arm in that
        # mode serves IMAGES. Reading the type row alone reported 16 arms across 10
        # model families as unreadable when every one was correctly configured
        # (#1010).
        produced = resolve_signal_domains_for(data_cfg)
        from spectramr.data.dataset_type_domains import _coil_processing_mode
        from spectramr.data.signal_domain import IMAGE_DOMAIN_COIL_MODES

        _mode = _coil_processing_mode(data_cfg)
        _coil_mode = _mode if _mode in IMAGE_DOMAIN_COIL_MODES else ""
        if produced is None:
            return HealthCheckResult(
                passed=True,
                check_name="workflow_dataset_signal_domain",
                message=(
                    f"dataset_type={dataset_type!r} has no declared signal domain; "
                    "dataset-signal-domain check skipped."
                ),
                severity="info",
            )

        model_form = _derive_model_form(config)
        caps = model_form.get("capabilities") if model_form.get("present") else None
        consumed = getattr(caps, "input_domain", None) if caps else None
        if consumed is None:
            return HealthCheckResult(
                passed=True,
                check_name="workflow_dataset_signal_domain",
                message=(
                    f"model_type={model_form.get('model_type')!r} declares no "
                    "input_domain; dataset-signal-domain check skipped."
                ),
                severity="info",
            )

        consumed_set = set(consumed) if isinstance(consumed, tuple) else {consumed}
        if "image" in consumed_set and self._strategy_bridges_kspace_to_image(config):
            # The strategy applies A^H before the network (#2296), so the network
            # reads an image whatever the loader materialises.
            return HealthCheckResult(
                passed=True,
                check_name="workflow_dataset_signal_domain",
                message=(
                    f"model input_domain {sorted(consumed_set)} is reached from "
                    f"dataset_type={dataset_type!r} ({sorted(produced)}) through the "
                    "reconstruction strategy's k-space -> image adjoint."
                ),
                severity="info",
            )
        if consumed_set & set(produced):
            return HealthCheckResult(
                passed=True,
                check_name="workflow_dataset_signal_domain",
                message=(
                    f"model input_domain {sorted(consumed_set)} matches "
                    f"dataset_type={dataset_type!r} signal domain {sorted(produced)}"
                    + (
                        f" (via coil_processing_mode={_coil_mode!r}, which moves the "
                        "IFFT into the dataset's transform pipeline)."
                        if _coil_mode
                        else "."
                    )
                ),
                severity="info",
            )

        return HealthCheckResult(
            passed=False,
            check_name="workflow_dataset_signal_domain",
            message=(
                f"dataset_type={dataset_type!r} materialises {sorted(produced)}, but "
                f"model_type={model_form.get('model_type')!r} consumes "
                f"{sorted(consumed_set)} — the two are disjoint, so this model cannot "
                "read what this dataset produces (the regime permits the model's "
                "domain in the abstract, but this data never yields it)."
            ),
            severity="error",
            category="workflow",
            yaml_keys=["workflow.regime", "data.dataset_type", "model.model_type"],
            fix_hint=(
                f"Point at data that materialises one of {sorted(consumed_set)}, pick a "
                f"model whose input_domain includes one of {sorted(produced)}, or add a "
                "pre_model adapter that bridges the two (e.g. fft_image_to_kspace)."
            ),
        )
