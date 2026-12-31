"""Advertised options, knob applicability, discarded keys."""

from typing import Any

from spectramr.config.settings import TrainingSettings
from spectramr.domain.workflows.declaration import declared_regime
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult

_ABSENT = object()


def _dict_path_get(kwargs: Any, key: str) -> Any:
    """``kwargs["a"]["b"]`` for ``key="a.b"`` (an OPTION_SCHEMA key may name a nested option)."""
    node = kwargs
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return _ABSENT
        node = node[part]
    return node


class OptionSurfaceHealthChecks:
    """Advertised options, knob applicability, discarded keys."""

    # ------------------------------------------------------------------
    # Tier-1 audit-ladder additions (2026-05-03 spec):
    # - check_advertised_options:    forbid silent model fallbacks
    # - check_loss_domain_consistency: image losses vs output_domain
    # - check_amp_grad_clip_interaction: AMP + manual unscale_ trap
    # ------------------------------------------------------------------

    def check_advertised_options(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Reject ``model_kwargs`` that are not in a model's advertised set.

        A model may declare an ``OPTION_SCHEMA`` class attribute mapping
        kwarg names to allowed values, e.g.::

            class MyModel(nn.Module):
                OPTION_SCHEMA = {"attention_type": ["spatial", "cross"]}

        If the YAML sets ``model.model_kwargs.attention_type='dual_domain'``
        and the model's ``OPTION_SCHEMA["attention_type"]`` does not
        include it, this check raises a hard error rather than letting
        the model silently fall back to ``"spatial"`` at runtime.

        Models without an ``OPTION_SCHEMA`` attribute are skipped
        (backward compatible).
        """
        results: list[HealthCheckResult] = []
        model_cfg = getattr(config, "model", None)
        if model_cfg is None:
            return results
        model_type = getattr(model_cfg, "model_type", None)
        kwargs = getattr(model_cfg, "model_kwargs", None) or {}
        if model_type is None or not kwargs:
            return results

        try:
            from spectramr.models.registry import get_model_class  # lazy

            cls = get_model_class(model_type)
        except Exception:
            return results  # registry missing — caught by check_model_registry

        schema = getattr(cls, "OPTION_SCHEMA", None) or {}

        declared = {key: _dict_path_get(kwargs, key) for key in schema}
        declared = {key: value for key, value in declared.items() if value is not _ABSENT}
        for key, allowed in schema.items():
            if key not in declared:
                continue
            value = declared[key]
            if value not in allowed:
                results.append(
                    HealthCheckResult(
                        passed=False,
                        check_name="advertised_options",
                        message=(
                            f"model.model_kwargs.{key}={value!r} is not in the "
                            f"advertised set for {model_type!r}: {sorted(allowed)}. "
                            "Silent fallbacks are forbidden."
                        ),
                        severity="error",
                        category="advertised_options",
                        yaml_keys=[f"model.model_kwargs.{key}"],
                        fix_hint=(
                            f"Set model.model_kwargs.{key} to one of "
                            f"{sorted(allowed)} OR add {value!r} to "
                            f"{model_type}.OPTION_SCHEMA[{key!r}]."
                        ),
                    )
                )
        # Only claim a pass when an advertised set was actually consulted.
        # A model with no OPTION_SCHEMA (or one whose schema covers none of the
        # declared kwargs) is SKIPPED, exactly as this method's docstring says.
        # Emitting "All model_kwargs are in the advertised set" for a model whose
        # advertised set was never read asserts a fact the check did not
        # establish -- a confident green with nothing behind it, which is the
        # pitfall-#16 shape this checker exists to catch. `audit` is --strict by
        # default, so an unfounded `info` is not harmless: it is the reassuring
        # noise that hides the real finding. Issue #284.
        checked = sorted(declared)
        if checked and not results:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="advertised_options",
                    message=(
                        f"All checked {model_type} model_kwargs are in the "
                        f"advertised set: {checked}."
                    ),
                    severity="info",
                    category="advertised_options",
                )
            )
        return results

    def check_declared_keys_are_not_discarded(self, config: TrainingSettings) -> HealthCheckResult:
        """Surface keys the YAML declares that the schema silently discarded.

        A block with ``extra="ignore"`` accepts an unknown key, drops it before
        the model exists, and says nothing. The YAML still shows it; the run
        never sees it. That is issue #550's mechanism, and it is invisible to
        every other check here because the resolved config is *correct* -- the
        value simply is not in it. Measured across ``experiments/``: 26 phantom
        keys under ``logging:`` across **1,154 declarations** (419 arms set
        ``project_name``, 417 set ``enable_wandb``, neither exists) and 125 more
        under ``undersampling:`` -- issues #675 and #681, which this closes.

        Some of them look load-bearing: ``data.input_hr_dir`` /
        ``data.input_lr_dir`` are declared and discarded on real arms, so the
        run reads whatever the schema's own fields resolve to instead.

        **Advisory, deliberately.** The corpus has ~1,279 of these, so a
        ``warning`` would exit 2 under the strict smoke wrapper (pitfall #10)
        and fail hundreds of arms at once for something that changes no
        behaviour. Same polarity as ``check_workflow_declared``: report it,
        ratchet to error once the corpus is drained. Issue #674's leaf-name
        blindness is unrelated -- this reads the ledger's dotted paths.

        Reads ``ExecutionLedger.current()``, which ``spectramr audit`` arms before
        resolving the config. When no ledger is active the answer is **"not
        measured"**, never "none found" -- a check that cannot tell those apart
        is the silence this one exists to break.
        """
        try:
            from spectramr.core.execution_ledger import (
                ExecutionLedger,
                SubstitutionClass,
            )
        except Exception:  # pragma: no cover - core is always importable
            return HealthCheckResult(
                passed=True,
                check_name="declared_keys_are_not_discarded",
                message="execution ledger unavailable; discarded keys NOT measured.",
                severity="info",
            )

        ledger = ExecutionLedger.current()
        if ledger is None:
            return HealthCheckResult(
                passed=True,
                check_name="declared_keys_are_not_discarded",
                message=(
                    "no execution ledger armed for this load, so discarded keys "
                    "were NOT measured. This is not a clean result. Arm one with "
                    "ExecutionLedger.begin_run() before TrainingSettings.from_yaml()."
                ),
                severity="info",
            )

        dropped = [
            sub.path
            for sub in ledger.substitutions
            if sub.class_id is SubstitutionClass.EXTRA_IGNORE_DROPPED
        ]
        if not dropped:
            return HealthCheckResult(
                passed=True,
                check_name="declared_keys_are_not_discarded",
                message="every declared key reached the resolved config.",
                severity="info",
            )

        shown = ", ".join(sorted(dropped)[:8])
        more = f" (+{len(dropped) - 8} more)" if len(dropped) > 8 else ""
        return HealthCheckResult(
            passed=True,  # advisory until the corpus is drained; see docstring
            check_name="declared_keys_are_not_discarded",
            message=(
                f"{len(dropped)} declared key(s) were discarded by an "
                f"extra='ignore' block and the run never sees them: {shown}{more}"
            ),
            severity="info",
            category="schema",
            yaml_keys=sorted(dropped),
            fix_hint=(
                "Delete the key, or declare it on the schema block if it is "
                "meant to be read. The YAML currently advertises a knob that "
                "does nothing (pitfall #15)."
            ),
        )

    def check_strategy_knobs_are_read(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Report ``training:`` keys the declared strategy never reads.

        Advisory (``info``): existing arms carry such keys, and a ``warning`` would exit 2.
        Only a strategy that declares ``read_training_extras`` on its own class is checked.
        """
        training = config.training
        if training is None or not training.model_extra:
            return []
        strategy = self._resolve_strategy_class(config)
        known = None if strategy is None else strategy.__dict__.get("read_training_extras")
        unread = [] if known is None else sorted(set(training.model_extra) - known)
        if not unread:
            return []
        keys = [f"training.{name}" for name in unread]
        return [
            HealthCheckResult(
                passed=True,
                check_name="strategy_knobs_are_read",
                message=f"{strategy.__name__} never reads: {', '.join(keys)}",
                severity="info",
                category="schema",
                yaml_keys=keys,
                fix_hint="Delete the key, or move it to the block that owns it.",
            )
        ]

    def check_knob_applicability(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Reject a config block enabled outside the regime it is meaningful for.

        Catches the inert-knob trap: an ``mrf:`` block under ``mri_structural``,
        or ``data.quantitative`` enabled when the arm is not mapping
        parameters. Driven by the SSOT table in
        ``spectramr.domain.workflows.knobs``.
        """
        results: list[HealthCheckResult] = []
        regime = declared_regime(config)
        if regime is None:
            return results

        from spectramr.domain.workflows.knobs import KNOB_APPLICABILITY

        def _resolve(path: str) -> object | None:
            obj: object | None = config
            for part in path.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    return None
            return obj

        for knob in KNOB_APPLICABILITY:
            block = _resolve(knob.path)
            if block is None:
                continue
            enabled = (
                True if knob.enabled_key is None else bool(getattr(block, knob.enabled_key, False))
            )
            if not enabled:
                continue
            if regime not in knob.regimes:
                allowed = sorted(r.value for r in knob.regimes)
                results.append(
                    HealthCheckResult(
                        passed=False,
                        check_name="knob_applicability",
                        message=(
                            f"Config block {knob.path!r} is enabled but is only "
                            f"meaningful for regimes {allowed}; the declared "
                            f"regime is {regime.value!r}. It would be an inert "
                            "knob that silently does nothing."
                        ),
                        severity="error",
                        category="workflow",
                        yaml_keys=[knob.path],
                        fix_hint=(f"Remove {knob.path!r}, or declare a regime in {allowed}."),
                    )
                )

        if not results:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="knob_applicability",
                    message="All enabled regime-gated knobs match the declared regime.",
                    severity="info",
                )
            )
        return results
