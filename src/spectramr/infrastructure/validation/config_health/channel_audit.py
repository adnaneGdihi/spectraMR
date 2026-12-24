"""Channel audit assumptions."""

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.coil_plan import coil_mode_of
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class ChannelAuditHealthChecks:
    """Channel audit assumptions."""

    # ─────────────────────────────────────────────────────────────── #
    # F7 / 2026-05-17 round 4 — audit-assumption transparency
    #
    # ``check_domain_alignment`` (Tier-1) statically derives the
    # expected per-sample channel count from
    # ``data.coil_processing_mode + dataset_type`` and compares it to
    # ``model.in_channels``. Three known blind spots let configs slip
    # past the audit and fail at runtime with ``[DomainMismatch]``
    # (63 hits in 2026-05-16 smoke):
    #
    #   1. Models in ``_INPUT_CONCAT_MODELS`` bypass the strict
    #      equality check (runtime concat changes the input shape).
    #      Today: silent info. After F7: warning, so ``--strict``
    #      flags the bypass.
    #   2. ``adapters.pre_model`` chains run BETWEEN the
    #      coil-processing op and the model, so the static channel
    #      derivation may be wrong even when the YAML "looks right".
    #   3. ``coil_processing_mode='none'`` defers the channel count
    #      to the per-file h5 header — the audit cannot resolve it.
    #
    # Audit anchor: TODO/audit/smoke_audit_20260516.md §F7.
    # ─────────────────────────────────────────────────────────────── #

    def check_channel_audit_assumptions(
        self,
        config: TrainingSettings,
    ) -> list[HealthCheckResult]:
        """Make channel-audit blind spots visible to ``--strict`` mode.

        Returns one ``warning``-severity result per blind spot
        encountered, plus an ``info`` result when the static
        derivation is sufficient (no blind spot triggered). The smoke
        wrapper runs ``--strict``, so each warning hard-gates the
        train invocation, surfacing configs that would otherwise pass
        Tier 0+1 and crash at the first training batch.
        """
        check_name = "channel_audit_assumptions"
        results: list[HealthCheckResult] = []

        model = getattr(config, "model", None)
        data = getattr(config, "data", None)
        adapters = getattr(config, "adapters", None)

        model_type = (getattr(model, "model_type", "") or "") if model is not None else ""
        if self._expects_input_concat(model):
            in_ch = getattr(model, "in_channels", None)
            # F6 / 2026-05-20 — input-concat is *by design* (the strategy
            # advertises it in _INPUT_CONCAT_MODELS). When the user has
            # explicitly set ``model.in_channels``, the static check has
            # nothing further to verify; surfacing this as a strict-mode
            # warning produced 70 spurious failures in the 2026-05-19
            # smoke run. Demote to ``info`` so --probe / runtime DC check
            # remain the source of truth.
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name=check_name,
                    message=(
                        f"model_type={model_type!r} is in "
                        f"_INPUT_CONCAT_MODELS and this arm's model_kwargs "
                        f"resolve to an actual concat (#1387) — the strategy "
                        f"concatenates extra conditioning channels onto "
                        f"the input at runtime, so check_domain_alignment "
                        f"bypassed strict equality. "
                        f"model.in_channels={in_ch} is the declared "
                        f"PRE-concat width; the backbone is built wider. The "
                        f"runtime [DomainMismatch] check at "
                        f"strategies/base.py:660 remains the source of truth."
                    ),
                    severity="info",
                    category="audit_assumption_unverified",
                    yaml_keys=["model.model_type", "model.in_channels"],
                    fix_hint=(
                        "Run `python -m spectramr.cli audit --probe` to verify "
                        "the post-concat shape via a synthetic forward "
                        "pass when changing model_kwargs."
                    ),
                )
            )

        pre_model_chain = getattr(adapters, "pre_model", None) if adapters is not None else None
        if pre_model_chain:
            adapter_names = [getattr(step, "name", None) for step in pre_model_chain]
            adapter_names = [n for n in adapter_names if n]
            # F6b / 2026-05-20 — when every adapter in the chain has a
            # deterministic, audit-known channel transform (entries in
            # ``_ADAPTER_CHANNEL_EFFECTS``), the static channel check
            # ``check_adapter_chain_channel_resolution`` already verifies
            # the resolved width — no blind spot remains. Demote to
            # ``info``; reserve the strict-mode warning for chains that
            # contain at least one unknown-effect adapter.
            all_known = bool(adapter_names) and all(
                n in self._ADAPTER_CHANNEL_EFFECTS for n in adapter_names
            )
            if all_known:
                results.append(
                    HealthCheckResult(
                        passed=True,
                        check_name=check_name,
                        message=(
                            f"adapters.pre_model chain "
                            f"({','.join(adapter_names)}) is entirely "
                            f"composed of audit-known channel-transform "
                            f"adapters; check_adapter_chain_channel_resolution "
                            f"covers the post-adapter width statically."
                        ),
                        severity="info",
                        category="audit_assumption_resolved",
                        yaml_keys=["adapters.pre_model", "model.in_channels"],
                        fix_hint=None,
                    )
                )
            else:
                unknown = [n for n in adapter_names if n not in self._ADAPTER_CHANNEL_EFFECTS]
                results.append(
                    HealthCheckResult(
                        passed=False,
                        check_name=check_name,
                        message=(
                            f"adapters.pre_model declared "
                            f"({len(pre_model_chain)} step(s): "
                            f"{','.join(adapter_names) or '?'}); "
                            f"{len(unknown)} adapter(s) lack a registered "
                            f"channel-effect entry ({','.join(unknown)}). "
                            f"The static check_domain_alignment derivation "
                            f"may not reflect the actual input shape the "
                            f"model receives. Verify via --probe or by "
                            f"inspecting first-batch shape in the train log."
                        ),
                        severity="warning",
                        category="audit_assumption_unverified",
                        yaml_keys=["adapters.pre_model", "model.in_channels"],
                        fix_hint=(
                            "If the pre_model adapters are channel-preserving "
                            "(e.g. identity), annotate that in a YAML comment "
                            "next to the chain. Otherwise rerun audit with "
                            "--probe to confirm the post-adapter shape "
                            "matches model.in_channels."
                        ),
                    )
                )

        coil_mode = coil_mode_of(data)
        if coil_mode == "none":
            in_ch = getattr(model, "in_channels", None) if model is not None else None
            target_ch = data.domain.target_channels if data is not None else None
            # F6c / 2026-05-20 — when the user has explicitly declared
            # ``data.domain.target_channels``, they've stated the expected
            # per-sample channel count even though the file header is
            # the runtime source of truth. Demote to ``info`` IF
            # ``in_channels`` matches ``target_channels``; the runtime
            # DomainMismatch check still guards the actual header value.
            if in_ch is not None and target_ch is not None and int(in_ch) == int(target_ch):
                results.append(
                    HealthCheckResult(
                        passed=True,
                        check_name=check_name,
                        message=(
                            f"coil_processing_mode='none'; "
                            f"model.in_channels={in_ch} matches "
                            f"data.domain.target_channels={target_ch}, so the "
                            f"static channel count is consistent with the "
                            f"user-declared expectation. Runtime "
                            f"[DomainMismatch] check remains the source "
                            f"of truth for the actual h5 header."
                        ),
                        severity="info",
                        category="audit_assumption_resolved",
                        yaml_keys=[
                            "data.coil_processing_mode",
                            "data.domain.target_channels",
                            "model.in_channels",
                        ],
                        fix_hint=None,
                    )
                )
            else:
                # F32 / 2026-05-22 — this is an *unverifiable assumption*, not a
                # defect: coil_processing_mode='none' deliberately defers the
                # per-sample channel count to the h5 header, and for asymmetric
                # recon (e.g. 8-coil k-space input → 1-channel magnitude target)
                # there is NO static way to confirm it — in_channels (input
                # coils) legitimately differs from target_channels (output
                # magnitude). Emitting it at ``warning`` made ``--strict`` exit
                # 2 and hard-gate 33 intentional multi-coil arms in smoke
                # 20260521 (every exp_11* / baseline_* / conformal arm). The
                # runtime [DomainMismatch] check at strategies/base.py:660 is
                # the real source of truth, so this is informational: keep the
                # guidance message but don't fail the audit.
                results.append(
                    HealthCheckResult(
                        passed=True,
                        check_name=check_name,
                        message=(
                            f"coil_processing_mode='none' defers the channel "
                            f"count to the per-file h5 header — the audit "
                            f"cannot resolve it statically (informational). "
                            f"model.in_channels={in_ch} must match the "
                            f"dataset's per-sample channel count at runtime; "
                            f"failure surfaces as [DomainMismatch] from "
                            f"strategies/base.py:660."
                        ),
                        severity="info",
                        category="audit_assumption_unverified",
                        yaml_keys=[
                            "data.coil_processing_mode",
                            "model.in_channels",
                        ],
                        fix_hint=(
                            "Set an explicit coil_processing_mode (rss, "
                            "magnitude, svd, flatten) so the audit can "
                            "verify channel alignment statically, set "
                            "data.domain.target_channels=<expected> to confirm the "
                            "intended count, or run `--probe` to check at "
                            "audit time."
                        ),
                    )
                )

        if not results:
            results.append(
                HealthCheckResult(
                    True,
                    check_name,
                    ("No channel-audit blind spots detected (static derivation suffices)."),
                    "info",
                )
            )

        return results
