"""Loss weight SSOT + declared losses registered."""

from typing import Any

from spectramr.config.schemas.loss import LOSS_LIST_DOMAINS
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


def _pins_materialised_agreement(losses: Any, site: str) -> bool:
    """Read a ``LossWeightSpec.source`` segment as a field and ask the weight owner.

    An unrecognised segment shape answers *yes*. The caller's only use of a
    ``False`` is to authorise deleting the field, and a source format this cannot
    parse is not evidence the deletion is safe (#9).
    """
    from spectramr.models.losses.weights import deleting_lambda_would_conflict

    parts = site.split(".")
    if len(parts) != 3 or parts[0] != "losses":
        return True
    return deleting_lambda_would_conflict(losses, parts[1], parts[2])


def dual_surface_loss_declarations(losses: Any) -> list[tuple[str, float, list[str], list[str]]]:
    """Loss weights written on the lambda surface *and* a domain list.

    Sole owner of the pairing rule (non-negotiable 17): the audit check and
    ``scripts/migrations/migrate_loss_lambdas_to_domain_lists.py`` both read it, so
    the migration can never delete a field the audit would not have flagged. The
    migration uses it as a *gate*, not as its candidate source -- it scans the YAML
    text for candidates and drops every one this function does not report, because
    the reverse direction is not safe: the canonicalization below means a pair this
    function cannot represent at all (``losses.diffusion.lambda_mse`` resolves onto
    ``l2``) would otherwise read as "nothing to keep".

    Returns ``(canonical_name, weight, lambda_sites, list_sites)`` per duplicated
    weight. Detection is the weight table's own provenance -- ``LossWeightSpec.source``
    is ``"+"``-joined when a canonical loss was declared more than once -- so no
    second reader of either surface is introduced.

    Three exclusions, all deliberate:

    * a ``source`` naming only lists (``image_losses`` + ``kspace_losses``) is a
      different question, owned by ``check_loss_domain_consistency``;
    * a lambda in ``REINTERPRETED_LAMBDA_SOURCES`` is not redundant. It is
      read by a computer under a *different* meaning, so deleting it removes a
      knob rather than a duplicate. That is a narrower set than
      ``COMPUTER_RESOLVED_LAMBDA_SOURCES``, which also holds the lambdas a
      computer reads straight off the table under the same meaning a list entry
      gives them (``reconstruction.lambda_l1`` and three more) — those ARE
      duplicates beside a list entry and belong in this report. ``losses.diffusion.lambda_mse`` is step 3 of
      ``UnifiedDiffusionReconstructionLossComputer._resolve_diffusion_weight``
      (the diffusion-term weight), while the table aliases ``lambda_mse`` ->
      ``l2`` and so joins it to any image/k-space ``mse`` entry. One table key,
      two knobs;
    * a lambda that PINS the materialised view (``deleting_lambda_would_conflict``)
      is not redundant either, for an unrelated reason: the written surface shows
      a duplicate, but the value is what holds two sections' divergent schema
      defaults equal, so removing it makes the two disagree. The two
      exclusions overlap on ``lambda_l2`` today and are kept apart because they
      would survive each other — rewiring the diffusion computer would retire the
      second, and issue #421 would retire the third.
    """
    from spectramr.infrastructure.training.builders.loss_builder import (
        REINTERPRETED_LAMBDA_SOURCES,
    )
    from spectramr.models.losses.weights import build_loss_weight_table

    table = build_loss_weight_table(losses)
    duplicated: list[tuple[str, float, list[str], list[str]]] = []
    for spec in table.values():
        # Deliberately NOT filtered on ``spec.enabled``: a list entry with
        # ``enabled: false`` beside a positive lambda resolves to weight 0 with
        # no disagreement raised, which is exactly the shape where the two
        # surfaces are least obviously one term.
        segments = spec.source.split("+")
        lambda_sites = [
            s
            for s in segments
            if ".lambda_" in s
            and s not in REINTERPRETED_LAMBDA_SOURCES
            and not _pins_materialised_agreement(losses, s)
        ]
        list_sites = [s for s in segments if "_losses[" in s]
        if lambda_sites and list_sites:
            duplicated.append((spec.name, spec.weight, lambda_sites, list_sites))
    return sorted(duplicated)


class LossDeclarationHealthChecks:
    """Loss weight SSOT + declared losses registered."""

    def check_loss_weight_declaration_ssot(
        self, config: TrainingSettings
    ) -> list[HealthCheckResult]:
        """One loss weight, one declaration surface — the domain list is the SSOT.

        A loss weight can be written two ways: on the *category* axis as
        ``losses.<section>.lambda_<name>``, or on the *domain* axis as an entry in
        ``losses.{image,kspace,complex,latent}_losses``. Since v6.0 the domain
        lists are the declarative form, and only a list entry actually builds the
        loss module and selects the FFT bridge (``output_domain`` x which list).
        A lambda written beside a list entry changes nothing, so the pair is safe
        to read and NOT symmetric to edit: moving the weight to the lambda
        silently drops the term, and editing one of the two leaves the arm
        declaring two different numbers for one objective.

        ``build_loss_weight_table`` already refuses a pair that *disagrees*. This
        check covers the pair that currently agrees — where the harm is not a
        wrong number but the absence of a single owner (non-negotiable 17).

        The pairing rule itself lives in :func:`dual_surface_loss_declarations`,
        which this check and the migration script share so that the script can
        never delete a field the audit would not have flagged.

        A name declared in **two lists** (``image_losses`` and ``kspace_losses``)
        also produces a joined ``source``, and that is a different question owned
        by ``check_loss_domain_consistency`` — so a pair is reported only when at
        least one side is a ``lambda_`` and at least one side is a list entry.
        One corpus arm has the list+list shape today
        (``promoted/exp_promoted_mri_slam.yaml``), and it is deliberately not
        flagged here.
        """
        results: list[HealthCheckResult] = []

        losses = getattr(config, "losses", None)
        if losses is None:
            return results

        try:
            duplicated = dual_surface_loss_declarations(losses)
        except Exception as exc:
            results.append(
                HealthCheckResult(
                    passed=False,
                    check_name="loss_weight_declaration_ssot",
                    message=f"Loss weight table could not be built: {exc}",
                    severity="error",
                    yaml_keys=["losses"],
                    fix_hint=(
                        "Two surfaces declare the same loss at DIFFERENT weights. "
                        "Keep the domain-list entry and delete the lambda_ field."
                    ),
                )
            )
            return results

        if duplicated:
            lines = [
                f"  • '{name}' (weight={weight}) declared at {', '.join(lam)} AND {', '.join(lst)}"
                for name, weight, lam, lst in sorted(duplicated)
            ]
            results.append(
                HealthCheckResult(
                    passed=False,
                    check_name="loss_weight_declaration_ssot",
                    message=(
                        f"{len(duplicated)} loss weight(s) are declared on BOTH the "
                        "lambda_ surface and a domain list. The domain list is the "
                        "SSOT since v6.0 — the lambda beside it builds nothing and "
                        "is free to drift:\n" + "\n".join(lines)
                    ),
                    severity="warning",
                    category="duplication",
                    yaml_keys=sorted(
                        {s.rsplit(".", 1)[0] for _, _, lam, _ in duplicated for s in lam}
                    ),
                    fix_hint=(
                        "Delete the lambda_ field and keep the domain-list entry. Do "
                        "NOT do the reverse: only a list entry builds the loss module "
                        "and selects the FFT bridge."
                    ),
                )
            )

        return results

    def check_declared_losses_registered(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Reject losses declared in YAML that aren't in LossRegistry.

        An unregistered loss name silently never fires. This is the
        prototype bug behind the 11 ``[CSV] WARNING: Loss 'complex_l1'
        is in CSV fieldnames but NOT in losses_scalar dict`` warnings
        from the last smoke run.
        """
        results: list[HealthCheckResult] = []
        losses_cfg = getattr(config, "losses", None)
        if losses_cfg is None:
            return results

        # Walk every declared loss across every declared list -- from
        # LOSS_LIST_DOMAINS, not a hand-written tuple. This loop (and this
        # comment, which said "the three lists") omitted ``latent_losses``, so a
        # latent arm's losses were never checked for registration at all (#1924).
        all_names: list[tuple[str, str]] = []
        for attr in LOSS_LIST_DOMAINS:
            for entry in getattr(losses_cfg, attr, None) or []:
                # Skip explicitly-disabled losses.
                if getattr(entry, "enabled", True) is False:
                    continue
                name = (
                    getattr(entry, "name", None)
                    or getattr(entry, "loss_type", None)
                    or getattr(entry, "type", None)
                )
                if name:
                    all_names.append((str(name), attr))

        if not all_names:
            return results

        try:
            self._lazy_load_registries()
            registered: set[str] = set(self._loss_registry or set())
        except Exception:
            return results  # registry access failed — caller will see another check

        from spectramr.infrastructure.training.strategies.loss_folding import inline_losses_for
        from spectramr.models.losses.former_names import retired_loss_hint
        from spectramr.models.losses.registry import LossRegistry
        from spectramr.models.losses.weights import canonical_loss_name

        strategy_cls = self._resolve_strategy_class(config)
        inline = (inline_losses_for(strategy_cls, config) if strategy_cls else None) or frozenset()
        for name, attr in all_names:
            # ``_loss_registry`` is lowercased and ``LossRegistry.create`` lower-cases its argument.
            if canonical_loss_name(name) in inline:
                continue
            if name.lower() in registered:
                continue
            retired = retired_loss_hint(name)
            results.append(
                HealthCheckResult(
                    passed=False,
                    check_name="declared_losses_registered",
                    message=(
                        f"losses.{attr} declares {name!r}, which is "
                        f"{LossRegistry.refusal_reason(name) or 'not a registered loss'}; "
                        f"the builder refuses it.{retired}"
                    ),
                    severity="error",
                    category="declared_losses_registered",
                    yaml_keys=[f"losses.{attr}"],
                    fix_hint=(
                        f"Either register {name!r} via @register_loss, OR "
                        "remove the entry from the YAML, OR fix the typo. "
                        f"Available losses: {sorted(registered)[:8]}..."
                        if registered
                        else f"Either register {name!r} via @register_loss OR "
                        "remove the entry from the YAML."
                    ),
                )
            )
        if not results:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="declared_losses_registered",
                    message=f"All {len(all_names)} declared losses are registered.",
                    severity="info",
                    category="declared_losses_registered",
                )
            )
        return results
