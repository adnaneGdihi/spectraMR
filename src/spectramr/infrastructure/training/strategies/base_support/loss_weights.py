"""The resolved loss weights a strategy reads and the declared-loss guarantees; bound into ``BaseTrainingStrategy``."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.loss_folding import scheduled_overrides
from spectramr.infrastructure.training.strategies.required_losses import required_losses_for
from spectramr.models.losses.reporting import active_loss_names, format_loss_objective
from spectramr.models.losses.weights import (
    LossWeightTable,
    build_loss_weight_table,
    canonical_loss_name,
    refuse_unwritten_live_loss,
    resolve_loss_weight,
)


def _weight_table(self) -> LossWeightTable:
    """This arm's resolved loss weights — built once from the frozen config."""
    table = getattr(self, "_loss_weight_table", None)
    if table is None:
        table = build_loss_weight_table(getattr(self.config, "losses", None))
        self._loss_weight_table = table
    return table


def _declared_loss_keys(self) -> frozenset[str]:
    """The loss names THIS strategy must guarantee in its per-step loss dict.

    The CSV header is built ONCE at startup and the row writer drops any key the
    header lacks (``extrasaction="ignore"``), so a declared loss that never reaches
    the dict leaves a blank column for the whole run (#1919).

    Derived from the loss-weight SSOT, never hand-listed. The lists this replaced
    read one schema block each, so they were empty for every arm that declares its
    objective in ``losses.image_losses`` / ``losses.kspace_losses`` — 58 of the
    kspace_filling cohort. Builder-owned losses are subtracted via the existing
    skip-set SSOT so they are not zero-filled here and then reported missing.
    """
    keys = getattr(self, "_declared_loss_key_cache", None)
    if keys is None:
        # Function-local: the builder module owns the skip set, and importing it at
        # module scope would put a builder import into every strategy.
        from spectramr.infrastructure.training.builders.loss_builder import (
            STRATEGY_MANAGED_LOSSES,
        )

        # A required loss is always computed, and its column carries the strategy's own name.
        own = frozenset(required_losses_for(type(self), self.config))
        keys = active_loss_names(self._weight_table) - STRATEGY_MANAGED_LOSSES - own
        self._declared_loss_key_cache = keys
    return keys


def _warmup_gated_loss_keys(self) -> frozenset[str]:
    """Declared keys that are LEGITIMATELY absent while the warm-up gate holds.

    ``adversarial`` is the common case: it is declared active, but
    :func:`resolve_loss_weight` returns 0.0 while ``iteration <
    warmup_iterations``, so the branch that would produce it never runs. Absent is a
    state to report, never to infer (NN18) — but a *gated* absence is expected, and
    reporting it would emit one line per step for the whole warm-up.
    """
    keys = getattr(self, "_warmup_gated_loss_key_cache", None)
    if keys is None:
        table = self._weight_table
        keys = frozenset(
            name for name in self._declared_loss_keys if name in table and table[name].warmup_gated
        )
        self._warmup_gated_loss_key_cache = keys
    return keys


def _log_loss_objective(self, prefix: str) -> None:
    """Announce this arm's declared objective, once, at strategy setup.

    The banner is the only surface that shows the weight the user actually
    wrote: a strategy-inline term such as ``pre_dc_kspace`` reaches the CSV
    under a renamed key, and a warm-up-gated term reads back 0.0 from any
    resolver called at iteration 0.
    """
    for line in format_loss_objective(self._weight_table, prefix=prefix):
        self.logging_service.log_info(line)


def _ensure_declared_losses_present(
    self, loss_dict: dict[str, torch.Tensor], *, iteration: int
) -> frozenset[str]:
    """Zero-fill declared losses this step did not produce; report the real drops.

    Presence is tested on the CANONICAL name: an arm declaring ``mse`` resolves to
    ``l2`` in the table while the computer may key either, and comparing raw strings
    would fill a duplicate column and report a phantom miss every step.

    Returns the names that were filled, so callers and tests can assert on it
    instead of scraping the log.
    """
    declared = self._declared_loss_keys
    if not declared:
        return frozenset()

    present = {canonical_loss_name(key) for key in loss_dict}
    missing = declared - present
    if missing:
        device = next(
            (v.device for v in loss_dict.values() if isinstance(v, torch.Tensor)),
            None,
        )
        for loss_name in missing:
            loss_dict[loss_name] = torch.zeros((), device=device)

    # Anything missing that the warm-up gate does not explain is reported: the arm
    # declared it at a live weight and this step did not produce it under that name.
    # Two shapes reach here and the message must not pick one — the term may be
    # genuinely uncomputed (a silent drop, NN3), or computed and keyed differently
    # (``losses.diffusion.lambda_mse`` canonicalises to ``l2`` while the computer
    # emits ``diffusion``). Reported once per distinct set, not per step (NN9).
    expected_absent = (
        self._warmup_gated_loss_keys if self._weight_table.in_warmup(iteration) else frozenset()
    )
    unexplained = missing - expected_absent
    if unexplained and unexplained != getattr(self, "_reported_missing_losses", None):
        self._reported_missing_losses = unexplained
        self.logging_service.log_warning(
            f"[Train] Declared but absent from the loss dict ({len(unexplained)}): "
            f"{sorted(unexplained)} — filled with 0.0 so the CSV column exists. "
            "Either nothing on this path computes them, or the producer keys them "
            "under a different name; both report as zeros for the whole run."
        )
    return frozenset(missing)


def _get_loss_weight(self, loss_name: str, epoch: int = 0, **kwargs: Any) -> float:
    """The weight for ``loss_name``. Delegates to the loss-weight SSOT.

    This was one of eight resolvers, each with its own precedence and its own magic
    default table, so the same YAML resolved differently depending on which code path
    ran and an undeclared loss silently materialised at 1.0 (pitfall #9). Resolution
    — including the warm-up gate and the curriculum override — now lives in
    :mod:`spectramr.models.losses.weights`, and an undeclared loss RAISES. ``iteration`` is
    required: an omitted one used to resolve past every warm-up and skip it.
    """
    if kwargs.get("iteration") is None:
        raise TypeError(
            f"_get_loss_weight({loss_name!r}) needs iteration=: without it the declared "
            "warm-up is skipped. Pass the live iteration, or use _live_loss_weight."
        )
    return resolve_loss_weight(
        self._weight_table,
        loss_name,
        scheduled=scheduled_overrides(self),
        iteration=kwargs["iteration"],
    )


def _live_loss_weight(self, loss_name: str) -> float:
    """``loss_name``'s applied weight at the live iteration, for a term computed inline.

    The same resolver the loss computers and the fold use, so an inline term obeys
    its declared warm-up gate and schedule. Inline terms must be written (owner
    2026-11-22): a term the arm neither writes nor schedules raises, whether or not a
    schema default exists, never weighed at a silent 0.0 or a silent default. A
    strategy with an optional term reads it through :meth:`_optional_live_weight`.
    """
    if not self._live_weight_is_declared(loss_name):
        refuse_unwritten_live_loss(loss_name)
    return resolve_loss_weight(
        self._weight_table,
        loss_name,
        scheduled=scheduled_overrides(self),
        iteration=resolve_loop_iteration(self),
    )


def _live_weight_is_declared(self, loss_name: str) -> bool:
    """``loss_name`` is scheduled or written by the arm (an explicit 0 included); a schema default is not."""
    # A curriculum schedule supersedes the table, so it declares the term on its own.
    scheduled = scheduled_overrides(self)
    canonical = canonical_loss_name(loss_name)
    if scheduled and scheduled.get(canonical, scheduled.get(loss_name)) is not None:
        return True
    return canonical in self._weight_table


def _optional_live_weight(self, loss_name: str) -> float:
    """The live weight of an optional inline term; 0.0, explicitly, when the arm leaves it unwritten."""
    if not self._live_weight_is_declared(loss_name):
        return 0.0
    return self._live_loss_weight(loss_name)


def _live_or_static_weight(self, loss_name: str, static: float) -> float:
    """The declared ``losses.*`` weight at the live iteration, else the strategy block's ``static``."""
    canonical = canonical_loss_name(loss_name)
    if canonical in self._weight_table:
        declared = self._weight_table[canonical].weight
        if abs(declared - static) > 1e-12:
            from spectramr.domain.exceptions import ConfigurationError

            raise ConfigurationError(
                f"'{loss_name}' is declared at {declared} in losses.* and at {static} in the "
                "strategy block; keep one declaration, or make the two agree."
            )
        return self._live_loss_weight(loss_name)
    return static


def _verify_strategy_config(self) -> None:
    """Raise when the strategy was built without a config; dispatch is the factory's."""
    if self.config is None:
        raise ValueError("Training environment must have a valid config")


def _log_config_features(self, logging_service: Any) -> None:
    """Log advanced configuration features if present."""

    # Log physics knobs if present (compact summary, not full object dump)
    if self.config.physics:
        phys = self.config.physics
        parts = []
        if phys.data_consistency:
            dc = phys.data_consistency
            parts.append(f"DC({dc.method}, w={dc.weight})")
        if phys.kspace:
            ks = phys.kspace
            parts.append(
                f"kspace(recon={ks.enable_kspace_recon}, hermitian={ks.enforce_hermitian_symmetry})"
            )
        if phys.compressed_sensing and phys.compressed_sensing.enabled:
            parts.append(f"CS(R={phys.compressed_sensing.acceleration_factor})")
        if phys.pinn and phys.pinn.enabled:
            parts.append(f"PINN({phys.pinn.pde_type})")
        if phys.digital_twin and phys.digital_twin.enabled:
            parts.append("DigitalTwin")
        summary = " | ".join(parts) if parts else "default"
        logging_service.log_info(
            f"🔬 Physics config: {summary}",
            model_type=self.env.model_type,
        )

    # Log specialized knobs from config (direct access)
    # Note: These are optional sections in TrainingSettings v6.0
    optional_sections = ["contrast", "volumetric", "adaptation", "low_field"]
    for section in optional_sections:
        if hasattr(self.config, section) and getattr(self.config, section):
            logging_service.log_info(
                f"📋 {section} config: enabled",
                model_type=self.env.model_type,
            )
