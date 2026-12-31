"""Adapter chain construction and application; bound into ``BaseTrainingStrategy``."""

from __future__ import annotations

from typing import Any


def _build_adapter_chains(self) -> None:
    """Build ``self.adapter_chains`` and refuse a declared chain this strategy never applies."""
    # Build declarative adapter chains from `config.adapters:` (Phase 4
    # of the experiment-spec-card design). Empty dict if not declared,
    # so subclasses can call `self.apply_adapters(hook, x)` unconditionally.
    # See docs/superpowers/specs/2026-05-05-experiment-spec-card-and-adapters-design.md
    from spectramr.infrastructure.builders.leaf.adapter_builders import (
        AdapterChainBuilder,
    )

    self.adapter_chains: dict[str, list[Any]] = AdapterChainBuilder(
        getattr(self.config, "adapters", None)
    ).build()
    # The loss bridge skips the target only when a declared chain owns it, so a
    # declared chain must be applied; refuse a strategy that would silently not apply it.
    if self.adapter_chains.get("pre_loss_target") and not self.applies_declared_target_chain():
        raise ValueError(
            f"{type(self).__name__} declares adapters.pre_loss_target but overrides "
            "train_step without applying it; call apply_pre_loss_target on the target "
            "(or set applies_pre_loss_target = True once it does)."
        )
    if self.adapter_chains.get("pre_loss_target") and self.reads_raw_batch_target:
        raise ValueError(
            f"{type(self).__name__} reads batch['target'] in its loss, so adapters.pre_loss_target "
            "would not reach it. Remove the adapter, or have the loss use target_batch."
        )
    if self.adapter_chains.get("pre_model") and not self.applies_declared_input_chain():
        raise ValueError(
            f"{type(self).__name__} declares adapters.pre_model but overrides train_step "
            "without applying it, so training would run on the raw input; call "
            "apply_pre_model on the input (and set applies_pre_model = True) or remove it."
        )
    if self.adapter_chains.get("pre_loss_target") and self.converts_loader_target(self.config):
        raise ValueError(
            f"{type(self).__name__} converts the loader's target itself for this config, so "
            "adapters.pre_loss_target would transform it a second time before the loss. "
            "Remove adapters.pre_loss_target."
        )
    from spectramr.data.adapters.fourier import IFFTKspaceToImage
    from spectramr.infrastructure.training.utils.domain_inference import (
        loader_serves_only_images,
    )
    from spectramr.infrastructure.training.utils.input_conversion import declared_second_inverse

    for hook in ("pre_model", "pre_loss_target"):
        chain = self.adapter_chains.get(hook)
        if (
            chain
            and isinstance(chain[0], IFFTKspaceToImage)
            and loader_serves_only_images(self.config)
        ):
            raise ValueError(
                f"adapters.{hook} starts with ifft_kspace_to_image, but this arm's loader "
                "serves images (image dataset type or rss_image/magnitude coil mode), so the "
                "step would inverse-transform an image. Remove it."
            )
    second_inverse = declared_second_inverse(self.config, type(self))
    if second_inverse is not None:
        raise ValueError(f"{type(self).__name__}: {second_inverse}")
    declared_input_hooks = [
        hook for hook in ("pre_model", "pre_loss_target") if self.adapter_chains.get(hook)
    ]
    if declared_input_hooks and not self.validation_applies_declared_chains():
        raise ValueError(
            f"{type(self).__name__} declares adapters.{'/'.join(declared_input_hooks)} but the "
            "default validation step would not grade what training fits here: its train_step is "
            "overridden, or its training generator call differs from the default's. Remove the "
            "adapter or give the strategy a validation step that applies it."
        )
    if self.adapter_chains.get("post_model") and not self.applies_declared_post_model():
        raise ValueError(
            f"{type(self).__name__} declares adapters.post_model, but its training or "
            "validation path does not apply the chain, so the steps would never run. "
            "Remove adapters.post_model or use a strategy that applies it "
            "(ReconstructionTrainingStrategy)."
        )


def _sync_schedulers_after_param_group_addition(self, new_lr: float) -> None:
    """Re-sync LR-scheduler state after ``optimizer.add_param_group()``.

    PyTorch LR schedulers snapshot ``base_lrs`` (one entry per param group)
    at construction. A strategy that adds a param group AFTER its scheduler
    is built (e.g. TTO registering ``motion_traj`` on ``opt_g``) leaves the
    scheduler's per-group lists shorter than ``optimizer.param_groups``, so
    the next ``scheduler.step()`` raises
    ``zip() argument 2 is longer than argument 1`` (smoke audit 2026-06-03,
    F7d). This appends ``new_lr`` to every active scheduler's per-group
    lists — a :class:`WarmupScheduler`'s own ``base_lrs`` /
    ``warmup_start_lr`` / ``warmup_end_lr`` AND its wrapped
    ``main_scheduler.base_lrs`` — so ``step()`` zips equal lengths.

    Call once per added param group, before adding the next. A strategy that calls
    ``add_param_group`` after scheduler construction must route through this helper.
    """
    schedulers = getattr(self.env, "schedulers", None)
    if not schedulers:
        return
    # Dedup by LIST identity, not scheduler identity: a WarmupScheduler
    # aliases ``warmup_end_lr`` to ``base_lrs`` when no explicit end-LR is
    # given (scheduler_system.py), and the same scheduler can appear under
    # several keys ("opt_g"/"main") — appending per-attribute would grow a
    # shared list more than once.
    seen_lists: set[int] = set()
    for sched in schedulers.values():
        if sched is None:
            continue
        # Only the scheduler whose optimizer grew: a group added to ``opt_d`` is not ``opt_g``'s.
        groups = len(sched.optimizer.param_groups)
        # A WarmupScheduler wraps an inner scheduler — sync both objects.
        for obj in (sched, getattr(sched, "main_scheduler", None)):
            if obj is None:
                continue
            for attr in ("base_lrs", "warmup_start_lr", "warmup_end_lr"):
                seq = getattr(obj, attr, None)
                if isinstance(seq, list) and id(seq) not in seen_lists and len(seq) < groups:
                    seen_lists.add(id(seq))
                    seq.append(new_lr)


def apply_adapters(self, hook: str, x: Any) -> Any:
    """Apply the declared adapter chain at ``hook`` to ``x``.

    No-op when no adapter chain is declared at this hook (the
    common case for legacy experiments). Subclasses opt in by
    wrapping their tensor flow at the relevant boundary, e.g.::

        target = self.apply_adapters("pre_loss_target", target)

    Per CLAUDE.md item #9, adapters fire only when the YAML opts
    in via the ``adapters:`` block — never silently. The audit's
    :func:`check_data_model_compatibility` has already validated
    that the chain bridges the declared mismatch; this method
    just runs it.
    """
    from spectramr.infrastructure.builders.leaf.adapter_builders import apply_chain

    chain = self.adapter_chains.get(hook, [])
    if not chain:
        return x
    if hook == "post_model":
        # A post_model step may need batch shapes, which only apply_post_model supplies.
        raise ValueError("apply the post_model chain through apply_post_model, not apply_adapters.")
    return apply_chain(chain, x)
