"""Setup stages of the validation step: 5-D flattening and cascade setup."""

import torch

from spectramr.infrastructure.training.held_out_pass import held_out_active
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.diffusion.config_reads import resolved_once


def flatten_5d(self, ctx):
    input_batch = ctx.input_batch
    scale_factor = ctx.scale_factor
    target_batch = ctx.target_batch
    should_flatten_5d = True

    if input_batch.ndim >= 5:
        # Structurally check if model natively supports 5D (e.g. RepetitionFusion)
        gen = (
            self.generator_model.module
            if hasattr(self.generator_model, "module")
            else self.generator_model
        )
        # Ask the generator whether it can consume 5D -- NOT whether it
        # owns a repetition-fusion layer. Those are two different
        # invariants and this disjunction conflated them (non-negotiable
        # 17): it reached for ``rep_fusion`` to answer a question about 5D
        # input handling, which in this generator is provided by the
        # ``FourierBridgeNetwork`` backbone and has nothing to do with NEX
        # fusion.
        #
        # It also could not return False. ``rep_fusion`` was built on every
        # ``KSpaceColdDiffusionGenerator`` instance, so ``hasattr`` was a
        # constant ``True`` and this "structural check" measured nothing
        # (#1173; CLAUDE.md pitfall #16).
        #
        # Behaviour-preserving: ``FourierBridgeNetwork`` is instantiated at
        # exactly one site (inside that generator), and no other class in
        # the tree defines ``rep_fusion``, so the old disjunction was True
        # for that generator and False for every other -- which is what
        # ``supports_5d_input`` now returns directly.
        #
        # The ``False`` default is deliberate: a generator that does not
        # publish the property has not declared 5D support, so the caller
        # flattens rather than assuming. Absent is reported, not inferred.
        supports_5d = bool(getattr(gen, "supports_5d_input", False))
        if supports_5d and input_batch.shape[-1] > 1:
            should_flatten_5d = False

        # Reject empty 5D batches up-front (mirrors target_batch guard).
        if 0 in tuple(input_batch.shape):
            raise RuntimeError(
                f"5D input_batch has a zero-sized dim: shape={tuple(input_batch.shape)}. "
                f"Dataloader produced an empty patch — inspect the manifest record at "
                f"this iteration before retrying."
            )

    if input_batch.ndim >= 5 and should_flatten_5d:
        shape = list(input_batch.shape)
        b, c = shape[0], shape[1]
        d = shape[-1]
        h, w = shape[-3], shape[-2]
        self.logging_service.log_info(
            f"[5D→4D RESHAPE] Detected 5D input_batch: ({b}, {c}, {h}, {w}, {d})"
        )
        input_batch = input_batch.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)
        self.logging_service.log_info(
            f"[5D→4D RESHAPE] Flattened input_batch: ({b}, {c}, {h}, {w}, {d}) → ({b * d}, {c}, {h}, {w})"
        )

        if target_batch.ndim >= 5:
            target_batch = target_batch.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)
            self.logging_service.log_info(
                f"[5D→4D RESHAPE] Flattened target_batch: ({b}, {c}, {h}, {w}, {d}) → ({b * d}, {c}, {h}, {w})"
            )
    elif input_batch.ndim >= 5 and not should_flatten_5d:
        shape = list(input_batch.shape)
        b, c = shape[0], shape[1]
        d = shape[-1]
        h, w = shape[-3], shape[-2]
        self.logging_service.log_info(
            f"[5D REPETITION] Keeping 5D input_batch for validation: ({b}, {c}, {h}, {w}, {d})"
        )
        if target_batch.ndim >= 5:
            # Target must collapse Repetitions so we can compute loss
            target_batch = target_batch[..., 0]

        if scale_factor.ndim == 4 and scale_factor.shape[0] == b:
            scale_factor = scale_factor.repeat_interleave(d, dim=0)
            self.logging_service.log_info(
                f"[5D→4D RESHAPE] Expanded scale_factor: ({b}, 1, 1, 1) → ({b * d}, 1, 1, 1)"
            )
    ctx.input_batch = input_batch
    ctx.scale_factor = scale_factor
    ctx.target_batch = target_batch


def cascade_setup(self, ctx):
    _CASCADING_LEVELS = ctx._CASCADING_LEVELS  # noqa: N806
    target_batch = ctx.target_batch
    # L4 input-dependence gate: collect the per-level predictions so
    # we can measure whether the output actually VARIES across the
    # acceleration cascade (catching the measurement-independent DC
    # blob). Only populated when the gate is enabled. The DC blob is an
    # IMAGE-domain phenomenon — the net can wiggle high-frequency
    # k-space (so a k-space spread looks healthy) while the
    # image-dominating low frequencies stay nearly constant — so the
    # captured predictions are converted to iFFT RSS magnitude IMAGES
    # below; measuring the gate on raw k-space would under-detect it.
    _l4_enabled = self.config.validation.gates.input_dependence_tol is not None
    _l4_needs_ifft = True
    if _l4_enabled:
        from spectramr.infrastructure.training.utils.domain_inference import (
            needs_ifft_for_visualization,
        )

        _l4_needs_ifft, _ = needs_ifft_for_visualization(self.config)
    # The gate must see the image the metrics see (#2341): the metrics
    # decompress their own copy of the prediction, on the decision taken
    # on the target, so the gate takes that same decision once here.
    _l4_decompress = False
    from spectramr.infrastructure.training.utils.kspace_view import (
        decompress_scored_against,
        log_scaling_enabled,
    )

    if (
        _l4_enabled
        and self._is_cold_diffusion()
        and resolved_once(self, "log_scaled", log_scaling_enabled)
    ):
        _target_view, _ = decompress_scored_against(
            target_batch, {}, log_scaled=True, channel_dim=1
        )
        _l4_decompress = _target_view is not target_batch
    cascade_predictions: list[torch.Tensor] = []

    # SSOT inverse — match the YAML's ``acceleration.schedule_type``
    # so each cascade level's mask is what the column label claims.
    # Falls back to the historical linear formula only when the
    # mask generator (and therefore the accelerator) is not wired —
    # e.g. legacy non-cold-diffusion strategies that share this loop.
    sched_accelerator = None
    mask_gen = getattr(self, "mask_generator", None)
    if mask_gen is not None and hasattr(mask_gen, "_get_accelerator"):
        try:
            sched_accelerator = mask_gen._get_accelerator(None)
        except Exception as _exc:  # pragma: no cover — defensive only
            self.logging_service.log_warning(
                f"[Cascading Validation] Could not resolve schedule-"
                f"aware accelerator ({_exc!r}); falling back to "
                f"linear inverse."
            )
            sched_accelerator = None

    # In-distribution cascade levels + (opt-in) held-out acceleration rungs
    # for the H4 robustness eval (WS1-core-03 / plan §12 / A5.8). Held-out
    # points reuse the EXACT same per-severity eval body below; only the
    # metric suffix and the DC-blob-gate bookkeeping differ, so the
    # in-distribution columns/keys are unchanged.
    _severity_points = [(a, False) for a in _CASCADING_LEVELS]
    if not held_out_active():  # a twin level re-scores the in-distribution rungs only
        _severity_points += [(s, True) for s in self._held_out_acceleration_points()]
    # Which in-distribution rungs actually produced columns, so "the
    # cascade was complete" stops being an assumption made by everything
    # downstream (#1303). An exit from the loop body below SHOULD name
    # its reason here, but the verdict does not rest on it doing so:
    # `reconcile_skipped_levels` derives whatever no exit accounted for
    # before the two are read together. Held-out points are a robustness
    # readout, not part of the contract, so they are tracked separately
    # and never make the in-distribution cascade look incomplete.
    _levels_evaluated: list[int] = []
    _levels_skipped: dict[int, str] = {}
    # Rungs scored at a timestep training has not drawn yet. The cascade is
    # deliberately not capped (a capped ladder collapses to near-identity
    # masks), so the count is published beside it instead.
    _curriculum_cap = self._curriculum_timestep_cap(resolve_loop_iteration(self))
    _levels_beyond_cap: list[int] = []
    ctx._curriculum_cap = _curriculum_cap
    ctx._l4_decompress = _l4_decompress
    ctx._l4_enabled = _l4_enabled
    ctx._l4_needs_ifft = _l4_needs_ifft
    ctx._levels_beyond_cap = _levels_beyond_cap
    ctx._levels_evaluated = _levels_evaluated
    ctx._levels_skipped = _levels_skipped
    ctx._severity_points = _severity_points
    ctx.cascade_predictions = cascade_predictions
    ctx.sched_accelerator = sched_accelerator
