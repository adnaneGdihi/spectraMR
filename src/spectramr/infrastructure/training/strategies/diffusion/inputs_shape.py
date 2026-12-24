"""5-D flattening and shape logging stage of the model-input preparation."""

import logging

import torch

from spectramr.data.batch_types import read_batch_field

logger = logging.getLogger(__name__)


def flatten_and_log_shapes(self, ctx):
    b = ctx.b
    batch_data = ctx.batch_data
    batch_size = ctx.batch_size
    c = ctx.c
    contrast_idx = ctx.contrast_idx
    current_step = ctx.current_step
    gen = ctx.gen
    h = ctx.h
    input_batch = ctx.input_batch
    scale = ctx.scale
    should_log = ctx.should_log
    target_batch = ctx.target_batch
    w = ctx.w
    # Handle 5D tensors from dataloader (B, C, H, W, D) → (B*D, C, H, W)
    # This is required for 2D models training on 3D volumes
    should_flatten_5d = True

    if target_batch.ndim >= 5:
        # Reject empty 5D batches up-front. A zero in any dim silently
        # produces a 0-row tensor downstream that propagates all the way
        # to loss. CLAUDE.md #9 — surface this at the boundary instead.
        if 0 in tuple(target_batch.shape):
            # Surface the manifest record (file_id, contrast_idx, anything
            # that helps the user pinpoint the degenerate volume) so the
            # 2026-05-10 stage2_ldm smoke "iter 6" failure is actionable
            # without re-reading 28 MB of cluster logs.
            file_hint = ""
            for key in ("file_id", "subject_id", "path", "filename"):
                hint = read_batch_field(batch_data, key)
                if hint is not None:
                    file_hint = f" file_id/path={hint!r}"
                    break
            raise RuntimeError(
                f"5D target_batch has a zero-sized dim: shape={tuple(target_batch.shape)}.{file_hint} "
                f"This indicates the dataloader produced an empty patch (e.g. depth=0 from "
                f"patch_size=[H,W,1] on a volume with insufficient z-extent). Inspect the "
                f"manifest record at this iteration before retrying. Common cause: a NIfTI "
                f"in the manifest has fewer Z-slices than the configured patch depth — "
                f"filter such volumes out of the paired_manifest_path before training."
            )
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
        # Only keep 5D if the model supports it AND we actually have depth/reps > 1
        if supports_5d and target_batch.shape[-1] > 1:
            should_flatten_5d = False

    if target_batch.ndim >= 5 and should_flatten_5d:
        shape = list(target_batch.shape)
        b, c = shape[0], shape[1]
        d = shape[-1]
        h, w = shape[-3], shape[-2]
        self.logging_service.log_info(
            f"[5D→4D RESHAPE] Detected 5D target_batch: ({b}, {c}, {h}, {w}, {d})"
        )
        # Flatten: permute (B, C, H, W, D) → (B, D, C, H, W) → reshape to (B*D, C, H, W)
        target_batch = target_batch.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)

        if input_batch is not None and input_batch.ndim >= 5:
            input_batch = input_batch.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)

        # Update batch_size for downstream processing (timesteps, masks)
        batch_size = b * d

        # Expand scale factor if it was computed per volume
        if scale is not None and scale.ndim == 4 and scale.shape[0] == b:
            scale = scale.repeat_interleave(d, dim=0)

        # Expand contrast_idx if it was provided per volume
        if contrast_idx is not None and contrast_idx.ndim == 1 and contrast_idx.shape[0] == b:
            contrast_idx = contrast_idx.repeat_interleave(d, dim=0)
    elif target_batch.ndim >= 5 and not should_flatten_5d:
        shape = list(target_batch.shape)
        b, c = shape[0], shape[1]
        d = shape[-1]
        h, w = shape[-3], shape[-2]
        self.logging_service.log_info(
            f"[5D REPETITION] Keeping 5D input_batch: ({b}, {c}, {h}, {w}, {d})"
        )
        # Permute to match Repetition Fusion Block expected dims: [B, Reps, C, H, W]
        target_batch = target_batch.permute(0, 4, 1, 2, 3)
        if input_batch is not None and input_batch.ndim >= 5:
            input_batch = input_batch.permute(0, 4, 1, 2, 3)

    # Log target statistics
    if should_log:
        try:
            if torch.is_complex(target_batch):
                mag_stat = target_batch.abs()
            elif target_batch.shape[1] % 2 == 0:
                B, C, H, W = target_batch.shape
                t_reshaped = target_batch.permute(0, 2, 3, 1).contiguous().view(B, H, W, C // 2, 2)
                t_complex = torch.view_as_complex(t_reshaped).permute(0, 3, 1, 2)
                mag_stat = torch.sqrt(torch.sum(t_complex.abs() ** 2, dim=1, keepdim=True) + 1e-8)
            else:
                mag_stat = target_batch.abs()

            if logger.isEnabledFor(logging.DEBUG):
                t_mean = mag_stat.mean().item()
                t_min, t_max = mag_stat.min().item(), mag_stat.max().item()

                logger.debug(
                    f"[Step {current_step}] Target Stats: "
                    f"MagRange=[{t_min:.4f}, {t_max:.4f}], MeanMag={t_mean:.4f}, Shape={list(target_batch.shape)}"
                )
        except Exception as e:
            logger.debug(f"[Step {current_step}] Stats logging failed: {e}")
    ctx.b = b
    ctx.batch_size = batch_size
    ctx.c = c
    ctx.contrast_idx = contrast_idx
    ctx.gen = gen
    ctx.h = h
    ctx.input_batch = input_batch
    ctx.scale = scale
    ctx.should_flatten_5d = should_flatten_5d
    ctx.target_batch = target_batch
    ctx.w = w
