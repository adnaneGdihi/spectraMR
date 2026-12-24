"""Coil-map stage of the model-input preparation."""

import logging

import torch

from spectramr.infrastructure.physics.coil_sensitivity import prepare_smaps_for_kspace_conditioning

logger = logging.getLogger(__name__)


def resolve_smaps(self, ctx):
    batch_data = ctx.batch_data
    input_batch = ctx.input_batch
    model_input = ctx.model_input
    noisy_images = ctx.noisy_images
    should_flatten_5d = ctx.should_flatten_5d
    target_batch = ctx.target_batch
    smaps = None
    if batch_data is not None:
        for _smap_key in (
            "sensitivity",
            "smaps",
            "sensitivity_maps",
            "coil_sensitivity",
        ):
            sens_tio = batch_data.get(_smap_key)
            if sens_tio is not None:
                break
        if sens_tio is not None:
            smaps = sens_tio.tensor if hasattr(sens_tio, "tensor") else sens_tio
            if smaps.ndim >= 5 and should_flatten_5d:
                s_shape = list(smaps.shape)
                smaps = smaps.permute(0, 4, 1, 2, 3).reshape(
                    s_shape[0] * s_shape[-1],
                    s_shape[1],
                    s_shape[-3],
                    s_shape[-2],
                )
            elif smaps.ndim >= 5 and not should_flatten_5d:
                smaps = smaps[..., 0]
            smaps = smaps.to(target_batch.device)

    if smaps is not None:
        self._current_smaps = smaps
    else:
        # The measured input as the loader delivered it, before the rung mask
        # (q_sample runs on it above, into noisy_images); never the target.
        smaps = self._smaps_from_measured_input(input_batch)
        self._current_smaps = smaps
        self.logging_service.log_debug(
            "[S-Maps] Estimated dynamically via ESPIRiT: shape=%s",
            smaps.shape,
        )
        smaps = self._current_smaps

    # [ONE OWNER — CLAUDE.md #17] Concatenate only when the generator
    # was actually SIZED for a doubled stack. This strategy used to
    # concatenate whenever S-maps existed, with no knowledge of the
    # backbone's width, so the 6 internal-DC arms (diff_varnet x4,
    # diff_varnet_kan x2) fed a 2*C stack into a C-wide backbone every
    # training step; ``FourierBridgeNetwork`` absorbed the mismatch by
    # building an untrained 1x1 ChannelAdapter, which it now refuses to
    # do. Generators that do not publish the attribute keep the previous
    # behaviour (this method serves every diffusion paradigm).
    _gen_for_width = (
        self.generator_model.module
        if hasattr(self.generator_model, "module")
        else self.generator_model
    )
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        model_expects_smaps_concat,
    )

    # default=True: this strategy also drives non-cold diffusion
    # generators that carry neither attribute, and it concatenated for
    # them unconditionally before the width contract existed.
    _expects_concat = model_expects_smaps_concat(_gen_for_width, default=True)
    if smaps is not None and _expects_concat:
        if torch.is_complex(noisy_images) and not torch.is_complex(smaps):
            shape_except_c = smaps.shape[2:]
            num_spatial_dims = len(shape_except_c)
            permute_dims = [0, 1] + list(range(3, 3 + num_spatial_dims)) + [2]  # noqa: RUF005
            smaps = torch.view_as_complex(
                smaps.view(smaps.shape[0], -1, 2, *shape_except_c)
                .permute(*permute_dims)
                .contiguous()
            )
        elif not torch.is_complex(noisy_images) and torch.is_complex(smaps):
            shape_except_c = smaps.shape[2:]
            num_spatial_dims = len(shape_except_c)
            permute_dims = [0, 1, num_spatial_dims + 2] + list(range(2, 2 + num_spatial_dims))  # noqa: RUF005
            smaps = (
                torch.view_as_real(smaps)
                .permute(*permute_dims)
                .reshape(smaps.shape[0], -1, *shape_except_c)
                .contiguous()
            )

        # DEBUG SHAPES — informational only; was previously logged
        # at error severity (showed up as ✖ ERR in cluster logs)
        # despite never indicating a failure.
        logger.debug(f"[SHAPE DEBUG] noisy_images: {noisy_images.shape}, smaps: {smaps.shape}")

        # Align smaps dimensions with noisy_images if one is [B, C, H, W, D] and the other is [B, D, C, H, W]
        if smaps.dim() == 5 and noisy_images.dim() == 5 and smaps.shape != noisy_images.shape:  # noqa: SIM102
            if smaps.shape[-1] == noisy_images.shape[1] and smaps.shape[1] == noisy_images.shape[2]:
                smaps = smaps.permute(0, 4, 1, 2, 3).contiguous()
                logger.debug(f"[SHAPE ALIGN] Permuted smaps to {smaps.shape} to match noisy_images")

        try:
            # If 5D and not flattened, shape is [B, D, C, H, W], so channels are at dim=2
            concat_dim = (
                2
                if noisy_images.dim() == 5
                and noisy_images.shape[1] > 1
                and noisy_images.shape[2] <= 4
                else 1
            )
            # [DOMAIN] ``noisy_images`` is k-space here while the maps
            # are image-domain.  Concatenating them raw aligns a
            # sensitivity at image pixel (x, y) with the spatial
            # frequency (kx, ky) = (x, y) — a meaningless
            # correspondence for a conv, and the single entry transform
            # in FourierBridgeNetwork mistreats one half of the stack
            # whichever way ``force_pure_kspace`` is set.  FFT the maps,
            # match their level to the half they ride next to, and cap
            # their amplitude.  The rebind is LOCAL: ``_current_smaps``
            # stays image-domain for the SENSE projection / FiLM stash.
            smaps_k, _ = prepare_smaps_for_kspace_conditioning(
                smaps.detach(), noisy_images, channel_dim=concat_dim
            )
            model_input = torch.cat([noisy_images, smaps_k], dim=concat_dim)
        except Exception as e:
            logger.error(
                f"Failed to concat. noisy_images: {noisy_images.shape}, smaps: {smaps.shape}"
            )
            raise e
    else:
        model_input = noisy_images
    ctx.model_input = model_input
