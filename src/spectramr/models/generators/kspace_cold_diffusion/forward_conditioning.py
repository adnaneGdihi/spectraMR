"""``KSpaceColdDiffusionGenerator.forward`` stage: condition_and_run."""

import logging

import torch

from spectramr.models.blocks.contrast_conditioning import (
    expand_contrast_over_slices,
)
from spectramr.models.generators.kspace_cold_diffusion.fourier_bridge.network import (
    FourierBridgeNetwork,
)
from spectramr.models.generators.reference_conditioning import (
    prepend_reference,
)

logger = logging.getLogger(__name__)


def condition_and_run(self, x, timesteps, filtered_kwargs, kwargs, reference, smaps):
    B = D_dim = None  # bound only when the input is 5-D, and read only then  # noqa: N806

    # [PHYSICS INTEGRATION] Force the prediction onto the SENSE manifold.
    # ``smaps`` was resolved from kwargs-or-stash at the top of this method.

    # [S-MAP CONDITIONING — ONE OWNER, CLAUDE.md #17]
    # Gate on ``self.expects_smaps_concat``, the same predicate that sized
    # the backbone in ``__init__``, plus "the stack arrived un-doubled".
    #
    # The retired gate required ``self.in_channels == self.out_channels *
    # 2``, which is False for every arm in the corpus (in==out==8 there;
    # the doubling is applied to the BACKBONE's width, not the generator's),
    # so this branch was dead code — and it was further filtered by a
    # ``_no_concat_backbones`` set that listed ``complex_unet`` even though
    # ``_INTERNAL_DC_BACKBONES`` does not, i.e. two owners disagreeing about
    # one backbone: 60 of the corpus's 96 cold-diffusion arms.
    #
    # With the gate live, every entry point converges on the trained width:
    # the training strategy and the inference strategy pre-concatenate and
    # arrive at ``2 * in_channels`` (skipped here), while the multi-step
    # validation sampler re-enters with a bare ``in_channels`` measurement
    # and is completed here, per reverse step, against the CURRENT ``x``.
    if (
        smaps is not None
        and self.expects_smaps_concat
        and x.shape[1] == self.in_channels
        and x.dim() == smaps.dim()
    ):
        # [DOMAIN] ``x`` is k-space; ``smaps`` arrives image-domain from
        # the strategy's ``_current_smaps``.  Same treatment as the
        # strategy-side concat, or this fallback path trains on a different
        # stack than the primary one.  LOCAL name: ``smaps`` itself must
        # stay image-domain for ``self.sense_projector`` below.
        from spectramr.infrastructure.physics.coil_sensitivity import (
            prepare_smaps_for_kspace_conditioning,
            smaps_kspace_spectrum,
        )

        # [DTYPE] Match the maps' complexity to ``x`` BEFORE preparing them.
        # ``prepare_smaps_for_kspace_conditioning`` preserves the channel
        # count, so concatenating complex maps onto a real stack does not
        # fail — ``torch.cat`` promotes the whole stack to complex, and the
        # entry transform above then interleaves C complex channels into
        # 2*C real ones. A 4-coil complex map set therefore turns an 8+4
        # concat into a 24-channel backbone input. The strategy-side concat
        # aligns dtype first (diffusion.py::_prepare_diffusion_inputs); do
        # the same here so a caller that hands over raw ESPIRiT output is
        # correct rather than merely lucky. ``smaps`` itself stays
        # image-domain complex for ``self.sense_projector`` below.
        smaps_c = smaps
        if not torch.is_complex(x) and torch.is_complex(smaps_c):
            _spatial = smaps_c.shape[2:]
            _perm = [0, 1, len(_spatial) + 2, *range(2, 2 + len(_spatial))]
            smaps_c = (
                torch.view_as_real(smaps_c)
                .permute(*_perm)
                .reshape(smaps_c.shape[0], -1, *_spatial)
                .contiguous()
            )
        elif torch.is_complex(x) and not torch.is_complex(smaps_c):
            smaps_c = torch.complex(smaps_c, torch.zeros_like(smaps_c))

        # Keyed on the stashed maps, so the reverse loop transforms them once. Exact when
        # ``smaps_c`` is ``smaps`` or its interleaving: the round trip copies a contiguous field.
        spectrum = (
            smaps_kspace_spectrum(smaps)
            if torch.is_complex(smaps) == torch.is_complex(x)
            or (torch.is_complex(smaps) and smaps.is_contiguous())
            else None
        )
        smaps_k, _ = prepare_smaps_for_kspace_conditioning(
            smaps_c, x, channel_dim=1, spectrum=spectrum
        )
        x = torch.cat([x, smaps_k], dim=1)

    x = prepend_reference(x, reference, self.reference_channels)

    # [5D RESHAPE FIX] Reshape 5D to 4D
    is_volumetric_5d = x.dim() == 5
    if is_volumetric_5d:
        # upstream diffusion strategy permutes 5D inputs to [B, D, C, H, W]
        B, D_dim, C, H, W = x.shape  # noqa: N806
        x = x.contiguous().view(B * D_dim, C, H, W)
        if timesteps is not None:
            # Repeat timesteps for each depth slice
            timesteps = timesteps.repeat_interleave(D_dim)
        units_sigma = filtered_kwargs.get("measurement_noise_sigma")
        if units_sigma is not None and units_sigma.numel() > 1:
            filtered_kwargs["measurement_noise_sigma"] = units_sigma.reshape(-1).repeat_interleave(
                D_dim
            )
        # The contrast embedding was built per volume above, so it follows
        # the timesteps onto the slices or the backbone refuses the batch.
        if filtered_kwargs.get("contrast_emb") is not None:
            filtered_kwargs["contrast_emb"] = expand_contrast_over_slices(
                filtered_kwargs["contrast_emb"], B * D_dim, D_dim
            )

        # Flatten 5D kwargs to 4D to match x
        for kwarg_name in ["mask", "kspace_measured", "smaps"]:
            if kwarg_name in filtered_kwargs and filtered_kwargs[kwarg_name] is not None:
                kwarg_tensor = filtered_kwargs[kwarg_name]
                if kwarg_tensor.dim() == 5:
                    # kspace_measured and smaps are [B, D, C, H, W] due to upstream permute
                    # mask may be [B, C, H, W, D] or expanded incorrectly.
                    if kwarg_name == "mask":
                        # mask is [B, C, H, W, D]
                        k_b, k_c, k_h, k_w, k_d = kwarg_tensor.shape
                        if k_d == D_dim:
                            filtered_kwargs[kwarg_name] = kwarg_tensor.permute(
                                0, 4, 1, 2, 3
                            ).reshape(k_b * k_d, k_c, k_h, k_w)
                        else:
                            # Fallback if mask is already [B, D, C, H, W]
                            filtered_kwargs[kwarg_name] = kwarg_tensor.contiguous().view(
                                B * D_dim,
                                kwarg_tensor.shape[2],
                                kwarg_tensor.shape[3],
                                kwarg_tensor.shape[4],
                            )
                    else:
                        # [B, D, C, H, W]
                        k_b, k_d, k_c, k_h, k_w = kwarg_tensor.shape
                        filtered_kwargs[kwarg_name] = kwarg_tensor.contiguous().view(
                            k_b * k_d, k_c, k_h, k_w
                        )

    geometry = self._geometry_planes(x, filtered_kwargs.get("mask"), kwargs.get("acquired"))
    if geometry is not None and not isinstance(self.backbone, FourierBridgeNetwork):
        # PureKSpaceUNet consumes k-space directly, so the planes join here.
        x = torch.cat([x, self._geometry_like(geometry, x)], dim=1)
    elif geometry is not None:
        # The bridge appends them after its entry transform: an iFFT'd geometry
        # plane would be a different, meaningless map.
        filtered_kwargs["geometry"] = geometry

    # Both wrappers take t; the bridge forwards it only to a backbone whose caps read it.
    kwargs_to_pass = {**filtered_kwargs, "timesteps": timesteps}

    x_out = self.backbone(x, **kwargs_to_pass)
    return B, D_dim, is_volumetric_5d, timesteps, x_out
