"""``KSpaceColdDiffusionGenerator.forward``: input handling and the stage calls."""

import logging

import torch

from spectramr.models.generators.bridge_seats import (
    needs_noise_sigma,
)
from spectramr.models.generators.kspace_cold_diffusion import (
    forward_clip,
    forward_conditioning,
    forward_dc,
    forward_smaps,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.conditioning import (
    contrast_index_route,
)

logger = logging.getLogger(__name__)


def forward(
    self,
    x: torch.Tensor,
    timesteps: torch.Tensor | None = None,
    *,
    return_pre_dc: bool = False,
    generator_dc: bool = True,
    **kwargs,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Forward pass for k-space cold diffusion.

    Args:
        x: Input k-space tensor (B, C, H, W) or (B, C, H, W, D)
        timesteps: Diffusion timesteps tensor (B,). CRITICAL: Must be passed for proper diffusion!
        return_pre_dc: Also return the pre-DC proposal in eval mode. Declared
            explicitly rather than read out of ``**kwargs`` so a misspelling
            is a ``TypeError`` at the call site instead of a silently
            ignored key that hands back a bare tensor -- the caller would
            then unpack a tensor and measure the wrong half of the model.
        generator_dc: Run this generator's own DC layer, centre passthrough and
            output clip. The reverse sampler passes ``False``: it owns DC
            against the true measurement, and the ``kspace_measured`` it hands
            an internal-DC backbone is the reverse state, not data.
        **kwargs: Additional arguments (mask, kspace_measured,
            sensitivity_maps, etc.)

    Returns:
        ``x_out`` alone, or ``(x_out, x_pre_dc)`` when training or when
        ``return_pre_dc`` is set. The annotation used to claim a bare
        ``Tensor`` while the training branch already returned a 2-tuple.
    """
    # Stash S-maps so KAN attention can FiLM on them, and so the S-map
    # concat below can find them. The block walks self via
    # _parent_generator to find the stash.
    #
    # An explicit kwarg wins and refreshes the stash; when there is none we
    # FALL BACK to whatever is already stashed instead of overwriting it
    # with ``None``. ``sample()`` stashes the maps once and then drives the
    # reverse loop, which re-enters this method with only ``(x, t)`` — an
    # unconditional write here wiped the maps at reverse step 1 and left
    # every subsequent step unconditioned.
    smaps = kwargs.get("sensitivity_maps")
    if smaps is None:
        smaps = kwargs.get("smaps")
    if smaps is not None:
        self.set_current_smaps(smaps)
    else:
        smaps = getattr(self, "_current_smaps", None)

    # The stashed mask is read only inside ``mask_scope`` (``sample()`` and the
    # probes): an explicit mask never writes it, so no batch's support can
    # condition a later bare call.
    if kwargs.get("mask") is None and getattr(self, "_mask_scope_active", False):
        kwargs["mask"] = self._current_mask

    # The contrast id is read from the stash but only ``sample()`` writes it,
    # scoped to its reverse loop: a write here outlived the training batch and
    # conditioned every later call that carried no contrast on that batch's (#2435).
    if (
        kwargs.get("contrast_idx") is None
        and getattr(self, "_current_contrast_idx", None) is not None
    ):
        kwargs["contrast_idx"] = self._current_contrast_idx

    reference = kwargs.pop("reference", None)
    if reference is not None:
        self.set_current_reference(reference)
    else:
        reference = getattr(self, "_current_reference", None)

    # Handle TorchIO 5D tensors (B, C, H, W, D) - process each slice
    original_shape = x.shape  # noqa: F841
    is_5d = x.dim() == 5

    # [PHYSICS INTEGRATION] Learnable Temporal/NEX Fusion
    # Distinguish multi-repetition [B, Reps, Coils, Ky, Kx] from volumetric [B, C, H, W, D]
    # In multi-repetition, the 3rd dimension (index 2) is the number of coils (in_channels)
    # ``supports_repetition_fusion`` first: ``rep_fusion`` is now None unless
    # the arm opted in, so the shape test must not be reached without it.
    #
    # KNOWN-UNREACHABLE ON REAL DATA -- do not read this branch as live.
    # ``x.shape[2] == self.in_channels`` asks for a rep-MAJOR layout
    # ``[B, Reps, Coils, Ky, Kx]``. No dataset in this repository emits that:
    # M4Raw stacks repetitions LAST (``m4raw_dataset.py:411`` ->
    # ``(2, H, W, Reps)``, which TorchIO batches to ``(B, C, H, W, D=Reps)``),
    # so ``shape[2]`` is H (256) and ``in_channels`` is 8 or 16. The
    # comparison cannot hold. Wiring the layout contract is tracked
    # separately -- see the NN16 filing referenced from #1173. Left in place
    # rather than deleted (capability to wire, not dead weight to drop).
    if (
        is_5d
        and self.supports_repetition_fusion
        and x.shape[1] > 1
        and x.shape[2] == self.in_channels
    ):
        x = self.rep_fusion(x)

    # Squeeze all trailing singleton dimensions to ensure 4D or 5D
    # (B, C, H, W, 1) or (B, C, H, W, 1, 1) -> (B, C, H, W)
    while x.dim() > 5 or (x.dim() == 5 and x.shape[-1] == 1):
        if x.shape[-1] == 1:
            x = x.squeeze(-1)
        else:
            break

    # For 5D volumes, delegate to FourierBridgeNetwork which handles 5D properly
    # FourierBridgeNetwork will reshape (B,C,H,W,D) -> (B*D,C,H,W) and back

    # Use 'timesteps' consistently with strategy
    if timesteps is None:
        raise ValueError(
            "[KSpaceColdDiffusionGenerator] forward() received no timesteps: the rung is "
            "unknown, and conditioning on t=0 would collapse the model to the identity. "
            "Pass one timestep per sample."
        )

    # [REMOVED] log_scaling dynamic scale computation
    # It has been refactored into KSpaceNormalizationTransform in the data pipeline.

    # [ARCHITECT IMPLEMENTATION] Delegate to Fourier Bridge
    # The bridge handles:
    # 1. iFFT (k-space -> Image)
    # 2. UNet (Image Space Denoising)
    # 3. FFT (Image -> k-space)
    # Filter out any conflicting parameters that FourierBridgeNetwork doesn't accept
    filtered_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k
        not in [
            "time",
            "timesteps",
            "acquired",
            "measurement_noise_sigma",
            "smaps",
            "sensitivity_maps",
        ]
    }
    if needs_noise_sigma(self.seat_plan):
        filtered_kwargs["measurement_noise_sigma"] = self._network_units_sigma(kwargs)

    # One gate for the maps: only a backbone declaring ``reads_coil_maps`` receives them,
    # the same ones the SENSE projector reads below, stashed ones included.
    if self._backbone_reads_coil_maps and smaps is not None:
        filtered_kwargs["smaps"] = smaps
    if self._backbone_reads_measurement:
        filtered_kwargs["anchor_kspace"] = self._anchor_kspace(kwargs)

    # Pass max_timesteps down to bridge network for scaling
    filtered_kwargs["max_timesteps"] = float(self.num_timesteps)
    filtered_kwargs["timestep_scale"] = self._timestep_embedding_scale

    # Contrast conditioning: fuse contrast embedding into backbone kwargs
    contrast_idx = filtered_kwargs.pop("contrast_idx", None)
    route = contrast_index_route(
        self.contrast_conditioning, contrast_idx is not None, self.num_contrasts
    )
    if route == "embed":
        c_emb = self.contrast_embedding(contrast_idx.long().to(x.device))
        filtered_kwargs["contrast_emb"] = c_emb
    B, D_dim, is_volumetric_5d, timesteps, x_out = forward_conditioning.condition_and_run(  # noqa: N806
        self, x, timesteps, filtered_kwargs, kwargs, reference, smaps
    )
    x_out, x_pre_dc = forward_smaps.project_smaps(
        self, timesteps, B, D_dim, is_volumetric_5d, smaps, x_out
    )
    # A non-cold_mri sampler re-enters forward bare and owns data consistency itself.
    generator_dc = generator_dc and not getattr(self, "_sampler_owns_dc", False)
    dc_support, generator_dc, x_out = forward_dc.apply_dc(self, generator_dc, kwargs, x_out)
    return forward_clip.clip_and_return(
        self, return_pre_dc, generator_dc, dc_support, kwargs, x_out, x_pre_dc
    )
