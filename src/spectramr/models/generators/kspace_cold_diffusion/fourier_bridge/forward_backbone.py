"""``FourierBridgeNetwork.forward`` stage: seats in, adapter, backbone call."""

import logging
from contextlib import nullcontext

import torch

from spectramr.models.blocks.kspace_geometry_encoding import (
    as_interleaved_complex,
)
from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.channel_adapter import (
    ChannelAdapter,
)
from spectramr.models.interfaces.bottleneck import (
    batch_fold,
)

logger = logging.getLogger(__name__)


def run_backbone(self, timesteps, D, geometry, input_is_5d, kspace_complex, kwargs, units_sigma):

    seats: list[str] = []
    image_space_complex = kspace_complex
    for seat in self.seat_plan:
        image_space_complex = self._open_seat(
            seats, seat, self._apply_seat(seat, image_space_complex, units_sigma)
        )

    # 2. CHANNEL ADAPTATION
    # Convert to interleaved real for CNN: (B, C_complex, H, W) -> (B, 2*C_complex, H, W)
    if image_space_complex.dim() == 3:  # (B, H, W) single complex channel
        # Stack real and imag as channel dim: (B, 1, 2, H, W) -> (B, 2, H, W) interleaved
        real = image_space_complex.real.unsqueeze(1)  # (B, 1, H, W)
        imag = image_space_complex.imag.unsqueeze(1)  # (B, 1, H, W)
        image_input = torch.cat([real, imag], dim=1)  # (B, 2, H, W)
    else:
        # (B, C_complex, H, W) complex tensor
        # Interleave real and imag: (B, 2*C_complex, H, W)
        # Stack real/imag along channel, then permute to interleave: [R1, I1, R2, I2, ...]
        B, C, H, W = image_space_complex.shape
        real = image_space_complex.real  # (B, C, H, W)
        imag = image_space_complex.imag  # (B, C, H, W)
        # Stack to (B, C, 2, H, W), then permute to (B, 2*C, H, W)
        stacked = torch.stack([real, imag], dim=2)  # (B, C, 2, H, W)
        image_input = stacked.reshape(B, C * 2, H, W)  # (B, 2*C, H, W)

    # Appended AFTER the entry transform: the planes describe the k-space grid
    # in either domain, and joining as (plane, 0) pairs keeps the Re/Im pairing
    # of every channel before them.
    geometry_as_gain = getattr(self.backbone, "geometry_gain", None) is not None
    if geometry is not None:  # noqa: SIM102
        if geometry.shape[0] != image_input.shape[0]:
            raise ValueError(
                f"[FourierBridgeNetwork] geometry batch {geometry.shape[0]} does not "
                f"match the backbone input batch {image_input.shape[0]}."
            )
    if geometry is not None and geometry_as_gain:
        kwargs["geometry"] = geometry
    elif geometry is not None:
        image_input = torch.cat(
            [image_input, as_interleaved_complex(geometry).to(image_input.dtype)], dim=1
        )

    # 3. BACKBONE PROCESSING
    # [WIDTH CONTRACT] The backbone was built for exactly
    # ``config.in_channels``. Any other width is a caller bug and MUST
    # raise here rather than be coerced (CLAUDE.md #3, pitfalls #9/#16).
    #
    # This block used to *rebuild* ``self.channel_adapter`` for whatever
    # width arrived — "handles training vs validation using different
    # repetition-fusion paths" — and the projection it built was never
    # "learned". ``self.channel_adapter`` starts as ``None`` in
    # ``__init__`` and is constructed ONLY here, i.e. after the optimizer
    # captured ``model.parameters()``, so a non-Identity adapter carries
    # random weights that receive no update, enter no checkpoint, and are
    # redrawn on every width flip. #1326 fixed one caller
    # (ColdDiffusionInferenceStrategy); the training and multi-step
    # validation callers kept flipping 16ch <-> 8ch against each other, so
    # experiment_11_attention_none sampled its whole reverse loop through a
    # fresh random 1x1 projection — two validations of identical weights on
    # identical input disagreed by 137%.
    actual_in_ch = image_input.shape[1]
    if self.coil_agnostic:
        # One parameter tree for every coil count, so no adapter is built (ZeRO-safe).
        if actual_in_ch % 2:
            raise ValueError(
                f"[FourierBridgeNetwork] coil-agnostic backbone_type={self.backbone_type!r} "
                f"needs an even Re/Im-interleaved width, got {actual_in_ch}."
            )
    elif actual_in_ch != self.config.in_channels:
        raise ValueError(
            f"[FourierBridgeNetwork] Received a {actual_in_ch}-channel "
            f"input but this network was built for "
            f"{self.config.in_channels}. Coercing the width here would "
            "build an untrained 1x1 ChannelAdapter and silently degrade "
            "the output instead of failing (#1326). On a cold-diffusion "
            "sampling path this almost always means the S-maps did not "
            "reach the generator: pass `smaps=` (or `sensitivity_maps=`) "
            "to `sample()`/`forward()` so it can concatenate them, or "
            "Resolve the caller's width through "
            "`model_expects_smaps_concat(model)` rather than the arm's "
            "`condition_with_smaps` declaration -- an internal-DC backbone "
            "honours the declaration and is still built at 1x. If the arm "
            "genuinely should not be conditioned, set "
            "`condition_with_smaps: false`."
        )
    if self.channel_adapter is None and not self.coil_agnostic:
        # Width matches, so this is an Identity pass-through. It is kept as
        # a real submodule for module-tree and ``.to()`` compatibility.
        self.channel_adapter = ChannelAdapter(
            in_channels=actual_in_ch, out_channels=self.config.in_channels
        ).to(image_input.device)
        self._channel_adapter_in_channels = actual_in_ch
        self._channel_adapter_initialized = True

    if self.channel_adapter is not None:
        image_input = self.channel_adapter(image_input)

    # Pass timesteps explicitly with proper parameter name for backbones that support it
    # Filter out any conflicting 'time' from kwargs to avoid duplicate parameter error
    filtered_kwargs = {k: v for k, v in kwargs.items() if k != "time" and k != "timesteps"}

    # Only pass time parameters to backbones that support them
    kwargs_to_pass = filtered_kwargs.copy()
    if self.reads_timestep:
        kwargs_to_pass["time"] = timesteps
        kwargs_to_pass["timesteps"] = timesteps

    allowed_kwargs = self._backbone_named_kwargs()
    if allowed_kwargs is not None:
        kwargs_to_pass = {k: v for k, v in kwargs_to_pass.items() if k in allowed_kwargs}
    kwargs_to_pass = self._linear_measurement(kwargs_to_pass)
    # Depth was folded sample-major into the batch above; declared for embedding capture.
    # Skipped under Dynamo (ContextVar.set breaks the graph; capture refuses compiled models).
    capture_fold = (
        batch_fold(D) if input_is_5d and not torch.compiler.is_compiling() else nullcontext()
    )
    with capture_fold:
        image_output = self.backbone(image_input, **kwargs_to_pass)

    # Handle backbones that return tuples (e.g. NAFNet, or models with auxiliary outputs)
    if isinstance(image_output, tuple):
        image_output = image_output[0]

    if self.network_log_scale == "matched":
        start = self.reference_channels
        image_output = self._restore_input_scale(
            image_output, image_input[:, start : start + image_output.shape[1]]
        )

    if self.output_residual == "input":
        # The target's measured coils, after any prepended reference and ahead of the
        # S-map spectra and geometry planes, in the domain the backbone ran in.
        start = self.reference_channels
        measured = image_input[:, start : start + image_output.shape[1]]
        if measured.shape != image_output.shape:
            raise ValueError(
                f"output_residual='input' needs the backbone input to lead with the "
                f"predicted coils; got input {tuple(image_input.shape)} (reference width "
                f"{start}) against output {tuple(image_output.shape)}."
            )
        image_output = image_output + measured

    # DEBUG: Validate UNet output shape
    expected_channels = self.config.out_channels
    if image_output.shape[1] != expected_channels:
        logger.debug(
            f"WARNING: UNet output has {image_output.shape[1]} channels, expected {expected_channels}. Shape: {image_output.shape}"
        )
        logger.debug(
            f"DEBUG: config.in_channels={self.config.in_channels}, config.out_channels={self.config.out_channels}"
        )
    return image_output, image_space_complex, seats
