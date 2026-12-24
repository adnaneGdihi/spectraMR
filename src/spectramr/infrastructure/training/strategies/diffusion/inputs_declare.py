"""Model-input declaration stage of the model-input preparation."""

import logging

import torch

from spectramr.core.snapshot_trace import ChannelSegment
from spectramr.infrastructure.physics.coil_sensitivity import SMAP_KSPACE_PEAK_RATIO
from spectramr.infrastructure.training.strategies.diffusion.validation_keys import (
    cold_model_input_key,
)

logger = logging.getLogger(__name__)


def declare_model_input(self, ctx):
    b = ctx.b
    c = ctx.c
    current_step = ctx.current_step
    h = ctx.h
    mask = ctx.mask
    model_input = ctx.model_input
    noisy_images = ctx.noisy_images
    target_batch = ctx.target_batch
    w = ctx.w
    # Log model input statistics if needed
    if current_step % self.config.logging.intervals.log == 0:  # noqa: SIM102
        if logger.isEnabledFor(logging.INFO):
            try:
                with torch.no_grad():
                    # Convert complex tensors to magnitude before stats
                    stats_input = (
                        model_input.abs() if torch.is_complex(model_input) else model_input
                    )
                    stats_tensor = torch.stack(
                        [
                            stats_input.mean(),
                            stats_input.std(),
                            stats_input.min(),
                            stats_input.max(),
                        ]
                    )
                    mi_mean, mi_std, mi_min, mi_max = stats_tensor.detach().cpu().numpy()

                mag_info = ""
                if not torch.is_complex(model_input) and model_input.shape[1] % 2 == 0:
                    b, c, h, w = model_input.shape

                    complex_view = model_input.view(b, c // 2, 2, h, w)
                    mag = torch.sqrt(complex_view[:, :, 0] ** 2 + complex_view[:, :, 1] ** 2)
                    with torch.no_grad():
                        mag_stats = torch.stack([mag.mean(), mag.max()])
                        mag_mean, mag_max = mag_stats.detach().cpu().numpy()
                    mag_info = f" | Mag(Mean/Max): {mag_mean:.4f}/{mag_max:.4f}"

                self.logging_service.log_info(
                    f"📥 Model Input [Step {current_step}] | "
                    f"Shape: {list(model_input.shape)} | "
                    f"Stats: μ={mi_mean:.4f}, σ={mi_std:.4f}, Range=[{mi_min:.4f}, {mi_max:.4f}]{mag_info}"  # noqa: RUF001
                )
            except Exception as e:
                logger.warning(f"Failed to compute model_input stats: {e}")

    # Name the degraded tensor and its parts for the snapshot; the
    # ``[noisy_kspace || smaps]`` concat is split so each half renders in
    # its own domain (findings booklet 2026-05-05 VIS-1). A no-op unless
    # the snapshot schedule selected this step.
    snap: dict[str, torch.Tensor] = {
        "noisy_kspace": noisy_images,
        "target": target_batch,
        "mask": mask,
    }
    _maps = getattr(self, "_current_smaps", None)
    if torch.is_tensor(_maps):
        # Image-domain maps, rendered per coil; ``smaps`` below is the
        # k-space conditioning half built from them.
        snap["coil_maps"] = _maps.detach()
    # ``model_input`` differs from ``noisy_images`` only when
    # smaps were concatenated above. Surface the concatenated half
    # separately so the previewer renders it in its OWN domain.
    _segments: dict[str, list[ChannelSegment]] = {}
    smaps_concatenated = False
    if model_input is not noisy_images:  # noqa: SIM102
        if model_input.shape[1] > noisy_images.shape[1]:
            smaps_part = model_input[:, noisy_images.shape[1] :]
            snap["smaps"] = smaps_part
            # Record the REAL model input too, not only its two halves.
            # Splitting the parts (VIS-1, above) kept the PICTURE right
            # but left the artifact unable to answer the first question a
            # reader asks of it -- how many channels does the network
            # actually receive? -- because no row in the table was ever
            # the concatenated tensor. Reading `noisy_kspace` at 8ch beside
            # `smaps` at 8ch, with the 16ch concat nowhere, is what makes
            # "is it single coil? is it a squashed tensor?" unanswerable
            # from the snapshot. `channel_segments` now renders each half
            # in its own domain, so the faithful record and the readable
            # picture stop being in tension (non-negotiable 14).
            snap["model_input"] = model_input
            _segments["model_input"] = [
                ("kspace", noisy_images.shape[1], True, True),
                # This half is ``fft2c``'d maps since #1327, so it is
                # k-space -- consistent with ``smaps`` being listed in
                # ``in_kspace_keys`` just below. Declaring it
                # image-domain here would have the SAME tensor rendered
                # two ways in one artifact. It is NOT ``log1p``'d
                # though: it reaches the concat straight from
                # ``fft2c``, while ``noisy_images`` descends from the
                # ``apply_kspace_normalization``-compressed target. The
                # fourth field is what says so.
                ("smaps", smaps_part.shape[1], True, False),
            ]
            smaps_concatenated = True
    self._declare_model_input(
        snap,
        channel_segments=_segments,
        # Explicit, not None: the fallback is a ``"kspace"`` substring
        # match over key names, which would miss ``target`` and
        # ``smaps``. ``mask`` is omitted on purpose -- a sampling mask
        # IFFTs to noise. ``smaps`` IS listed whenever it was
        # concatenated: this key holds the half actually fed to the
        # model, and since ``prepare_smaps_for_kspace_conditioning``
        # that half is k-space, not the image-domain maps. (The
        # separate ``_current_smaps``-sourced snapshot elsewhere in this
        # class stays image-domain and stays off this list -- VIS-1
        # is about naming the domain of the tensor you actually stored.)
        in_kspace_keys=(
            {"noisy_kspace", "target", "smaps"}
            if smaps_concatenated
            else {"noisy_kspace", "target"}
        ),
        # Explicit for the same reason, pointing the other way.
        # ``smaps`` is k-space (above) but is deliberately ABSENT here:
        # it arrives straight from
        # ``prepare_smaps_for_kspace_conditioning``'s ``fft2c`` and
        # never passed through ``apply_kspace_normalization``'s
        # ``log1p``, whereas ``noisy_kspace`` and ``target`` both
        # descend from the compressed target. ``model_input`` IS listed
        # -- it is a mix, and its ``channel_segments`` above carry the
        # per-half answer. Leaving this None would decompress the maps
        # with ``expm1``, which is what makes the standalone
        # ``smaps.png`` and the ``model_input__smaps.png`` segment --
        # the SAME tensor -- come out as two different pictures.
        log_scaled_keys={"noisy_kspace", "target", "model_input"},
        # Which tensor the forward process degraded, stamped into the
        # artifact that shows the result -- reading the PNG should not
        # require cross-referencing resolved_config.json to learn
        # whether the measurement or the (NEX-averaged) target was
        # re-masked. ``mask``'s mean in the same JSON is the sampling
        # fraction, i.e. 1/R for the rung this step happened to draw.
        # ``model_input_key`` names the key that IS the model input, so
        # it must follow what was actually recorded. It read
        # "noisy_kspace" unconditionally, which is true only when no
        # smaps were concatenated; with conditioning on (the default for
        # kspace_cold_diffusion, and what this arm runs) the network is
        # fed the 16-channel concat and `noisy_kspace` is merely its
        # first half. A reader trusting the label concluded the model
        # sees 8 channels when the first conv has 16 input planes.
        extra={
            "degradation_source": self._cold_degradation_source(),
            "model_input_key": cold_model_input_key(snap),
            "note": (
                (
                    "'model_input' is the tensor fed to the model: "
                    "cat([noisy_kspace, smaps], dim=1). 'noisy_kspace' "
                    "is its k-space half (the degradation_source tensor "
                    "zero-filled by the forward process, "
                    "q_sample = x_0 * mask); 'smaps' is its "
                    "conditioning half -- fft2c of the coil maps, "
                    "level-matched and amplitude-capped (#1327), so "
                    "k-space like the first half. "
                )
                if "model_input" in snap
                else (
                    "'noisy_kspace' is the tensor fed to the model: the "
                    "degradation_source tensor zero-filled by the "
                    "forward process (q_sample = x_0 * mask). "
                )
            )
            + (
                "The base strategy's 'first_steps/input_prepared' is "
                "PRE-degradation -- _prepare_model_input only converts "
                "domain."
            ),
            # DECLARED vs APPLIED for the conditioning half
            # (non-negotiable 14). The per-sample RMS gain is a device
            # tensor and this declaration runs EVERY step, so reading it
            # numerically here would be a per-step sync (non-negotiable
            # 9). It is recoverable from the artifact instead: the gain
            # is by construction rms('noisy_kspace') / rms(fft2c(maps)),
            # and both tensors are in this same snapshot.
            "smaps_conditioning": (
                {
                    "domain": "kspace",
                    "transform": "fft2c",
                    "level": "per-sample RMS matched to 'noisy_kspace'",
                    "amplitude_cap_x_reference_peak": (SMAP_KSPACE_PEAK_RATIO),
                }
                if smaps_concatenated
                else None
            ),
        },
    )
