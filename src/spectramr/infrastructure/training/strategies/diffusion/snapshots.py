"""Output and cascade snapshots of DiffusionTrainingStrategy."""

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.core.snapshot_trace import ChannelSegment
from spectramr.infrastructure.training.strategies.residual_ensemble_seam import (
    ResidualRung,
    gate_open_rings,
)


def _build_output_snapshot(
    self,
    hr_fakes_for_loss: torch.Tensor,
    predicted_output: Any,
    target_for_loss: torch.Tensor,
    input_batch: torch.Tensor,
    mask: torch.Tensor | None,
    model_input: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Build the tensor dict for the model-output TRAINING snapshot.

    Captures the LIVE-weights model OUTPUT (post-DC, and pre-DC when the
    generator exposed it) alongside the input/target/mask. The legacy
    training snapshot was emitted from ``_prepare_diffusion_inputs`` —
    STRICTLY BEFORE the generator forward — so it only ever held inputs and
    could never show what the model produced. Surfacing the output here
    lets us (a) rule out a validation-image-SAVE bug as the source of the
    "blob", and (b) distinguish a genuine model failure from EMA-lag:
    validation evaluates the EMA shadow weights, NOT these live weights, so
    a sharp output here next to a blobby EMA validation = EMA-lag confirmed.

    ``model_input`` is the *degraded* tensor actually fed to
    ``model.forward`` (``x_t = target * mask_t``, post any measurement
    conditioning) — distinct from ``input`` (the raw undersampled
    measurement ``input_batch``). Surfacing it lets a reviewer SEE what the
    model received and, via the snapshot's domain-superposition detector,
    confirm the undersampling mask landed in k-space (a dense aliased image)
    and not the image domain (zeroed image lines). 2026-07-06.
    """
    snap: dict[str, torch.Tensor] = {
        "model_output_post_dc": hr_fakes_for_loss.detach(),
        "target": target_for_loss.detach(),
        "input": input_batch.detach(),
    }
    if model_input is not None and torch.is_tensor(model_input):
        snap["model_input"] = model_input.detach()
    if (
        isinstance(predicted_output, tuple)
        and len(predicted_output) > 1
        and torch.is_tensor(predicted_output[1])
    ):
        snap["model_output_pre_dc"] = predicted_output[1].detach()
    gen = getattr(self, "generator_model", None)
    backbone = getattr(unwrap_model(gen), "last_backbone_output", None) if gen is not None else None
    if torch.is_tensor(backbone) and backbone.shape == hr_fakes_for_loss.shape:
        snap["model_output_backbone"] = backbone
    projected = (
        getattr(unwrap_model(gen), "last_backbone_projected", None) if gen is not None else None
    )
    if torch.is_tensor(projected) and projected.shape == hr_fakes_for_loss.shape:
        snap["model_output_backbone_projected"] = projected
    if mask is not None and torch.is_tensor(mask):
        snap["mask"] = mask.detach()
    _smaps = getattr(self, "_current_smaps", None)
    if torch.is_tensor(_smaps):
        snap["coil_maps"] = _smaps.detach()
    return snap


def _snapshot_realised_acceleration(
    self, mask: torch.Tensor | None, acquired_plane: torch.Tensor | None
) -> list[float | None] | str | None:
    """Per-sample ``acquired / sampled`` PE lines of the step's mask, or None.

    Reads the mask at the sample's own timestep, so the value is the rung the
    snapshot shows. ``acquired_plane`` (when declared) restricts the numerator
    to lines the scanner wrote. Runs only once a write is certain (deferred
    ``extra``), so the host read is off the per-step path.
    """
    from spectramr.core.acquired_lines import acquired_lines

    gen = unwrap_model(getattr(self, "generator_model", None))
    line_dim = getattr(getattr(gen, "kspace_process", None), "line_dim", None)
    if mask is None or line_dim is None:
        return None
    sampled = acquired_lines(mask, line_dim).sum(-1)
    if acquired_plane is None:
        acquired = torch.full_like(sampled, mask.shape[-1] if line_dim == -1 else mask.shape[-2])
    else:
        acquired = acquired_lines(acquired_plane, line_dim).sum(-1)
    return [
        round(float(a) / float(s), 3) if s > 0 else None
        for a, s in zip(acquired.tolist(), sampled.tolist(), strict=True)
    ]


def _emit_cascade_val_snapshot(
    self,
    hr_fakes: torch.Tensor,
    target_batch: torch.Tensor,
    *,
    accel: float,
    timestep: int,
    residual_sample: torch.Tensor | None = None,
) -> None:
    """Snapshot the 8x rung's validation prediction, the reverse sampler's own output.

    Caller wraps this in :meth:`snapshot_source` ``("val")``. The zero-filled
    input and mask are read from the rung state stashed by
    ``_generate_validation_prediction``, which must still be unconsumed. Under a
    residual, ``residual_sample`` is member 0 in the scoring basis and the stashed
    rung supplies the analytic k-space std and ``extra.residual``.
    """
    tensors: dict[str, torch.Tensor] = {
        "model_output_post_dc": hr_fakes.detach(),
        "target": target_batch.detach(),
    }
    zero_filled = getattr(self, "_zf_measurement", None)
    if torch.is_tensor(zero_filled):
        tensors["input"] = zero_filled.detach()
    rung_mask = getattr(self, "_rung_mask", None)
    if torch.is_tensor(rung_mask):
        tensors["mask"] = rung_mask.detach()
    validation_cfg = self.config.validation
    multistep = bool(validation_cfg.sampling.enable_multistep_cold) if validation_cfg else False
    residual_extra: dict[str, Any] = {}
    rung = self._residual_rung
    if isinstance(rung, ResidualRung) and residual_sample is not None:
        tensors["sample_post_residual"] = residual_sample.detach()
        tensors["residual_kspace_std"] = rung.std.detach()
        seam = self._residual_seam
        residual_extra["residual"] = {
            "mode": validation_cfg.sampling.residual.mode,
            "seed": getattr(unwrap_model(self.generator_model), "sampler_seed", None),
            "n": int(rung.members.shape[0]),
            "gate_open": gate_open_rings(rung),
            "artifact_sha256": None if seam is None else seam.artifact_sha256,
        }
    self.save_debug_snapshot(
        tensors,
        tag="cascade_val_8x",
        extra={
            "acceleration": accel,
            "timestep": timestep,
            "validation_sampling": "multistep_cold" if multistep else "single_step",
            "reverse_sampling_mode": getattr(
                unwrap_model(getattr(self, "generator_model", None)), "_reverse_mode", None
            ),
            # The validation pass swaps the EMA shadow in for its whole span
            # (pipelines/train.py), so the env's EMA presence is the answer.
            "ema": getattr(getattr(self, "env", None), "ema", None) is not None,
            **residual_extra,
        },
        # residual_kspace_std is a real std map per bin, never inverse-transformed.
        in_kspace_keys={"input", "target", "model_output_post_dc"}
        | ({"sample_post_residual"} & set(tensors)),
    )


def _model_input_channel_segments(
    self, snap: Mapping[str, torch.Tensor]
) -> dict[str, list[ChannelSegment]]:
    """Declare the domain of each channel block of ``model_input``.

    ``_prepare_diffusion_inputs`` builds the tensor the network is fed as
    ``torch.cat([noisy_images, smaps_k], dim=1)``. ``noisy_images`` is
    real-stacked k-space (``log1p``-compressed when the arm enables k-space
    log scaling). The maps half was image-domain when this helper was
    written, which is what made the previewer's blanket IFFT draw a bright
    DC pixel plus the horizontal/vertical ridge -- the crosshair on
    ``experiment_11_attention_none``'s ``model_input.png`` while the k-space
    the model received was fine.

    Since #1327 that half is ``prepare_smaps_for_kspace_conditioning``'s
    output, i.e. ``fft2c`` of the maps, level-matched and amplitude-capped.
    **Both segments are therefore k-space now**, and the split survives for
    two reasons that outlived the one it was born for. The widths are
    unaffected -- ``prepare_smaps_for_kspace_conditioning`` round-trips
    dtype and shape, so deriving them from ``_current_smaps`` (which stays
    image-domain, for the SENSE projection) remains correct.

    First, the two halves have different level statistics, so rendering
    them jointly still lets the maps' spectrum dominate the k-space half's
    dynamic range. Second -- and this is why the segments carry a fourth
    field -- only the ``x_t`` half is ``log1p``-compressed. The maps go
    into the concat straight from ``fft2c``, so declaring them k-space
    earns them the IFFT they now need but must NOT earn them the arm's
    ``expm1``: that would clamp every bin above
    ``DECOMPRESS_MAGNITUDE_CEILING`` to one value and render a phase-only,
    washed-out map. Domain and compression are declared separately because
    this tensor genuinely disagrees with itself about them.

    The split is derived from the smaps tensor that was concatenated, not
    from a constant: ``num_physical_coils`` is per-arm and the maps reach
    here complex on some paths and already real-stacked on others. When no
    smaps were concatenated, ``model_input`` IS the k-space and no
    declaration is emitted -- an empty mapping leaves rendering unchanged.
    """
    model_input = snap.get("model_input")
    smaps = getattr(self, "_current_smaps", None)
    if not torch.is_tensor(model_input) or not torch.is_tensor(smaps):
        return {}
    if model_input.dim() < 2 or smaps.dim() < 2:
        return {}

    # Width the maps occupy once real-stacked, matching the conversion
    # `_prepare_diffusion_inputs` applies before the concat.
    smaps_width = smaps.shape[1] * (2 if torch.is_complex(smaps) else 1)
    kspace_width = model_input.shape[1] - smaps_width
    if kspace_width <= 0:
        # No concat happened (or the maps are not what we think). Say so
        # rather than guess a split -- a wrong one would put a confident
        # filename on a wrong picture.
        return {}
    return {
        "model_input": [
            ("kspace", kspace_width, True, True),
            # k-space since #1327, but NEVER ``log1p``'d -- see the
            # docstring. The fourth field is what keeps those two facts
            # from being read off one another.
            ("smaps", smaps_width, True, False),
        ]
    }
