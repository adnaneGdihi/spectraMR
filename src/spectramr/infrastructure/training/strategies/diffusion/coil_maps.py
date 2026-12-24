"""Coil-map estimation and acquired-plane helpers of DiffusionTrainingStrategy."""

from typing import Any

import torch

from spectramr.core.tensor_memo import TensorMemo
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.calibration_core import estimate_conditioning_smaps
from spectramr.infrastructure.physics.coil_sensitivity import (
    estimate_smaps_calibrated,
    resolve_estimation_settings,
)
from spectramr.infrastructure.training.strategies.diffusion.config_reads import resolved_once
from spectramr.infrastructure.training.utils.coil_scoring_basis import (
    maps_to_raw_basis,
    stashed_unwhitener,
)


def _estimate_smaps_from_acs(self, acs_kspace_t: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Estimate coil sensitivity maps from the ACS k-space, through the physics owner.

    Not memoized. The content-fingerprint memo this replaces took
    ``mag.sum().item()`` and ``mag.amax().item()`` on every training step
    and could not hit, because each step brings a new batch; the reverse
    sampler it was written for no longer calls it (#1244). No other key
    is free and safe: the 5-D path reshapes the target into a new tensor
    on every call, so a batch-identity key misses too.
    """
    # Estimate + ACS confinement + RSS normalisation through the physics
    # SSOT, which detaches. This block used to normalise on the acs_size
    # grid and then interpolate up, which collapsed RSS to 0.0024 between
    # grid nodes (#2213); the owner does it in the order that cannot.
    # The physics owner resolves the configured method and sub-knobs; a bare
    # instance with no config gets its defaults (power_iter, no sub-knobs).
    method, est_kwargs = resolve_estimation_settings(getattr(self, "config", None))
    return estimate_smaps_calibrated(
        acs_kspace_t,
        log_scaled=self._kspace_log_scaled_for_maps(),
        method=method,
        out_size=(h, w),
        **est_kwargs,
    )


def _smaps_from_measured_input(self, input_batch: torch.Tensor | None) -> torch.Tensor | None:
    """Conditioning maps calibrated from the measured input, never from the target.

    The input arrives before the rung mask; ``calibration_region`` decides whether the
    estimator reads its full ACS or only the ladder's guaranteed core (``calibration_core``).
    The one source for training and validation, and the one predict uses, so a checkpoint
    is graded with the maps it trained with. On M4Raw the target is the NEX mean, which
    holds the repetitions a held-out-repetition judge scores against. Run provenance records
    this source as ``reverse_path.CONDITIONING_MAPS_SOURCE`` and the region beside it.
    """
    if not isinstance(input_batch, torch.Tensor):
        raise ValueError(
            "[S-Maps] Coil-map calibration needs the measured input k-space, got "
            f"{type(input_batch).__name__}. The target is not a calibration source: "
            "deployment has only the measurement."
        )
    gen = getattr(self.generator_model, "module", self.generator_model)
    process = getattr(gen, "kspace_process", None)
    # Every validation rung (and its images pass) asks for the same input's maps:
    # estimate once per input tensor. The estimator draws from a local generator only.
    memo = vars(self).get("_input_maps_memo")
    if memo is None:
        memo = self._input_maps_memo = TensorMemo()
    return memo.get_or_compute(
        input_batch,
        lambda: estimate_conditioning_smaps(
            input_batch,
            process=process,
            config=self.config,
            log_scaled=self._kspace_log_scaled_for_maps(),
        ),
        process,
        self.config,
    )


def _kspace_log_scaled_for_maps(self) -> bool:
    """Whether the batch k-space the maps are calibrated from is ``log1p``-compressed (#2488)."""
    from spectramr.infrastructure.training.utils.kspace_view import log_scaling_enabled

    return resolved_once(self, "log_scaled", log_scaling_enabled)


def _contrast_idx_from_batch(
    batch_data: Any, device: Any, flat_batch: int | None = None
) -> torch.Tensor | None:
    """Read ``contrast_idx`` off a batch of any shape, or ``None`` (#1931).

    **The one owner of this extraction** (non-negotiable 17). There were
    two, and both were wrong in the same way -- ``isinstance(batch_data,
    dict)``. What ``training_loop`` actually hands down is a
    :class:`~spectramr.data.batch_types.TrainingBatch`, a dataclass and not
    a mapping, so neither guard ever matched: every multi-contrast diffusion
    arm has been training UNCONDITIONED, generator included, with no error
    and no log line. ``read_batch_field`` is this seam's declared answer to
    exactly that pairing -- see its docstring, which names it as the single
    most repeated defect here.

    The ``Tensor``/``list``/``tuple`` ladder is kept rather than collapsed
    into a bare assignment. ``read_batch_field``'s trailing ``getattr`` leg
    serves shapes that are neither mapping nor batch, so a ``Mock`` batch
    resolves ``contrast_idx`` to a ``Mock``; the ladder is what leaves those
    as ``None`` instead of forwarding an attribute-generating stub into the
    generator.

    **Alignment is part of extraction, not a caller's concern.** A record
    carries ONE contrast id, but a 2D network is fed slices: validation
    flattens ``(B, C, H, W, D) -> (B*D, C, H, W)`` in ``pipelines/train.py``
    and the training prep does the same at the ``[5D->4D RESHAPE]`` site, so
    the tensor the generator sees is ``B*D`` rows against ``B`` ids. Every
    site that flattened used to re-expand it itself, and the one site that
    did not -- ``_build_generator_kwargs``, which the t=0 pre-DC probe calls
    -- reached ``complex_unet`` with 36 rows of ``t_emb`` against 2 of
    ``contrast_emb`` and died adding them. Two of three call sites having the
    expansion is exactly the shape non-negotiable 17 forbids, so it lives
    here now and the sites pass ``flat_batch``.

    ``repeat_interleave`` and not ``repeat``: the flatten is
    ``permute(0, 4, 1, 2, 3).reshape(b * d, ...)``, i.e. volume-major, so
    slice ``i`` of volume ``v`` lands at ``v * d + i`` and the ids must run
    ``[c0]*d + [c1]*d + ...``. ``repeat`` would interleave them and
    condition most slices on another volume's contrast -- silently, since
    the shapes would agree.

    Args:
        batch_data: The batch as the training loop delivered it -- a
            ``TrainingBatch``, a dict, or any object with attributes.
        device: Device to place the resolved index on, so the value is
            usable by both the generator and the critic without a second
            transfer.
        flat_batch: Rows the generator will actually see. ``None`` (the
            default) returns the ids as declared, which is what a caller
            that has not flattened wants.

    Returns:
        A long tensor of contrast ids, one per row the generator sees, or
        ``None`` when the batch genuinely carries none.

    Raises:
        ValueError: ``flat_batch`` is not a whole multiple of the declared
            id count, so no expansion maps ids onto rows. Refused rather
            than truncated or broadcast: both of those produce a batch that
            trains while conditioned on the wrong contrast.
    """
    c_idx = read_batch_field(batch_data, "contrast_idx")
    if isinstance(c_idx, torch.Tensor):
        resolved = c_idx.to(device)
    elif isinstance(c_idx, list | tuple):
        resolved = torch.tensor(c_idx, dtype=torch.long, device=device)
    else:
        return None

    if flat_batch is None or resolved.ndim != 1:
        return resolved
    declared = int(resolved.shape[0])
    if declared == 0 or flat_batch == declared:
        return resolved
    if flat_batch % declared:
        raise ValueError(
            f"contrast_idx carries {declared} id(s) but the generator will see "
            f"{flat_batch} row(s), which is not a whole multiple of it. The "
            "depth flatten maps d slices onto each record, so no expansion "
            "assigns one id per row here."
        )
    return resolved.repeat_interleave(flat_batch // declared, dim=0)


def _training_metric_smaps(self, batch: int) -> torch.Tensor | None:
    """Raw-basis coil maps for a whitened pair, as validation scores it; None keeps the default."""
    unwhitener = stashed_unwhitener(getattr(self, "_train_metric_unwhitener", None), self.config)
    if unwhitener is None:
        return None
    return maps_to_raw_basis(self._select_batch_compatible_smaps(batch), unwhitener)


def _written_support_of(target: Any) -> torch.Tensor | None:
    """``[B, 1, H, W]`` plane of the bins on a row and a column the target has energy in.

    A never-acquired phase-encode line is exactly zero in every channel, whichever
    plane axis it runs along, so this needs no declared line axis. ``None`` for a
    target that is not a ``[B, C, H, W]`` tensor. Device-side, with no host read.
    """
    if not torch.is_tensor(target) or target.dim() != 4:
        return None
    energy = target.detach().abs().sum(dim=1)
    rows = energy.sum(dim=-1) > 0
    cols = energy.sum(dim=-2) > 0
    plane = rows[:, :, None] & cols[:, None, :]
    # A sample with no energy at all says nothing about its lines; it keeps every bin.
    plane = plane | ~rows.any(dim=-1)[:, None, None]
    return plane[:, None].to(target.real.dtype)


def _acquired_plane_of(self, kspace: torch.Tensor) -> torch.Tensor | None:
    """The ``[B, 1, H, W]`` acquired-line plane of a plane-last batch, or None.

    Device-side only (no host read), so it is safe inside the training step.
    """
    from spectramr.models.diffusion.acquired_line_budget import lines_to_plane

    gen = getattr(self, "generator_model", None)
    gen = getattr(gen, "module", gen)
    process = getattr(gen, "kspace_process", None)
    if not hasattr(process, "acquired_lines") or kspace.dim() != 4:
        return None
    lines = process.acquired_lines(kspace)
    if not torch.is_tensor(lines):
        return None
    return lines_to_plane(lines, (kspace.shape[-2], kspace.shape[-1]), process.line_dim)
