"""``KSpaceColdDiffusionGenerator.__init__`` stage: output residual, reverse knobs, clip reference, determinism."""

import logging
from typing import Any

import torch

from spectramr.models.generators.kspace_cold_diffusion.constants import (
    OUTPUT_RESIDUAL_INPUT_KEY,
    OUTPUT_RESIDUAL_NONE_KEY,
)

logger = logging.getLogger(__name__)


def build_reverse_config(
    self,
    kspace_log_scaled,
    train_reverse_operators,
    VALID_REVERSE_MODES,  # noqa: N803
    kwargs,
    process_type,
):
    # The knob changes no parameter shape, so one marker per build, default included, says which
    # quantity the backbone learned; absence means a checkpoint saved before the marker.
    self.output_residual = str(kwargs.get("output_residual", "none"))
    self.register_buffer(
        OUTPUT_RESIDUAL_INPUT_KEY if self.output_residual == "input" else OUTPUT_RESIDUAL_NONE_KEY,
        torch.ones(1),
    )
    self._residual_owner_marked = kwargs.get("backbone_type") == "kspace_former"
    self.register_load_state_dict_pre_hook(self._refuse_other_output_residual)
    self._reverse_mode = str(kwargs.get("reverse_sampling_mode", "additive"))
    if self._reverse_mode not in VALID_REVERSE_MODES:
        raise ValueError(
            f"Unknown reverse_sampling_mode {self._reverse_mode!r}. "
            f"Valid: {sorted(VALID_REVERSE_MODES)}."
        )
    from spectramr.models.diffusion.kspace_process import reverse_mode_defect

    # The sampler is first built at the first validation, hours into a run.
    process_defect = reverse_mode_defect(self._reverse_mode, self.kspace_process)
    if process_defect is not None:
        raise ValueError(process_defect)
    from spectramr.models.diffusion.reverse_refine import validate_refine_alpha

    self._refine_alpha = validate_refine_alpha(
        self._reverse_mode, kwargs.get("reverse_refine_alpha")
    )
    from spectramr.models.diffusion.reverse_freeze import (
        require_reachable_freeze,
        validate_freeze_from_acceleration,
    )

    self._freeze_from_acceleration = validate_freeze_from_acceleration(
        self._reverse_mode, kwargs.get("reverse_freeze_from_acceleration")
    )
    if self._freeze_from_acceleration is not None:
        require_reachable_freeze(self._freeze_from_acceleration, self.kspace_process.max_accel)
    from spectramr.models.diffusion.reverse_integrity import validate_integrity_check

    self._integrity_check = validate_integrity_check(kwargs.get("reverse_integrity_check"))
    from spectramr.models.diffusion.reverse_physics import resolve_reverse_physics_kwargs

    self._reverse_physics = resolve_reverse_physics_kwargs(
        self._reverse_mode, str(self._dc_method), kwargs
    )
    self._noise_order_declared = "reverse_noise_order" in kwargs
    from spectramr.models.diffusion.kspace_process import DEFAULT_REVERSE_CLIP_RATIO

    self._reverse_clip_ratio = float(kwargs.get("reverse_clip_ratio", DEFAULT_REVERSE_CLIP_RATIO))
    if not (self._reverse_clip_ratio > 0):
        raise ValueError(f"reverse_clip_ratio must be > 0, got {self._reverse_clip_ratio!r}.")
    # Reference the magnitude ceiling to the whole tensor (legacy) or to each
    # coefficient's own radial band. ``max|measured|`` is the k-space DC peak,
    # ~37x the RMS coefficient here, so a global ratio near 1 bounds nothing
    # that matters (issue #536). Validated at BUILD, stamped via model_kwargs.
    from spectramr.models.diffusion.kspace_process import (
        DEFAULT_CLIP_REFERENCE,
        VALID_CLIP_REFERENCES,
    )

    self._clip_reference = str(kwargs.get("output_kspace_clip_reference", DEFAULT_CLIP_REFERENCE))
    if self._clip_reference not in VALID_CLIP_REFERENCES:
        raise ValueError(
            f"Unknown output_kspace_clip_reference {self._clip_reference!r}. "
            f"Valid: {sorted(VALID_CLIP_REFERENCES)}."
        )

    # Read by the forward process at build (above) and by the reverse loop through it;
    # the exclusivity with ``sampler_sigma`` is checked here so the build fails, not sample().
    self._forward_noise_sigma = (
        float(self.kspace_process.forward_noise_sigma) if process_type == "cartesian_mask" else 0.0
    )
    # C6 sampler-determinism knobs: ``sampler_sigma`` / ``sampler_seed`` /
    # ``selection_rule``. Read from model_kwargs here, validated at BUILD
    # through the SAME function both samplers use, and forwarded to the
    # ``cold_mri`` sampler in ``sample()``. Until 2026-09 the ``cold_mri``
    # wrapper declared none of them, so the three YAML keys were inert on
    # the training-validation path (issue #1286): ``sampler_sigma: 0.0`` in
    # a YAML was true by accident, and a non-zero value would have been
    # silently ignored.
    from spectramr.models.diffusion.kspace_process import (
        validate_sampler_determinism,
    )

    self._sampler_sigma = float(kwargs.get("sampler_sigma", 0.0))
    _sampler_seed = kwargs.get("sampler_seed")
    self._sampler_seed = None if _sampler_seed is None else int(_sampler_seed)
    self._selection_rule = str(kwargs.get("selection_rule", "fixed"))
    validate_sampler_determinism(self._sampler_sigma, self._selection_rule)
    from spectramr.models.diffusion.kspace_process import validate_forward_noise_exclusive

    validate_forward_noise_exclusive(self._forward_noise_sigma, self._sampler_sigma)

    # Set by :meth:`sample` from the per-call sampler before it is discarded.
    # ``None`` means no reverse sampling has run on this generator yet, or
    # the resolved sampler keeps no such record -- distinguishable from a
    # sampler that ran zero steps, which reports zeros.
    self._last_reverse_stats: dict[str, Any] | None = None

    # [SCALE CONTROL — Phase-1 divergence guard] Optional phase-preserving
    # bound on the model's OUTPUT k-space magnitude, ``ratio x max|measured|``
    # per sample, applied in ``forward`` whenever the measured k-space is
    # available (training). The pure-k-space ``complex_unet`` backbone has NO
    # inter-layer normalisation (spatial norm is inappropriate for frequency
    # bins), so nothing else caps output-scale drift over training — the
    # root of the experiment_11 measurement-independent collapse. ``None``
    # (default) leaves the cohort byte-identical. Validate at BUILD and stamp
    # the resolved value via ``model_kwargs`` (pitfall #15).
    _clip = kwargs.get("output_kspace_clip_ratio")
    if _clip is not None and not (float(_clip) > 0):
        raise ValueError(f"output_kspace_clip_ratio must be > 0 or null, got {_clip!r}.")
    self._output_kspace_clip_ratio = None if _clip is None else float(_clip)

    # The magnitude bound is a PHYSICAL ratio, so it cannot be applied
    # without knowing the domain of the k-space it bounds. Refuse loudly
    # rather than assume physical (CLAUDE.md #3): assuming wrong is the
    # 1.3-declared / 29.8x-realised failure of issue #1281. Only enforced
    # when the (opt-in) bound is actually on, so arms that leave it off are
    # unaffected and need no rebuild.
    self._kspace_log_scaled = kspace_log_scaled
    self._train_reverse_operators = bool(train_reverse_operators)
    if self._output_kspace_clip_ratio is not None and self._kspace_log_scaled is None:
        raise ValueError(
            "output_kspace_clip_ratio is set but kspace_log_scaled was never "
            "supplied, so the magnitude ceiling cannot be built in the right "
            "domain. ModelBuilder injects it from "
            "data.processing.enable_log_scaling; pass kspace_log_scaled "
            "explicitly when constructing this generator directly."
        )
    # One warning per instance, not per step: the batch-mismatch case is
    # structural (it holds for every step of a D>1 arm), so repeating it
    # 30,000 times would bury the log it is meant to make readable.
    self._warned_measurement_batch = False
