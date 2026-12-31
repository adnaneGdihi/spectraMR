"""Validation key names and the sampler/timestep option sets of the diffusion strategy."""

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.core.metrics.acquired_bin_error import ACQUIRED_NAME, UNACQUIRED_NAME
from spectramr.core.metrics.guide_gain import GUIDE_GAIN_METRICS
from spectramr.core.metrics.heldout_ring_judge import HELDOUT_RING_METRICS
from spectramr.core.metrics.heldout_sampler_judge import SAMPLER_JUDGE_METRICS
from spectramr.core.metrics.heldout_selector import COMPOSITES as HELDOUT_COMPOSITES
from spectramr.core.metrics.input_noise_gain import INPUT_NOISE_GAIN_METRICS
from spectramr.core.metrics.null_band_frequency_split import BANDS as NULL_BANDS
from spectramr.core.metrics.ring_power_metrics import RING_METRICS
from spectramr.core.metrics.unobservable_error_metrics import UNOBSERVABLE_METRICS

# Posterior / reconstruction samplers consumed via ``generator.sample(measurement,
# mask)`` during validation (XC.1). Only samplers exposing the World-A
# ``get_sampler(name, model=..., ...)`` + ``sample(measurement, mask)`` convention
# belong here. ``dds`` (DDSReconSampler) is the first; adding another requires a
# call-compatible adapter (mirroring DDSReconSampler) AND an entry here, else the
# generic ``generate``/single-step path is used. Guarded by
# ``check_dds_requires_score_model`` (paradigm) at config time.
_POSTERIOR_RECON_SAMPLERS = frozenset({"dds", "dynamic_dps"})


_VALID_SAMPLING_STRATEGIES: tuple[str, ...] = (
    "uniform",
    "importance",
    "balanced_high_t",
)


# Uniform-floor mixing weight for the ``balanced_high_t`` timestep sampler.
# P(t) = (1 - eps) * (t / sum(t)) + eps * (1 / N): the high-t emphasis keeps
# (1-eps) of the mass while every timestep is guaranteed at least eps/N. This
# stops a pure P(t) ∝ t emphasis from starving the low-t / low-R
# band that validation reverse-samples for R2x (experiment_11 accel-inversion).
# A documented constant, not a per-arm knob: the sampler NAME is the wired,
# schema-validated knob. Promote to a config field only if a sweep needs it.
_BALANCED_HIGH_T_UNIFORM_FLOOR: float = 0.3


# Parameter names, in precedence order, under which the resolved
# ``validation.sampler_steps`` is forwarded to a generator's ``sample()``.
# Samplers spell the step count differently, so the forwarding site probes the
# signature. A named constant (not an inline literal) so the paired test can
# bind to the same tuple: renaming a sampler's parameter without updating this
# list re-creates the silent no-op it exists to prevent (pitfall #15).
_SAMPLER_STEP_PARAM_NAMES: tuple[str, ...] = (
    "num_inference_steps",
    "num_steps",
    "sampling_steps",
    "n_steps",
    "steps",
)


def cold_model_input_key(tensors: Mapping[str, Any]) -> str:
    """Which key in a cold-diffusion snapshot holds the tensor the model is fed.

    ``model_input`` is present exactly when sensitivity maps were concatenated
    onto the degraded k-space, which is the default for ``kspace_cold_diffusion``;
    without conditioning the backbone receives ``noisy_kspace`` itself.

    A function rather than the expression written out at each emitter: the two
    sites that answer this question -- the declaring path in
    ``_prepare_diffusion_inputs`` and the direct ``diffusion_step`` emitter --
    must agree, and #1298 is what a divergence between a snapshot and its own
    label costs. One of them getting a later fix the other missed is the exact
    shape of #697.
    """
    return "model_input" if "model_input" in tensors else "noisy_kspace"


def rendered_validation_input(
    zf_measurement: torch.Tensor | None,
    input_batch: torch.Tensor,
    *,
    is_cold_diffusion: bool,
) -> torch.Tensor | None:
    """The input rendered beside a validation prediction: what the model was handed.

    A cold-diffusion rung renders its stashed measurement. With none stashed it
    renders nothing, because ``input_batch`` is the fully sampled image at every
    rung. Other strategies feed ``input_batch`` to the model and render it.
    Module-level for the reason given on the metric-merge helper above.
    """
    if zf_measurement is not None:
        return zf_measurement
    return None if is_cold_diffusion else input_batch


def validation_loss_key(loss_name: str) -> str:
    """Column for one loss term's validation value.

    Loss terms live under ``val_loss_*`` so they can never share a column with a
    metric of the same name: ``hfen`` is both, and the metric overwrote the loss
    under ``val_hfen`` while ``val_loss`` carried the other value (#2119).
    """
    return f"val_loss_{loss_name}"


#: Metrics whose cascade mean is also stamped as model / zero-filled per rung.
_ZF_NORMALISED_BAND_METRICS: tuple[str, ...] = (
    "unacquired_bin_nrmse",
    "null_band_nrmse_outer",
    "ring_nrmse_mid1",
    "ring_nrmse_mid2",
)


#: Module level so ``capabilities`` (declared at the top of the class body) can
#: derive the measured-map key family from it; the class re-exports it as
#: ``_MEASUREMENT_AWARE_METRICS``, whose comment documents the contract.
_MEASUREMENT_AWARE_METRIC_NAMES: tuple[str, ...] = (
    "nse_hall",
    "ndcr",
    "eta_null",
    "fabrication_excess",
    "null_band_energy_deficit",
    # The unmeasured band split into equal-count frequency thirds (inner/middle/outer).
    *(name for name, _ in NULL_BANDS),
    # Radial power rings of the per-coil k-space (see ``_K_SPACE_METRICS``).
    *RING_METRICS,
    # Acquired vs unacquired bins of the per-coil k-space itself (not images):
    # see ``_K_SPACE_METRICS``.
    ACQUIRED_NAME,
    UNACQUIRED_NAME,
    # Judged on the per-coil k-space against repetitions the model never read
    # (``data.emit_heldout_repetitions``).
    *HELDOUT_RING_METRICS,
    *HELDOUT_COMPOSITES,
    # A residual sampler's members against the same repetitions; until the residual seam
    # hands over members/mu/residual_free, a declared name raises at the first pass.
    *SAMPLER_JUDGE_METRICS,
    # The model's gain on the input's own noise, from a second forward on heldout_a.
    *INPUT_NOISE_GAIN_METRICS,
    # The guide contrast's increment, from a placebo-guide forward.
    *GUIDE_GAIN_METRICS,
    # Wiener share of the error the acquisition cannot correct; reads noise_cov.
    *UNOBSERVABLE_METRICS,
)
