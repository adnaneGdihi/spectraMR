"""Reverse-mode names, valid-value sets and key map of the reverse physics options."""

from typing import NamedTuple

#: Bansal's additive loop, the one reverse mode that applies no magnitude bound.
UNBOUNDED_REVERSE_MODE = "additive"

#: The freeze loop that hard-pins the measured lines whatever ``dc_method`` says.
HARD_PINNED_REVERSE_MODE = "replace_freeze"

#: The support-ordered commitment loop (Algorithm D).
SUPPORT_ORDERED_REVERSE_MODE = "support_ordered_dc"

#: The loops whose measured lines are rewritten each step, so ``reverse_dc`` changes the trajectory.
UNCONSTRAINABLE_REVERSE_MODES: frozenset[str] = frozenset(
    {"replace_freeze_dc", "replace_freeze_dc_t0"}
)

#: Reverse modes whose loops call the projection and decay-bound hooks.
HOOKED_REVERSE_MODES: frozenset[str] = frozenset(
    {
        "additive_normalized",
        "replace_freeze_dc",
        "replace_freeze_dc_t0",
        "reveal_refine_dc",
        "single_call_dc",
        SUPPORT_ORDERED_REVERSE_MODE,
    }
)


class EnvelopeShape(NamedTuple):
    """What one ``reverse_decay_envelope`` name fits."""

    #: One slope across the batch, else one per sample.
    pooled: bool
    #: The axis the fit bins over.
    axis: str
    #: Split the fitted energy between the readout sides as the measured lines do.
    directional: bool = False


#: ``line`` is the mask's own line axis, resolved per sampler from its process
#: (``reverse_decay_axis.LINE_DECAY_AXES``); it was a fixed ``row`` until #2160.
LINE_ENVELOPE_AXIS = "line"
DECAY_ENVELOPE_SHAPES: dict[str, EnvelopeShape] = {
    "per_sample": EnvelopeShape(False, LINE_ENVELOPE_AXIS),
    "batch_pooled": EnvelopeShape(True, LINE_ENVELOPE_AXIS),
    "per_sample_radial": EnvelopeShape(False, "radial"),
    "batch_pooled_radial": EnvelopeShape(True, "radial"),
    "per_sample_directional": EnvelopeShape(False, "radial", directional=True),
}

VALID_DECAY_ENVELOPES: frozenset[str] = frozenset({"off", *DECAY_ENVELOPE_SHAPES})
VALID_PROJECTIONS: frozenset[str] = frozenset({"none", "spirit", "joint_tv"})
VALID_DC_TRUST: frozenset[str] = frozenset({"measured", "fitted_decay"})
VALID_REVERSE_DC: frozenset[str] = frozenset({"per_step", "unconstrained"})
#: What the denoiser reads on the observed bins: the evolving state (the previous step's DC
#: output) or the raw measurement, which is what training always paired with that support.
VALID_OBSERVED_INPUT: frozenset[str] = frozenset({"state", "measurement"})
VALID_NOISE_ORDERS: frozenset[str] = frozenset({"before_bound", "after_bound"})

#: ``model_kwargs`` key of each field, for error messages and the audit's yaml_keys.
REVERSE_PHYSICS_KEYS: dict[str, str] = {
    "decay_envelope": "reverse_decay_envelope",
    "projection": "reverse_projection",
    "dc_trust": "reverse_dc_trust",
    "support_radius": "reverse_support_radius",
    "reverse_dc": "reverse_dc",
    "observed_input": "reverse_observed_input",
    "noise_order": "reverse_noise_order",
}
