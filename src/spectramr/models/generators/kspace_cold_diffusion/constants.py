"""Module-level constants of the k-space cold-diffusion generator."""

from spectramr.config.schemas.child_node import (
    ChildNode,
)
from spectramr.infrastructure.physics.data_consistency import (
    NoiseAdaptiveDataConsistency,
)
from spectramr.infrastructure.physics.whitened_guard_dc import WhitenedGuardDataConsistency
from spectramr.models.diffusion.forward_process_registry import DEFAULT_PROCESS_TYPE
from spectramr.models.generators.backbone_capabilities import (
    BACKBONE_CAPABILITIES,
)

#: The forward process an arm builds when it declares none.
_DEFAULT_PROCESS = ChildNode(type=DEFAULT_PROCESS_TYPE)

#: Backbones whose forward applies the contrast embedding and whose ignored ``num_contrasts`` is refused.
CONTRAST_CONDITIONED_CHAIN_BACKBONES: frozenset[str] = frozenset(
    n for n, c in BACKBONE_CAPABILITIES.items() if c.refuses_ignored_contrast and c.reads_contrast
)

DEFAULT_CONDITION_WITH_SMAPS = True

#: The radial-band-token knobs an arm may declare. ``radial_band_tokens_rungs`` is
#: deliberately absent: the generator derives it from the timestep count.
_RADIAL_BAND_TOKEN_KNOBS = frozenset(
    {"radial_band_tokens_bands", "radial_band_tokens_dim", "radial_band_tokens_max_log"}
)

#: Layers that read a per-sample noise level: the Wiener family and the whitened guard.
_NOISE_LEVEL_DC_LAYERS = (NoiseAdaptiveDataConsistency, WhitenedGuardDataConsistency)

# ``use_complex_conv`` realisation (#1461, #1359). Readers honour the flag (swin_diff_rec
# takes it as a parameter and has no real-valued path). ``unet`` honours it by building
# ComplexUNet in the bridge (no force_pure_kspace) or PureKSpaceUNet (force_pure_kspace,
# complex by construction). Complex-only backbones build complex blocks, and the rest
# absorb ``**kwargs``, so a declaration there is inert and raises.
_USE_COMPLEX_CONV_READERS = frozenset({"nafnet", "vision_mamba", "swin_diff_rec"})

_INERT_CONV_REASON = {
    "complex_unet": "it builds complex blocks unconditionally",
    "swin_diff_rec_kan": "it builds complex blocks unconditionally",
}

#: Every model carries the buffer ``timestep_embedding_scale_<scale>``, the default included.
_DEFAULT_T_SCALE = "unit_interval"

_T_SCALE_MARKER_PREFIX = "timestep_embedding_scale_"

#: State-dict marker ``network_kspace_units_<value>``, present for every value including none.
NETWORK_UNITS_MARKER_PREFIX = "network_kspace_units_"

#: Backbones whose private sinusoid takes the raw step and ignores ``timestep_embedding_scale``.
_RAW_STEP_BACKBONES = frozenset({"unet", "nafnet"})

#: Architecture version stamped into every state dict as a buffer. Version 2:
#: phase-preserving per-complex-channel timestep gain in the k-space blocks, a
#: conditioned bottleneck, contrast conditioning in the encoder, and the k-space
#: geometry planes on every backbone input.
KSPACE_GENERATOR_ARCH_VERSION = 2

KSPACE_GENERATOR_ARCH_VERSION_KEY = "kspace_generator_arch_version"

#: ``model_kwargs.output_residual``: what the bridge adds to the backbone's prediction.
#: ``input`` adds the measured coils the backbone was fed, so it predicts a correction.
VALID_OUTPUT_RESIDUALS: tuple[str, ...] = ("none", "input")

#: Buffer stamped into the state dict of an ``output_residual: input`` generator; one of the two
#: residual markers is on every build.
OUTPUT_RESIDUAL_INPUT_KEY = "output_residual_input"

#: Buffer stamped into a generator built with ``output_residual: none``.
OUTPUT_RESIDUAL_NONE_KEY = "output_residual_none"

#: ``model_kwargs.network_log_scale``: how the network's ``log1p`` seat scales the channels beside
#: the coils and the prediction. ``unmatched`` leaves the S-map spectra linear and the prediction at
#: the feature norm's unit scale. ``matched`` compresses the spectra too and multiplies the
#: prediction by the compressed coils' RMS, which ``kspace_feature_norm: rms`` divides out.
VALID_NETWORK_LOG_SCALES: tuple[str, ...] = ("unmatched", "matched")

#: Buffer stamped into a ``network_log_scale: matched`` generator; its absence means ``unmatched``.
NETWORK_LOG_SCALE_MATCHED_KEY = "network_log_scale_matched"

#: Backbones that add their own input to their output; a second residual would double it.
_OWN_INPUT_RESIDUAL_KNOB: dict[str, tuple[str, bool]] = {
    "nafnet": ("global_residual", False),
}

_INTERNAL_DC_BACKBONES: frozenset[str] = frozenset({"diff_varnet", "diff_varnet_kan"})

#: Backbones built without the k-space geometry planes. The internal-DC
#: unrolled networks iterate on their input as the reconstruction state and
#: hold no input stem, so an appended plane would be iterated as k-space and
#: compared against the measurement; conditioning them needs a path inside the
#: unrolled block, which they do not have.
_GEOMETRY_EXEMPT_BACKBONES: frozenset[str] = _INTERNAL_DC_BACKBONES

#: Backbones whose internal ``MaskedReplacementDataConsistency`` consumes an
#: IMAGE-domain tensor and FFTs it itself
#: (``physics/data_consistency_layer.py`` step 1). Membership is the DOMAIN
#: invariant and is a SUPERSET of :attr:`_INTERNAL_DC_BACKBONES`, which
#: answers the unrelated width question.
#:
#: ``swin_diff_rec`` / ``swin_diff_rec_kan`` sit here but not there, and the
#: difference is real rather than an oversight: their ``final_conv`` reduces
#: to ``out_channels`` before their single DC, so the S-map doubling is
#: harmless for WIDTH -- but neither file contains a single ``fft2c`` /
#: ``torch.fft`` call, so whatever domain the bridge hands them is the
#: domain their DC receives. ``swin_diff_rec``'s own comment states the
#: precondition: "DC requires: image, measured_kspace, mask". The guard that
#: reads this set is :func:`backbone_kwargs_defects`; it is also the set
#: behind :attr:`consumes_measurement`.
_IMAGE_DOMAIN_DC_BACKBONES: frozenset[str] = frozenset(
    {"diff_varnet", "diff_varnet_kan", "swin_diff_rec", "swin_diff_rec_kan"}
)
