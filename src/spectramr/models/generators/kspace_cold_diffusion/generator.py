"""The k-space cold-diffusion generator class."""

import logging
from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.config.schemas.child_node import (
    ChildNode,
)
from spectramr.models.child_slots import ChildSlot
from spectramr.models.diffusion.forward_process_params import PROCESS_FORCED
from spectramr.models.generators.backbone_slot import BACKBONE_SLOT
from spectramr.models.generators.kspace_cold_diffusion import (
    capabilities,
    checkpoint_guards,
    forward_inputs,
    guards,
    probe,
    run_state,
    sampler_kwargs,
    sampling,
    telemetry,
)
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    _DEFAULT_PROCESS,
    _GEOMETRY_EXEMPT_BACKBONES,
    _IMAGE_DOMAIN_DC_BACKBONES,
    _INTERNAL_DC_BACKBONES,
)
from spectramr.models.generators.kspace_cold_diffusion.init_stages import (
    backbone as backbone_stage,
)
from spectramr.models.generators.kspace_cold_diffusion.init_stages import (
    contrast_dc as contrast_dc_stage,
)
from spectramr.models.generators.kspace_cold_diffusion.init_stages import (
    heads as heads_stage,
)
from spectramr.models.generators.kspace_cold_diffusion.init_stages import (
    plan as plan_stage,
)
from spectramr.models.generators.kspace_cold_diffusion.init_stages import (
    process as process_stage,
)
from spectramr.models.generators.kspace_cold_diffusion.init_stages import (
    reverse_config as reverse_config_stage,
)
from spectramr.models.generators.kspace_cold_diffusion.init_stages import (
    sampling_stamps as sampling_stamps_stage,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    model_kwarg_refusals,
)
from spectramr.models.generators.kspace_cold_diffusion_params import (
    KSpaceColdDiffusionParams,
)
from spectramr.models.interfaces.bottleneck import (
    BottleneckLayout,
    delegated_bottleneck,
)
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

logger = logging.getLogger(__name__)


@register_model(
    name="kspace_cold_diffusion",
    training_mode="diffusion",
    spatial_dims=(2,),
    input_domain="kspace",
    # Training-time forward returns k-space (the FourierBridgeNetwork's
    # final FFT step, line ~2145). The `generate()` sampler can return
    # image when called with output_domain="image", but train losses see
    # k-space.
    output_domain="kspace",
    accepts_complex=False,
    expects_real_imag_interleaved=True,
    requires_paired_data=True,
    # Pattern C contrast-id conditioning: forward() accepts ``contrast_idx``
    # and routes it through ``self.contrast_embedding`` → ``contrast_emb``
    # which is added to the time embedding. See call sites at lines
    # ~1562–1569 (combined_emb) and ~2159–2162 (filtered_kwargs). Declaring  # noqa: RUF003
    # the capability here lets the audit
    # (``multi_contrast_model_support``) confirm that ``contrast_idx`` is
    # actually consumed instead of silently dropped at the model boundary.
    supports_contrast_conditioning=True,
)
class KSpaceColdDiffusionGenerator(nn.Module, IGenerator):
    """K-Space Cold Diffusion Generator.

    [ARCHITECT UPDATED] Now uses FourierBridgeNetwork to solve Inductive Bias Mismatch
    and explicit SENSE-Manifold Projections to enforce optimal coil topology.
    """

    # The synthetic-forward probe sees output ≈ input on a random k-space
    # tensor because the cold-diffusion process is built around a
    # degradation chain that, at t=0 (the probe condition), maps to a
    # near-identity transform of the (already-degraded) input. This is
    # by design — the model relies on the strategy's `t > 0` noising
    # schedule to produce non-trivial output. Suppress the false-positive
    # identity-collapse warning.
    synthetic_forward_probe_skip = {"identity_collapse"}  # noqa: RUF012
    #: Parameter-free exactly when a classical solver sits in the backbone seat.
    parameter_free_via: ClassVar[str] = "_classical_solver"
    #: forward raises without timesteps; the forward probe feeds t=0 when no schedule is declared.
    requires_timesteps = True

    # Read by the t=0 pre-DC probe to decide whether to emit `val_t0_predc_*`.
    # A class attribute, not a trial call: that decision selects the emitted
    # metric key set, and `pipelines/train.py:_all_reduce_val_metrics` packs
    # `sorted(val_accum.keys())` into a tensor and all-reduces it POSITIONALLY,
    # so a key set that differs between ranks reduces mismatched-length tensors
    # -- a hang, or one metric's value landing under another's name. Never an
    # error. A property of the class is the same on every rank by construction.
    exposes_pre_dc = True

    # Unrolled backbones whose internal ``MaskedReplacementDataConsistency`` keys against the
    # (un-doubled) measured k-space at EVERY cascade and preserve channel count
    # end-to-end — they have NO final projection to ``out_channels`` (unlike
    # ``swin_diff_rec``, whose ``final_conv`` reduces to ``out_channels`` BEFORE
    # its single DC). For these, the backbone input width MUST equal the measured
    # k-space width (== ``in_channels``); the S-map channel-doubling done in
    # ``__init__`` is skipped for them, otherwise ``k_guessed`` mismatches
    # ``measured`` inside the DC ("tensor a (8) vs b (4)" crash at iter 1 of
    # experiment_11_kspace_cold_diffusion_varnet). S-map conditioning still
    # reaches them via the learned ``ChannelAdapter`` 1x1 projection in
    # ``FourierBridgeNetwork``, which fuses ``[noisy || smaps]`` down to
    # ``in_channels``. This is a STRICT SUBSET of the forward-pass
    # ``_no_concat_backbones`` set (which also contains ``complex_unet`` — that
    # one has no internal DC, so doubling is harmless and is left in place).
    #
    # SCOPE: this set answers the CHANNEL-WIDTH question only. It is NOT the
    # set of backbones that do DC internally -- ``swin_diff_rec*`` do too, and
    # are deliberately absent here for the width reason given above. The DOMAIN
    # question has its own set below (CLAUDE.md #17: one owner per invariant).
    # Keying a second invariant off this membership is exactly the bug that let
    # ``force_pure_kspace: true`` reach the swin backbones unchecked.
    #: The model_kwargs key that sizes the contrast embedding; the builder fills it from
    #: data.multi_contrast.n_contrasts and refuses a disagreeing copy.
    contrast_width_kwarg = "num_contrasts"

    #: The model_kwargs key that seeds the fixed-seed mask cascade; the builder fills it from
    #: ``run.seeds.mask`` / ``run.seed`` unless the arm pins ``undersampling.mask_seed``.
    mask_seed_kwarg = "seed"

    _INTERNAL_DC_BACKBONES: frozenset[str] = _INTERNAL_DC_BACKBONES

    #: Backbones built without the k-space geometry planes. The internal-DC
    #: unrolled networks iterate on their input as the reconstruction state and
    #: hold no input stem, so an appended plane would be iterated as k-space and
    #: compared against the measurement; conditioning them needs a path inside the
    #: unrolled block, which they do not have.
    _GEOMETRY_EXEMPT_BACKBONES: frozenset[str] = _GEOMETRY_EXEMPT_BACKBONES

    #: sigma for the noise-unit seat, set only by sample() for the length of its reverse loop.
    _current_noise_sigma: torch.Tensor | None = None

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
    _IMAGE_DOMAIN_DC_BACKBONES: frozenset[str] = _IMAGE_DOMAIN_DC_BACKBONES

    #: The flat keys this constructor reads through ``**kwargs``; any other flat key is refused.
    kwargs_params: ClassVar[type] = KSpaceColdDiffusionParams

    #: The constructor's refusals of resolved kwargs.
    model_kwarg_refusals = staticmethod(model_kwarg_refusals)

    #: The forward process is a child node; the generator forces the run's facts and the
    #: undersampling block onto it, so its params declare only the process's own knobs.
    child_slots: ClassVar[Mapping[str, ChildSlot]] = {
        "process": ChildSlot(registry="forward_process", forced=PROCESS_FORCED, swept=False),
        "backbone": BACKBONE_SLOT,
    }

    @property
    def consumes_measurement(self) -> bool:
        """Whether the backbone runs its own DC on ``kspace_measured``, so every call needs it."""
        return self.backbone_type in self._IMAGE_DOMAIN_DC_BACKBONES

    def bottleneck_module(self) -> nn.Module:
        """The backbone's declared bottleneck (``models.interfaces.bottleneck``)."""
        return delegated_bottleneck(self, self.backbone).bottleneck_module()

    def bottleneck_layout(self) -> BottleneckLayout:
        """The backbone's declared bottleneck layout."""
        return delegated_bottleneck(self, self.backbone).bottleneck_layout()

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        base_channels: int = 64,
        num_layers: int = 4,
        attention_type: str | None = None,
        num_timesteps: int | None = None,
        sampling_steps: int | None = None,
        time_embedding_dim: int = 256,
        time_embedding_type: str = "sinusoidal",
        training_mode: str | None = None,
        activation: str = "complex",
        use_complex_conv: bool | None = None,
        acceleration_config: dict | None = None,
        kspace_log_scaled: bool | None = None,
        device: "torch.device | str | None" = None,
        phase_encode_axis: int | None = None,
        train_reverse_operators: bool = False,
        process: ChildNode | Mapping[str, Any] = _DEFAULT_PROCESS,
        backbone: ChildNode | Mapping[str, Any] | None = None,
        **kwargs,
    ):
        """
        Args:
            num_timesteps (int | None): The diffusion horizon T; the builder
                injects training.diffusion.timesteps. Also accepted as ``timesteps``.
            sampling_steps (int | None): Reverse steps of :meth:`sample`; the builder
                injects training.diffusion.sampling_steps, and ``None`` takes
                ``resolve_sampling_steps``'s logged default (#566).
            use_complex_conv (bool | None): None = not declared; a declared value is
                forwarded to readers and checked against the backbone by
                :func:`backbone_kwargs_defects` (#1461).
            train_reverse_operators: run the ``cold_mri`` sampler's per-call operators
                (decay envelope, projection, fitted trust) in the training forward too.
                Injected by the builder from the arm's cohort, never declared in YAML.
            kspace_log_scaled: whether this arm's k-space is ``log1p``-compressed
                (``data.processing.enable_log_scaling``). DECLARED here, not
                defaulted, so ``ModelBuilder``'s signature contract injects the
                SSOT value the same way it injects ``acceleration_config``; no
                new YAML key is introduced. ``None`` means "never supplied": it
                is tolerated while the magnitude bound is off (the knob is
                opt-in) and RAISES at the point of use if the bound is on,
                because applying a physical ratio to compressed k-space without
                knowing which is what made a declared 1.3 realise 29.8x (#1281).
            device: the run's resolved compute device. DECLARED here, not
                defaulted, for the same reason as ``kspace_log_scaled`` above:
                ``resolve_generator_kwargs`` injects a contract-gated SSOT value
                only into constructors that name the parameter, and no other
                registered generator does. Forwarded to
                ``KSpaceUndersamplingProcess`` so its mask generator serves from
                a device-resident table; ``None`` leaves the historical CPU
                behaviour and its per-step host sync (#1508).
            phase_encode_axis: ``data.acquisition.phase_encode_axis``, injected
                by ``resolve_generator_kwargs``; ``mask_direction: phase``
                resolves through it and raises without it (#2160).
        """
        backbone_node = process_stage.validate_head(self, backbone, kwargs)
        super().__init__()
        num_layers, num_timesteps, process_type = process_stage.build_process(
            self,
            in_channels,
            out_channels,
            num_layers,
            num_timesteps,
            acceleration_config,
            kspace_log_scaled,
            device,
            phase_encode_axis,
            process,
            kwargs,
        )
        VALID_REVERSE_MODES = sampling_stamps_stage.build_sampling_stamps(  # noqa: N806
            self, num_timesteps, sampling_steps, kwargs
        )
        reverse_config_stage.build_reverse_config(
            self,
            kspace_log_scaled,
            train_reverse_operators,
            VALID_REVERSE_MODES,
            kwargs,
            process_type,
        )
        (
            attention_type,
            attn_enum,
            backbone_type,
            block_enum,
            features,
            force_pure_kspace,
            legacy_rep_fusion,
            norm_enum,
            plan,
        ) = plan_stage.build_plan(
            self,
            out_channels,
            base_channels,
            num_layers,
            attention_type,
            use_complex_conv,
            acceleration_config,
            kspace_log_scaled,
            phase_encode_axis,
            backbone_node,
            kwargs,
        )
        backbone_stage.build_network(
            self,
            in_channels,
            out_channels,
            num_layers,
            attention_type,
            time_embedding_dim,
            use_complex_conv,
            kspace_log_scaled,
            phase_encode_axis,
            attn_enum,
            backbone_node,
            backbone_type,
            block_enum,
            features,
            force_pure_kspace,
            kwargs,
            legacy_rep_fusion,
            norm_enum,
            plan,
        )
        backbone_owns_dc, inner = contrast_dc_stage.build_contrast_dc(
            self, out_channels, time_embedding_dim, backbone_type, kwargs
        )
        heads_stage.build_heads(self, backbone_owns_dc, inner, kwargs)

    def load_state_dict(self, state_dict: Any, strict: bool = True, assign: bool = False) -> Any:
        """Refuse, by name, a strict load of a checkpoint that predates the bridge attention.

        Since #3579 every attention arm builds ``backbone.phase_safe_attention``. A strict
        load of an older checkpoint would otherwise fail with a bare missing-keys list, and
        initialising the module in place would run an untrained module inside a trained arm.
        """
        bridge = getattr(self, "backbone", None)
        if (
            strict
            and getattr(bridge, "phase_safe_attention", None) is not None
            and not any(k.startswith("backbone.phase_safe_attention.") for k in state_dict)
        ):
            raise RuntimeError(
                "this checkpoint has no bridge PhaseSafe attention weights "
                "(backbone.phase_safe_attention.*), but attention_type="
                f"{bridge.phase_safe_attention_record['attention_type']!r} builds that module "
                "since PR #3579, which added it to every attention arm. The checkpoint "
                "predates it; retrain the arm."
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    supports_repetition_fusion = property(capabilities.supports_repetition_fusion)
    supports_5d_input = property(capabilities.supports_5d_input)
    set_kan_sample_collection = telemetry.set_kan_sample_collection
    update_kan_grids = telemetry.update_kan_grids
    get_kan_trust_map_telemetry = telemetry.get_kan_trust_map_telemetry
    get_kan_gate_telemetry = telemetry.get_kan_gate_telemetry
    get_differential_lr_param_groups = telemetry.get_differential_lr_param_groups
    get_attention_gamma_telemetry = telemetry.get_attention_gamma_telemetry
    get_parameter_norm_telemetry = telemetry.get_parameter_norm_telemetry
    set_grad_checkpointing = telemetry.set_grad_checkpointing
    classical_solver = property(capabilities.classical_solver)
    score_prior = property(capabilities.score_prior)
    solver_record = property(capabilities.solver_record)
    mechanism_record = property(capabilities.mechanism_record)
    set_current_smaps = run_state.set_current_smaps
    set_current_mask = run_state.set_current_mask
    mask_scope = run_state.mask_scope
    set_current_contrast_idx = run_state.set_current_contrast_idx
    set_current_reference = run_state.set_current_reference
    _gate_complex_unet_knobs = guards._gate_complex_unet_knobs
    _bind_attention_blocks_to_self = guards._bind_attention_blocks_to_self
    synthetic_forward_probe_kwargs = probe.synthetic_forward_probe_kwargs

    #: Phase-encode stride for the synthetic probe mask above. 4 keeps the mask
    #: sparse enough that data consistency is a genuine constraint rather than a
    #: full overwrite, while leaving enough sampled bins for the output
    #: magnitude bound to have a meaningful per-sample reference.
    _PROBE_MASK_STRIDE: int = 4

    _anchor_core = probe._anchor_core
    _anchor_kspace = probe._anchor_kspace
    _dc_noise_kwargs = probe._dc_noise_kwargs

    _assert_measurement_reaches_declared_mechanisms = (
        guards._assert_measurement_reaches_declared_mechanisms
    )

    forward = forward_inputs.forward
    generate = sampling.generate
    get_output_shape = sampling.get_output_shape
    get_parameter_count = sampling.get_parameter_count
    sample = sampling.sample
    _sampler_kwargs = sampler_kwargs._sampler_kwargs
    _network_units_sigma = probe._network_units_sigma
    _sample_anchor = probe._sample_anchor
    _geometry_planes = run_state._geometry_planes
    _geometry_like = staticmethod(run_state._geometry_like)
    _refuse_other_arch_version = checkpoint_guards._refuse_other_arch_version
    applied_record = checkpoint_guards.applied_record
    _refuse_other_output_residual = checkpoint_guards._refuse_other_output_residual
    provenance_record = checkpoint_guards.provenance_record
    network_kspace_units = property(checkpoint_guards.network_kspace_units)
    _refuse_other_network_units = checkpoint_guards._refuse_other_network_units
    _refuse_other_network_log_scale = checkpoint_guards._refuse_other_network_log_scale
    _refuse_mismatched_timestep_scale = checkpoint_guards._refuse_mismatched_timestep_scale
    last_reverse_stats = property(checkpoint_guards.last_reverse_stats)
    sampler_sigma = property(checkpoint_guards.sampler_sigma)
    inference_only_operators = checkpoint_guards.inference_only_operators
    sampler_seed = property(checkpoint_guards.sampler_seed)
    name = property(checkpoint_guards.name)
