"""``KSpaceColdDiffusionGenerator.__init__`` stages: kwargs head, timesteps, rep fusion, forward process, DC partition."""

import logging

from spectramr.config.schemas.child_node import (
    child_node,
)
from spectramr.infrastructure.physics.dc_plan import (
    dc_partition_defect,
    reverse_dc_method,
)
from spectramr.models.constants import DEFAULT_DIFFUSION_TIMESTEPS
from spectramr.models.construction.child_builder import build_child
from spectramr.models.generators.kspace_cold_diffusion_params import validate_generator_kwargs
from spectramr.models.generators.reference_conditioning import (
    resolve_reference_channels,
)

logger = logging.getLogger(__name__)


def validate_head(self, backbone, kwargs):
    validate_generator_kwargs(kwargs)
    backbone_node = (
        None if backbone is None else child_node(backbone, path="model.model_kwargs.backbone")
    )
    if backbone_node is not None:
        # The constructor's own flows name the backbone by ``backbone_type``.
        kwargs["backbone_type"] = backbone_node.type
    elif "backbone_type" in kwargs:
        raise ValueError(
            f"model_kwargs.backbone_type={kwargs['backbone_type']!r} is not read; the generator "
            "takes backbone: {type, params}."
        )
    return backbone_node


def build_process(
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
):

    # Alias num_res_blocks from config to num_layers
    if "num_res_blocks" in kwargs:
        num_layers = kwargs.pop("num_res_blocks")

    # ``model_kwargs.timesteps`` and ``num_timesteps`` name one horizon, the
    # mask ladder's length and the time embedding's divisor; two differing
    # values raise, with None (not 1000) as the "not given" marker.
    if "timesteps" in kwargs:
        _ts = int(kwargs.pop("timesteps"))
        if num_timesteps is not None and num_timesteps != _ts:
            raise ValueError(
                "KSpaceColdDiffusionGenerator received conflicting "
                f"num_timesteps={num_timesteps} and timesteps={_ts}; they "
                "are the same diffusion horizon / time-embedding max. Set "
                "exactly one (training.diffusion.timesteps owns it)."
            )
        num_timesteps = _ts
    if num_timesteps is None:
        # Only direct construction lands here: the builder injects
        # training.diffusion.timesteps on every configured path.
        num_timesteps = DEFAULT_DIFFUSION_TIMESTEPS

    self.in_channels = in_channels
    self.out_channels = out_channels
    self.num_timesteps = num_timesteps
    self.reference_channels = resolve_reference_channels(kwargs)

    # [PHYSICS INTEGRATION] Repetition (NEX) Fusion -- OPT-IN, not universal.
    #
    # Built ONLY when the arm explicitly declares ``num_repetitions``. This
    # used to be built unconditionally on every instance, which made both
    # capability probes unanswerable: ``hasattr(gen, "rep_fusion")`` was a
    # constant ``True``, so it reported "yes, I fuse repetitions" for arms
    # that never asked for it AND for arms whose data cannot supply the
    # declared count (#1173; CLAUDE.md pitfall #16 -- a probe that cannot
    # return False is a facade, not a check).
    #
    # The presence test is a REAL discriminator, not a tautology:
    # ``model.model_kwargs`` is an open ``dict[str, Any]``
    # (config/schemas/model.py:98), not a Pydantic model whose every
    # declared field is materialised on dump. A key is here only if the YAML
    # actually wrote it.
    #
    # The previous ``kwargs.get("num_repetitions", 4)`` also silently
    # substituted a default that NO M4Raw contrast can satisfy (real counts
    # are 3 for T1/T2 and 2 for FLAIR -- see
    # ``m4raw_dataset.M4RAW_REPETITIONS_BY_CONTRAST``), so an arm that never
    # mentioned repetitions still got a fusion layer sized for 4 of them.
    # Defaulting is exactly what non-negotiable 3 forbids here.
    # Import hoisted out of the conditional so the annotation below can name
    # the type unquoted; the module is imported here rather than at file
    # scope to keep the layers package off this module's import cycle.
    from spectramr.models.layers.complex_conv import ComplexRepetitionFusion

    self.rep_fusion: ComplexRepetitionFusion | None = None
    if "num_repetitions" in kwargs:
        num_physical_coils = kwargs.get("num_physical_coils", in_channels // 2)
        self.rep_fusion = ComplexRepetitionFusion(
            num_physical_coils=num_physical_coils,
            num_repetitions=kwargs["num_repetitions"],
        )

    # [PHYSICS ORCHESTRATION] Extract acceleration parameters
    # Priority: acceleration_config > individual kwargs > defaults.
    # Resolution lives in kspace_process so the CI ladder gate resolves the
    # SAME kwargs this constructor does (issue #550): the gate used to read
    # raw YAML with its own defaults, so it could certify a ladder the
    # runtime never built. ``acceleration_config`` may be a live
    # AccelerationConfigSchema, a model_dump() of one, or a raw dict.
    from spectramr.models.diffusion.kspace_process import (
        resolve_undersampling_kwargs,
    )

    accel_config = acceleration_config or kwargs.get("acceleration_config", {})
    process_kwargs = resolve_undersampling_kwargs(
        accel_config, kwargs, phase_encode_axis=phase_encode_axis
    )
    self.center_fraction = process_kwargs["center_fraction"]

    acceleration_params = kwargs.get("acceleration_params", {})
    if isinstance(acceleration_params, dict):
        keys_to_remove = [
            "max_acceleration",
            "center_fraction",
            "seed",
            "acceleration_type",
        ]
        acceleration_params = {
            k: v for k, v in acceleration_params.items() if k not in keys_to_remove
        }
    else:
        acceleration_params = {}

    # [PHYSICS ORCHESTRATION] The diffusion process handles restoration sampling
    # Consolidate on KSpaceUndersamplingProcess (explicit physics)
    from spectramr.models.diffusion.forward_process_registry import off_grid_forced_kwargs

    # ``device`` is the run's already-resolved compute device, injected by
    # ``resolve_generator_kwargs`` step 3d because this constructor names it
    # explicitly. It is forwarded ONLY to the undersampling process, whose
    # mask generator needs a non-CPU device to serve masks from its
    # device-resident table instead of a per-step host sync (#1508). The
    # module's own parameters are placed by ``GeneratorBuilder.build``'s
    # ``.to(device)``, which is a separate concern and unchanged.
    # The acquisition model is the arm's choice, not this class's: a radial
    # arm degrades by dropping spokes off the grid, a Cartesian one by
    # dropping bins on it. Resolved through the registry so an unknown name
    # raises at build rather than silently acquiring Cartesian (pitfall 9).
    process_type = child_node(process, path="model.model_kwargs.process").type
    self.kspace_process = build_child(
        type(self),
        "process",
        process,
        forced={
            "num_timesteps": num_timesteps,
            "device": device,
            **process_kwargs,
            **off_grid_forced_kwargs(
                process_type, kwargs, kspace_log_scaled=bool(kspace_log_scaled)
            ),
        },
    )
    self.kspace_process_type = process_type
    # Store DC method + sampler name for sample() use. Per
    # TODO/audit/11_diffusion_samplers_vae.md F1, ``_sampler_name``
    # was previously read but never written, so the YAML knob
    # ``training.diffusion.sampler`` (or ``inference_sampler``) had
    # no effect — every run silently used ``cold_mri``. Reading it
    # from kwargs here lets the ModelBuilder propagate the YAML
    # choice. Validation against ``SamplerRegistry.list_available()``
    # happens at sample-call time via ``get_sampler``.
    # One spelling of "no DC" reaches the sampler, whose validator owns where it is legal.
    self._dc_method = reverse_dc_method(kwargs)
    # Checked on the reverse loop's method too: use_dc: false keeps it, and a grid
    # pin on interpolated bins trains with no real consistency (pitfall 9).
    self._process_off_grid = bool(getattr(self.kspace_process, "degrades_off_grid", False))
    partition_defect = dc_partition_defect(self._dc_method, off_grid=self._process_off_grid)
    if partition_defect is not None:
        raise ValueError(f"process.type={process_type!r}: {partition_defect}")
    return num_layers, num_timesteps, process_type
