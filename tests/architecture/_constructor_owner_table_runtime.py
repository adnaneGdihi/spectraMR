"""Per-call and per-process rules for the constructor-owner gate (``test_constructor_owners.py``).

Components a run builds at one site but that are cheap enough, or bound tightly
enough to one call, to be rebuilt on purpose: the audit twin of the k-space forward
process, the mask generator, the reverse samplers, the DeepSpeed engine, the
training patch queue and the EMA shadow copy. Each extra site states why it builds
a different object; a new site fails the gate. The run-scoped rules are in
``_constructor_owner_table_run.py``.
"""

from __future__ import annotations

from ._constructor_owners import Rule

_S = "spectramr."
_P = "src/spectramr/"
_OWNER = "owner"
_V = _P + "infrastructure/validation/"
_W = _V + "witness/checks/"
_TWIN = (
    "audit twin read by a load-time check, in `audit` and inside the training process; "
    "passes the run's settings when the surface holds them"
)
_HEALTH = (
    "audit twin read by validate_config_health (pipelines/train.py, before bootstrap); "
    "built from the run's settings"
)
_PER_CALL = "one sampler per {} call: it binds that call's model, steps and schedule, and holds no state past it"

RUNTIME_RULES: tuple[Rule, ...] = (
    Rule(
        key="audit_twin_process",
        target=(
            _S + "infrastructure.validation.witness.checks.schedule_certification_common",
            "build_process_from_config",
        ),
        owners=(
            (_W + "schedule_nesting_checks.py", "schedule_nesting_leakfree", _TWIN),
            (_W + "schedule_nesting_checks.py", "schedule_no_inert_steps", _TWIN),
            (_W + "schedule_allocation_checks.py", "schedule_line_allocation", _TWIN),
            (_W + "acs_scale_band_checks.py", "acs_scale_band_acquired", _TWIN),
            (_W + "calibration_core_checks.py", "read_guaranteed_core", _TWIN),
            (_W + "heldout_selector_checks.py", "closed_rings", _TWIN),
            (_V + "config_health/masks.py", "MaskHealthChecks.check_mask_acquirable", _HEALTH),
            (
                _V + "config_health/masks.py",
                "MaskHealthChecks.check_mask_direction_is_read",
                _HEALTH + ", minus mask_direction on purpose (the verdict must not depend on it)",
            ),
            (
                _V + "reverse_override.py",
                "reverse_process_defect",
                _HEALTH + ", and by --reverse-mode before the checkpoint loads",
            ),
        ),
    ),
    Rule(
        key="kspace_mask_generator",
        target=(_S + "infrastructure.training.utils.kspace_masks", "KSpaceMaskGenerator"),
        owners=(
            (
                _P + "infrastructure/training/utils/kspace_masks.py",
                "create_kspace_mask_generator",
                _OWNER,
            ),
            (
                _P + "infrastructure/training/strategies/graph_cold_diffusion_strategy.py",
                "GraphColdDiffusionStrategy._build_mask_generator",
                "the graph cold-diffusion strategy's one generator, built once in its __init__",
            ),
        ),
    ),
    Rule(
        key="reverse_sampler",
        target=(_S + "models.diffusion.samplers.registry", "get_sampler"),
        owners=(
            (
                _P + "models/generators/kspace_cold_diffusion/sampling_loop.py",
                "reverse_loop",
                _PER_CALL.format("sample()"),
            ),
            (
                _P + "models/generators/score_based_diffusion_generator.py",
                "ScoreBasedDiffusionGenerator.sample",
                _PER_CALL.format("sample()"),
            ),
            (
                _P + "models/diffusion/vmf_diffusion.py",
                "VMFDiffusion.sample",
                _PER_CALL.format("sample()"),
            ),
            (
                _P + "infrastructure/training/strategies/score_sde_engine.py",
                "ScoreSDEEngine.predict",
                _PER_CALL.format("predict()"),
            ),
            (
                _P + "models/generators/score_mri_backbone.py",
                "ScoreMRIBackbone.forward",
                _PER_CALL.format("forward()") + "; the backbone's forward is a posterior sample",
            ),
            (
                _P + "models/diffusion/reverse_training.py",
                "_training_host",
                "the training twin of the validation sampler, built once per generator and reused",
            ),
        ),
    ),
    Rule(
        key="sampler_registry_get",
        target=(_S + "models.diffusion.samplers.registry", "SamplerRegistry"),
        calls=("get",),
        owners=(
            (_P + "models/diffusion/samplers/registry.py", "get_sampler", _OWNER),
            (
                _P + "infrastructure/training/strategies/score_field_tomography_strategy.py",
                "ScoreFieldTomographyStrategy._build_validation_sampler",
                "the validation sampler, built on first use and cached on the strategy",
            ),
        ),
    ),
    Rule(
        # Built by name (``get_sampler("cold_mri", ...)``); a direct call bypasses the registry.
        key="cold_mri_sampler",
        target=(_S + "models.diffusion.cold_mri_sampler", "ColdMRISampler"),
        route="models/diffusion/samplers/registry.py::get_sampler",
    ),
    Rule(
        key="cold_mri_reverse_process",
        target=(_S + "models.diffusion.kspace_process.sampler", "PhysicsInformedColdDiffusion"),
        owners=((_P + "models/diffusion/cold_mri_sampler.py", "ColdMRISampler.__init__", _OWNER),),
    ),
    Rule(
        key="deepspeed_engine",
        target=(
            _S + "infrastructure.distributed.deepspeed_backend.runtime",
            "initialize_deepspeed_engine",
        ),
        owners=(
            (_P + "infrastructure/distributed/strategies.py", "DeepSpeedStrategy.adopt", _OWNER),
        ),
    ),
    Rule(
        key="plane_patch_queue",
        target=(_S + "data.plane.queue", "Queue"),
        owners=((_P + "data/plane/director_build.py", "_queue", _OWNER),),
    ),
    Rule(
        key="plane_spec",
        target=(_S + "data.plane_spec.spec", "build_plane_spec"),
        owners=((_P + "data/plane/director_build.py", "validated_plane_spec", _OWNER),),
    ),
    Rule(
        # A second deep copy here is a second shadow model; ModelEma itself is the
        # ``model_ema`` rule (owner ``ModelBuilder.build_ema``).
        key="ema_shadow_copy",
        target=("copy", "deepcopy"),
        scope=_P + "infrastructure/optimization/",
        owners=(
            (_P + "infrastructure/optimization/ema.py", "ModelEma.__init__", _OWNER),
            (
                _P + "infrastructure/optimization/weight_averaging.py",
                "WeightAverager.__init__",
                "the running average of a checkpoint operation's states, not an EMA shadow",
            ),
            (
                _P + "infrastructure/optimization/mode_connectivity.py",
                "linear_mode_barrier",
                "a scratch model that loads interpolated states for the barrier; never trained",
            ),
        ),
    ),
)
