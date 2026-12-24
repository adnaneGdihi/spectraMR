"""Single source of truth for ``config -> generator __init__ kwargs``.

Every path that constructs a generator resolves its kwargs **here**: the
training builder (``ModelBuilder.build_generator``), the leaf builder
(``GeneratorBuilder.build``) and the audit probe
(``infrastructure.validation.forward_probe``). Before this module the
resolution existed as two independent copies in two files -- the top-level
SSOT injections in ``model_builder.py`` and the opportunistic
``ModelConfigSchema`` sweep in ``leaf/model_builders.py`` -- and the probe had
a hand-rolled third. That is why ``audit --probe`` could validate a
differently-constructed model than training built, and an arm could pass the
probe and still diverge in training.

The guarantee is structural, not conventional: ``build_generator`` and
``GeneratorBuilder.build`` retain **no** resolution logic of their own, so a
future edit cannot reintroduce a second answer without deleting a call site.

Resolution is **two halves**, kept apart because their callers differ:

``resolve_generator_kwargs`` (owned by ``ModelBuilder``)
    1. ``config.model.model_kwargs`` -- what the arm wrote, less the keys moved to
       another block (``MODEL_KWARG_RELOCATIONS``), which the build refuses.
    3. Contract-gated SSOT injections (acceleration, log-scaling, DC, device).
    4. The same steps for each child node the generator declares (``child_slots``).

``apply_model_field_sweep`` (owned by ``GeneratorBuilder``)
    4. ``in_channels``/``out_channels`` stripped -- the factory passes those.
    5. ``declared_keys`` snapshot for the landed-nowhere check (#560, #878).
    6. Opportunistic top-level ``model.*`` sweep.

They are not fused into one function because ``GeneratorBuilder`` has two
further callers -- ``pipeline_strategy._create_stage_model`` and
``diffusion``'s prior-model load -- that build a **different** ``model_type``
(``stage_cfg.model_type`` / ``prior_config.source``) and deliberately do not
inherit ``config.model.model_kwargs``. Fusing would silently change what those
two build. Callers wanting the whole training pipeline in one call --
the audit probe -- use :func:`resolve_full_generator_kwargs`, which composes
the halves in the same order ``ModelBuilder`` -> ``GeneratorBuilder`` does.
"""

from __future__ import annotations

import logging
from typing import Any

from spectramr.config.schemas.child_node import backbone_scope
from spectramr.infrastructure.builders.child_kwargs import resolve_child_nodes

# Constructor-contract resolution and the post-construction checkpoint wrapper
# live in sibling modules (300-LOC ceiling, NN20). Re-exported here under their
# historical names so each keeps exactly one owner (NN17) while the external
# importers -- forward_probe.py, model_builder.py and three test modules --
# resolve them through this module unchanged.
from spectramr.infrastructure.builders.generator_contract import (
    accepts as _accepts,
)
from spectramr.infrastructure.builders.generator_contract import (
    resolve_contract as resolve_contract,
)
from spectramr.infrastructure.builders.generator_kwargs_diffusion import inject_diffusion_kwargs
from spectramr.infrastructure.builders.generator_kwargs_geometry import (
    inject_field_geometry,
    inject_scan_values,
)
from spectramr.infrastructure.builders.generator_kwargs_seed import inject_mask_seed
from spectramr.infrastructure.builders.generator_kwargs_sweep import (
    ResolvedGeneratorKwargs,
    apply_model_field_sweep,
)
from spectramr.infrastructure.builders.gradient_checkpointing import (
    apply_gradient_checkpointing as apply_gradient_checkpointing,
)
from spectramr.infrastructure.builders.model_kwarg_relocations import moved_model_kwargs
from spectramr.infrastructure.builders.warm_start import inject_warm_start
from spectramr.infrastructure.physics.dc_settings import ssot_pairs

logger = logging.getLogger(__name__)


def resolve_generator_kwargs(
    config: Any,
    *,
    model_cls: type | None = None,
    model_type: str | None = None,
    device: Any = None,
    ssot_owners: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve the full generator constructor kwargs from ``config``.

    Args:
        config: A ``TrainingSettings``, or any object exposing ``model``. Only
            ``config.model.model_kwargs`` is required; every other block is
            probed with ``hasattr``/``getattr``, so a partial stand-in resolves
            the subset it actually carries.
        model_cls: The generator class when already resolved. Preferred: a
            caller holding a class the registry does not know still gets a real
            contract.
        model_type: The type actually being built. Defaults to
            ``config.model.model_type``, but ``pipeline_strategy`` and
            ``diffusion`` build ``stage_cfg.model_type`` /
            ``prior_config.source``, and the contract must describe the class
            being constructed, not the arm's headline model.
        device: The run's already-resolved compute device
            (``ModelBuilder._device``, or the probe's own). Injected by step 3d
            into constructors that name ``device`` explicitly. ``None`` skips
            the injection entirely -- this function never resolves a device of
            its own (non-negotiable 9b).
        ssot_owners: Filled, when given, with ``{kwarg: block}`` for every kwarg
            whose value a config block set here (``model_kwarg_claims`` reads it).

    Returns:
        The constructor kwargs from steps 1-3.

    Raises:
        ValueError: If ``model_kwargs`` contradicts an SSOT block it is not refused
            for -- a declared ``kspace_log_scaled`` disagreeing with
            :attr:`KSpaceNormalizationSpec.log_compressed`, or an axis or device
            disagreeing with the run's. A copy of an owned value is refused before
            this runs (``misplaced_model_kwargs``), so here the owner overwrites it.
    """
    model_cfg = config.model
    kwargs: dict[str, Any] = dict(model_cfg.model_kwargs or {})
    owners: dict[str, str] = {} if ssot_owners is None else ssot_owners
    if model_type is None:
        model_type = getattr(model_cfg, "model_type", None)

    # 1-bis. A generator that retired a model_kwargs spelling folds it here, and only here.
    fold = getattr(model_cls, "fold_legacy_model_kwargs", None)
    if callable(fold):
        kwargs = fold(kwargs)

    # 1-ter. A key moved to its own block never reaches the constructor; its home owns it.
    moved = moved_model_kwargs(str(model_type), kwargs, backbone_scope(kwargs))
    for key in moved:
        del kwargs[key]
        owners[key] = moved[key]

    contract = resolve_contract(model_cls=model_cls, model_type=model_type)

    # 2-bis. model.warm_start is ModelBuilder's; a constructor receives
    #     vae_checkpoint_path / freeze_vae only when it names them.
    inject_warm_start(kwargs, model_cfg, contract.accepted, owners)

    # 3a. Global acceleration config, only if the constructor accepts it.
    if hasattr(config, "undersampling") and "acceleration_config" in contract.accepted:
        kwargs["acceleration_config"] = config.undersampling
        # The phase-encode axis the undersampling block's ``mask_direction``
        # resolves through lives in ``data.acquisition`` (#2160); it reaches
        # ``resolve_undersampling_kwargs`` beside the block, never inside it.
        # Gated on EXPLICIT naming, as for ``device`` (3d): a key absorbed by
        # ``**kwargs`` is recorded as unconsumed and can reach a strict sub-config.
        acquisition = getattr(getattr(config, "data", None), "acquisition", None)
        if acquisition is not None and "phase_encode_axis" in contract.accepted:
            declared_axis = kwargs.get("phase_encode_axis")
            if declared_axis is not None and declared_axis != acquisition.phase_encode_axis:
                raise ValueError(
                    f"model_kwargs.phase_encode_axis={declared_axis!r} disagrees with "
                    f"data.acquisition.phase_encode_axis={acquisition.phase_encode_axis!r}; "
                    "the data block is the single source of truth."
                )
            kwargs["phase_encode_axis"] = acquisition.phase_encode_axis
            owners["phase_encode_axis"] = "data.acquisition.phase_encode_axis"

    inject_diffusion_kwargs(config, kwargs, contract, owners)
    inject_mask_seed(config, kwargs, model_cls, owners)
    inject_field_geometry(config, kwargs, contract, owners)
    inject_scan_values(config, kwargs, contract, owners)

    # 3b. Whether the data path log1p-compresses k-space. The cold-diffusion
    #     magnitude ceilings enforce a PHYSICAL ratio, so they must know what
    #     they bound (#1281); KSpaceNormalizationSpec owns the answer (#2353).
    if "kspace_log_scaled" in contract.accepted:
        data = getattr(config, "data", None)
        if getattr(data, "processing", None) is None:
            # No data.processing block: leave the kwarg unset. The generator
            # then raises at the point of use if (and only if) a magnitude
            # bound is actually enabled -- never a silent default.
            logger.debug(
                "No data.processing block for %s; kspace_log_scaled left unset.",
                model_type,
            )
        else:
            from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec

            ssot = KSpaceNormalizationSpec.from_data_config(data).log_compressed
            declared = kwargs.get("kspace_log_scaled")
            if declared is not None and bool(declared) != ssot:
                raise ValueError(
                    "kspace_log_scaled is declared in model_kwargs as "
                    f"{bool(declared)} but the data path compresses k-space: "
                    f"{ssot} (data.processing.enable_kspace_normalization and "
                    "enable_log_scaling). These describe the same fact; remove "
                    "the model_kwargs copy and let the data block be the single "
                    "source of truth."
                )
            kwargs["kspace_log_scaled"] = ssot
            owners["kspace_log_scaled"] = "data.processing"

    # 3a''. The k-space filling cohort trains under its sampler's per-call operators (cohort rule
    #       2026-11-22, train equals sample); the cohort, not the YAML, decides it.
    if "train_reverse_operators" in contract.accepted:
        if "train_reverse_operators" in kwargs:
            raise ValueError(
                "model_kwargs.train_reverse_operators is framework-owned: the builder sets it "
                "from the arm's cohort (is_kspace_filling_cohort). Remove it from the YAML."
            )
        from spectramr.infrastructure.validation.cohort_scope import is_kspace_filling_cohort

        kwargs["train_reverse_operators"] = is_kspace_filling_cohort(config)
        owners["train_reverse_operators"] = "cohort_scope"

    # 3b'. data.multi_contrast.n_contrasts sizes the contrast embedding: one owner.
    #      Only a model naming its width kwarg (``contrast_width_kwarg``) is reconciled;
    #      other contrast-conditioned models size their tables under their own names.
    multi_contrast = getattr(getattr(config, "data", None), "multi_contrast", None)
    width_kwarg = getattr(model_cls, "contrast_width_kwarg", None)
    if width_kwarg and multi_contrast is not None and bool(getattr(multi_contrast, "enabled", False)):
        kwargs[width_kwarg] = int(multi_contrast.n_contrasts)
        owners[width_kwarg] = "data.multi_contrast.n_contrasts"

    # 3c. physics.data_consistency is the SSOT for DC behaviour
    #     (TODO/backlog_unify_dc_config.md).
    #
    #     WHICH keys this block owns lives in ``dc_settings.DC_SSOT_KEYS``, not
    #     inline here: the audit needs the same mapping to decide whether a
    #     declared knob can matter, and two copies of it diverge as a wrong
    #     number rather than an error (non-negotiable 17). The noise-simulation
    #     keys joined that tuple in #1525 -- they were validated, documented
    #     schema fields that this loop never forwarded, so every DC layer used
    #     its own hard-coded 0.01/0.005 and no config could reach them.
    physics = getattr(config, "physics", None)
    dc = getattr(physics, "data_consistency", None) if physics else None
    if dc:
        for name, ssot_value in ssot_pairs(dc):
            if not _accepts(contract, name):
                continue
            kwargs[name] = ssot_value
            owners[name] = "physics.data_consistency"
        # A network whose strategy owns the switch keeps its default mode when the block is off.
        if "dc_mode" in contract.accepted and dc.enabled:
            kwargs["dc_mode"] = dc.method
            owners["dc_mode"] = "physics.data_consistency"

    # 3d. The run's compute device. A generator whose *internals* build
    #     device-resident state cannot discover the device from its own
    #     parameters at construction time, and sniffing it from a tensor at call
    #     time is what non-negotiable 9b forbids -- so it is inherited from the
    #     configuration here, alongside the other SSOT injections.
    #
    #     Gated on EXPLICIT acceptance (``in contract.accepted``), not the
    #     tolerant :func:`_accepts` used by 3c. Almost every generator declares
    #     ``**kwargs``, so the tolerant test would inject ``device`` into all 586
    #     registered generators -- and several forward ``**kwargs`` into strict
    #     sub-configs that raise on an unexpected key, which is the exact failure
    #     ``SKIP_MODEL_FIELDS`` above was written to stop. Measured on this tree:
    #     ``device`` is explicitly named by 1 registered generator
    #     (``kspace_cold_diffusion``), so the blast radius is that one class.
    if device is not None and "device" in contract.accepted:
        declared = kwargs.get("device")
        if declared is not None and str(declared) != str(device):
            raise ValueError(
                f"Device configuration conflict: model.model_kwargs has "
                f"device={declared!r} but the run resolved {str(device)!r}. "
                "These describe the same fact; remove the model_kwargs entry "
                "and let the run's device resolution "
                "(spectramr.core.compute_device) be the single source of truth."
            )
        kwargs["device"] = device

    # 4. Each child node the generator declares resolves as a generator of its own.
    resolve_child_nodes(config, model_cls, model_type, kwargs, device=device)

    return kwargs


def resolve_full_generator_kwargs(
    config: Any,
    *,
    model_cls: type | None = None,
    model_type: str | None = None,
    device: Any = None,
) -> ResolvedGeneratorKwargs:
    """Both halves, in the order the training path applies them.

    This is what ``audit --probe`` must call: composing the halves here is what
    makes the probed model the model training builds. Callers that are
    themselves one half of the pipeline (``ModelBuilder``, ``GeneratorBuilder``)
    call their own half directly instead.
    """
    kwargs = resolve_generator_kwargs(
        config, model_cls=model_cls, model_type=model_type, device=device
    )
    return apply_model_field_sweep(kwargs, config)
