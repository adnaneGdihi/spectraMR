"""The ``data.processing`` knobs a :class:`KSpaceNormalizationSpec` resolves, read so that a
rename raises instead of falling back to a default."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

#: The five knobs :meth:`KSpaceNormalizationSpec.from_data_config` resolves, as
#: they are spelled on ``data.processing`` today. Two were also renamed by the
#: phase-9 block decomposition (``normalize_kspace`` ->
#: ``enable_kspace_normalization``, ``log_scaling`` -> ``enable_log_scaling``).
_PROCESSING_KNOBS: tuple[str, ...] = (
    "enable_kspace_normalization",
    "kspace_percentile",
    "enable_log_scaling",
    "kspace_scale_domain",
    "log_scaling_center_fraction",
)

#: Their pre-decomposition spellings, flat on ``data`` itself. Reachable only
#: from a stored/serialized config (a checkpoint's ``data`` dict, an inference
#: payload) — absent from every current schema object, which is precisely why a
#: flat-ONLY reader resolved silently to the defaults.
_LEGACY_FLAT_KNOBS: tuple[str, ...] = (
    "normalize_kspace",
    "kspace_percentile",
    "log_scaling",
    "kspace_scale_domain",
    "log_scaling_center_fraction",
)


def _read_declared_knobs(
    processing: Any,
    names: tuple[str, ...],
    *,
    nullable: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Read every *name* off *processing*, raising when one is not declared.

    A plain ``getattr(..., default)`` over a *declared* field is how a rename
    disables a mechanism in silence — the reader keeps the old spelling, every
    read misses, and nothing goes red because "absent" and "off" are the same
    boolean. Absent-*block* and absent-*field* are different facts and get
    different answers, the same discipline as
    ``infrastructure.training.utils.kspace_view.log_scaling_enabled``.

    Args:
        processing: The ``data.processing`` block, as a schema object or dict.
        names: Field names that MUST be declared.
        nullable: Subset of *names* whose declared value may be ``None``.

    Raises:
        AttributeError: A name in *names* is not declared on *processing*.
        ValueError: A non-*nullable* name is declared as ``None``.
    """
    out: dict[str, Any] = {}
    for name in names:
        if isinstance(processing, dict):
            declared = name in processing
            value = processing.get(name)
        else:
            declared = hasattr(processing, name)
            value = getattr(processing, name, None)
        if not declared:
            raise AttributeError(
                # Reachable only from a RAW mapping. Training passes
                # ``config.data`` and inference ``config.model_dump()``, and
                # pydantic has filled the default in both, so nothing in
                # production reaches this branch. The question is asked where it
                # can still be answered, by
                # ``ConfigHealthChecker.check_kspace_scale_domain_is_declared``.
                f"data.processing exists but declares no {name!r}. This is a "
                "k-space normalization knob every training and inference path "
                "resolves through KSpaceNormalizationSpec (issue #572); if it "
                "was renamed, update `_PROCESSING_KNOBS` with it. Falling back "
                "to the default here is what made `enable_log_scaling: true` "
                "resolve to False for a whole schema migration (CLAUDE.md #3b)."
            )
        if value is None and name not in nullable:
            raise ValueError(
                f"data.processing.{name} is declared as None, but it has no "
                "null meaning. Remove the key to accept the schema default, or "
                "give it a value — substituting the default for an explicit "
                "None is the silent substitution this resolver exists to stop."
            )
        out[name] = value
    return out


def spec_kwargs_from_data_config(data: Any) -> dict[str, Any]:
    """Resolve from a ``DataConfigSchema`` or the equivalent plain dict.

    Inference receives the run config as a nested dict, training as the
    frozen pydantic model, so both are accepted.

    The five knobs live on ``data.processing``. This used to read only their
    flat pre-decomposition spellings off ``data`` itself, with
    ``getattr(data, name, default)`` — and post-decomposition those names
    exist on no schema object at all, with no forwarding shim, so **every
    read missed and every declared value was replaced by its default**:

    ==============================  ========  =========
    declared (exp_11_attention_none)  resolved  default?
    ==============================  ========  =========
    ``enable_kspace_normalization: true``  ``False``   yes
    ``enable_log_scaling: true``          ``False``   yes
    ``kspace_percentile: 0.95``           ``0.99``    yes
    ``kspace_scale_domain: image``        ``kspace``  yes
    ==============================  ========  =========

    Because :meth:`normalize` is a *silent* no-op when disabled, the
    ``apply_kspace_normalization`` fallback that exists to normalize a batch
    the dataloader served raw returned the raw batch and a unit scale while
    reporting success. ``experiment_11_attention_none`` trained on raw
    k-space at ``|k|max ~ 2400``, and the render path — which reads the
    *declaration* — then ``expm1``-ed it anyway, clamping every
    contrast-carrying bin to ``DECOMPRESS_MAGNITUDE_CEILING`` and rendering
    a phase-only edge map instead of anatomy.

    Absent-*block* and absent-*field* get different answers (see
    :func:`_read_declared_knobs`): no ``processing`` **and** no flat knobs
    resolves to the defaults, because nothing was declared at all; a
    ``processing`` block that exists and omits a knob **raises**.

    Reading ``log_scaling_center_fraction`` from the block is a deliberate
    behaviour change: the schema defaults it to ``0.25``, and
    ``build_transform_chain`` already passes that to
    ``KSpaceNormalizationTransform``. The fallback's stated job is to match
    what the transform would have produced, so it must use the same centre
    fraction. It stays inert for ``scale_domain='image'``, which ignores it.
    """
    processing = (
        data.get("processing") if isinstance(data, dict) else getattr(data, "processing", None)
    )
    acquisition = (
        data.get("acquisition") if isinstance(data, dict) else getattr(data, "acquisition", None)
    )
    phase_encode_axis = (
        acquisition.get("phase_encode_axis")
        if isinstance(acquisition, dict)
        else getattr(acquisition, "phase_encode_axis", None)
    )

    if processing is not None:
        declared = _read_declared_knobs(
            processing,
            _PROCESSING_KNOBS,
            nullable=("log_scaling_center_fraction",),
        )
        # Not in _PROCESSING_KNOBS: run configs stored before the knob existed
        # omit it, and every one of them measured on the target-first order,
        # so absence means "target" rather than an undeclared rename.
        reference = (
            processing.get("kspace_scale_reference", "target")
            if isinstance(processing, dict)
            else getattr(processing, "kspace_scale_reference", "target")
        )
        return {
            "enabled": bool(declared["enable_kspace_normalization"]),
            "percentile": float(declared["kspace_percentile"]),
            "log_scaling": bool(declared["enable_log_scaling"]),
            "scale_domain": str(declared["kspace_scale_domain"]),
            "center_fraction": declared["log_scaling_center_fraction"],
            "phase_encode_axis": phase_encode_axis,
            "scale_reference": str(reference),
        }

    present = [
        name
        for name in _LEGACY_FLAT_KNOBS
        if (name in data if isinstance(data, dict) else hasattr(data, name))
    ]
    if not present:
        # Nothing declared anywhere: a strategy built standalone in a unit
        # test, or a paradigm with no data section. Defaults are the honest
        # answer, and normalizing on a guess would be worse than not.
        return {}

    logger.warning(
        "[kspace-norm] resolved k-space normalization from the "
        "pre-decomposition FLAT names %s — this config predates the "
        "`data.processing` block. The values were honoured, but re-save the "
        "config so the nested spelling is the one on record.",
        present,
    )

    def get(name: str, default: Any) -> Any:
        value = data.get(name, default) if isinstance(data, dict) else getattr(data, name, default)
        return default if value is None else value

    return {
        "enabled": bool(get("normalize_kspace", False)),
        "percentile": float(get("kspace_percentile", 0.99)),
        "log_scaling": bool(get("log_scaling", False)),
        "scale_domain": str(get("kspace_scale_domain", "kspace")),
        "center_fraction": get("log_scaling_center_fraction", None),
        "phase_encode_axis": phase_encode_axis,
        "scale_reference": str(get("kspace_scale_reference", "target")),
    }
