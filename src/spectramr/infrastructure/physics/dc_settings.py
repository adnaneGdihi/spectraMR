"""One owner for "which ``physics.data_consistency`` key feeds which DC kwarg".

Three consumers used to answer that question, and only one of them was right:

* :mod:`spectramr.infrastructure.builders.generator_kwargs` forwards the SSOT
  block into the generator's ``**kwargs`` (the production path);
* :class:`~spectramr.models.generators.kspace_cold_diffusion_generator.KSpaceColdDiffusionGenerator`
  reads those kwargs back and dispatches to a concrete DC layer;
* the ``config_health_checker`` audit wants the same answer to decide whether a
  declared knob can possibly matter.

A second resolver does not announce itself -- both compute a plausible value and
the divergence surfaces as a wrong number, not an error (non-negotiable 17). So
the mapping and the "does this method read this knob" table live here, once.

Inert by method
---------------
``dc_weight`` is the term this module exists to make observable.
It is **not** a universal blend fraction: it is ``lambda_init`` (the trust
temperature) for :class:`SoftDataConsistency`, ``beta`` for
:class:`NoiseAdaptiveDataConsistency`, ``hf_lambda`` for
:class:`TargetAwareFSDC`, and ``weight`` for :class:`SimpleDataConsistency`.
:class:`HardDataConsistency` takes **no weight at all** -- its blend is
``(1 - m) * recon + m * obs``, which *is* weight 1.0 by construction, so there is
no coefficient for a declared value to occupy.

The same holds on the reverse path: ``p_sample`` and ``_apply_observed_dc``
(``models/diffusion/kspace_process.py:1508``, ``:1888``) both branch on
``dc_method == "hard"`` *before* reaching the ``self.dc_weight`` term, so a
declared weight is inert under ``hard`` at sampling as well as at training.

Declaring ``dc_weight: 0.5`` under ``dc_method: hard`` is therefore not a bug to
be honoured -- honouring it would silently convert hard DC into soft DC. It is a
knob that reads as a chosen experimental variable, is stamped into provenance,
and changes nothing (non-negotiable 8, pitfall #15/#16).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from spectramr.config.schemas.physics import DEFAULT_DC_METHOD, DEFAULT_DC_NOISE_SIGMA_SOURCE

__all__ = [
    "DC_SSOT_KEYS",
    "SUPPORTED_NOISE_TYPES",
    "DCKnobReadership",
    "dc_inert_reason",
    "declared_dc_knobs",
    "inert_dc_knobs",
    "resolve_effective_dc",
    "schema_defaults",
    "ssot_pairs",
]

#: ``(generator kwarg, physics.data_consistency field)`` pairs forwarded by
#: ``generator_kwargs`` step 3c. Adding a row here is what makes a schema field
#: reachable by the generator -- a field absent from this tuple is validated,
#: documented and never delivered.
#:
#: ``apply_at_predict`` is absent on purpose: it is read by the inference
#: strategies (``infrastructure/inference/predict_data_consistency.py``), not by
#: the generator's DC layer, so a row here would forward a kwarg no generator
#: accepts. ``tests/unit/infrastructure/physics/test_dc_settings.py`` pins that.
DC_SSOT_KEYS: tuple[tuple[str, str], ...] = (
    ("use_dc", "enabled"),
    ("dc_method", "method"),
    ("dc_weight", "weight"),
    ("train_noise_level", "train_noise_level"),
    ("eval_noise_level", "eval_noise_level"),
    ("noise_type", "noise_type"),
    ("dc_noise_sigma_source", "noise_sigma_source"),
    ("dc_guard_radius", "guard_radius"),
)

#: Noise models the DC layers actually implement.
#:
#: The schema's ``noise_type`` description used to also advertise ``'rician'``;
#: no layer implements it. Report the shipped vocabulary, not the designed one.
SUPPORTED_NOISE_TYPES: frozenset[str] = frozenset({"gaussian"})

#: Which ``dc_method`` values READ which forwarded kwarg.
#:
#: Derived from the dispatch in ``KSpaceColdDiffusionGenerator.__init__`` and the
#: constructor signatures in ``infrastructure/physics/data_consistency.py``.
#: ``use_dc`` and ``dc_method`` are read by every method and so are absent.
DCKnobReadership: dict[str, frozenset[str]] = {
    # Every branch that passes the value somewhere: lambda_init / beta /
    # hf_lambda / weight / blend. 'hard' is deliberately NOT here.
    "dc_weight": frozenset(
        {"soft", "noise_adjusted", "noise_adaptive", "target_aware_fsdc", "wiener_gain", "nufft_sample"}
    ),
    # Only HardDataConsistency's constructor accepts a train/eval noise level and type;
    # the learned, soft and Wiener-family layers take none.
    "train_noise_level": frozenset({"hard"}),
    "eval_noise_level": frozenset({"hard"}),
    "noise_type": frozenset({"hard"}),
    # The Wiener-family layers weigh measured power against a noise level; nothing else
    # does. noise_adjusted subclasses noise_adaptive and is fed the same way.
    "dc_noise_sigma_source": frozenset(
        {"noise_adaptive", "noise_adjusted", "wiener_gain", "whitened_guard"}
    ),
    "dc_guard_radius": frozenset({"whitened_guard"}),
}

#: Methods the generator builds an explicit DC layer for; any other method is
#: refused there (and by ``VALID_DC_METHODS``) before a knob is read.
_EXPLICIT_METHODS = frozenset(
    {
        "soft",
        "noise_adjusted",
        "adaptive",
        "kan_adaptive",
        "noise_adaptive",
        "hard",
        "target_aware_fsdc",
        "wiener_gain",
        "whitened_guard",
        "nufft_sample",
    }
)

#: ``dc_method`` value meaning "no data consistency"; the other spellings normalise to it.
#: Only an unconstrained reverse loop may run it (``reverse_physics.resolve_reverse_physics``).
DISABLED_DC_METHOD: str = "none"
#: Every "no DC" spelling, compared case-insensitively; YAML ``null`` is the fifth.
DISABLED_DC_SPELLINGS: frozenset[str] = frozenset({"", "none", "off", "disabled"})


def is_disabled_dc_method(value: object) -> bool:
    """Whether a declared ``dc_method`` means "no data consistency" (``None`` included)."""
    return value is None or (isinstance(value, str) and value.strip().lower() in DISABLED_DC_SPELLINGS)


def canonical_dc_method(value: object) -> str:
    """The declared ``dc_method`` with every "no DC" spelling as ``'none'``; others unchanged."""
    return DISABLED_DC_METHOD if is_disabled_dc_method(value) else str(value)


@dataclass(frozen=True)
class ResolvedDC:
    """The DC settings the generator will actually be constructed with.

    Attributes:
        enabled: Whether a DC layer is built at all.
        method: The resolved ``dc_method``, or ``None`` when disabled.
        values: Resolved value per generator kwarg name.
        source: ``"physics"`` when the SSOT block supplied the values,
            ``"model_kwargs"`` when it was absent and the model block did.
    """

    enabled: bool
    method: str | None
    values: dict[str, Any]
    source: str


def _get(obj: Any, name: str) -> Any:
    """``obj.name`` for a settings object, ``obj[name]`` for a raw mapping (predict's config)."""
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def ssot_pairs(dc: Any) -> tuple[tuple[str, Any], ...]:
    """``(kwarg_name, value)`` for every key ``physics.data_consistency`` owns.

    Args:
        dc: A ``DataConsistencyConfig`` (or anything exposing its fields), or a raw
            mapping, which carries only the keys it declares.

    Returns:
        One pair per row of :data:`DC_SSOT_KEYS` the object actually carries.
    """
    pairs = []
    for kwarg, field in DC_SSOT_KEYS:
        if isinstance(dc, Mapping):
            if field in dc:
                pairs.append((kwarg, dc[field]))
        elif hasattr(dc, field):
            pairs.append((kwarg, getattr(dc, field)))
    return tuple(pairs)


def reads_knob(method: str | None, knob: str) -> bool:
    """Whether ``method``'s DC layer reads ``knob``.

    Args:
        method: Resolved ``dc_method``, or ``None``/a disable sentinel.
        knob: A generator kwarg name from :data:`DC_SSOT_KEYS`.

    Returns:
        False when DC is disabled. True when the method is not one of the
        generator's explicit branches: the generator refuses such a method, so
        the knob audit leaves it to that error.
    """
    if is_disabled_dc_method(method):
        return False
    if knob not in DCKnobReadership:
        return True
    if method not in _EXPLICIT_METHODS:
        return True  # the generator raises on it; no inert-knob finding to add
    return method in DCKnobReadership[knob]


def resolve_effective_dc(
    config: Any = None, *, model_kwargs: Mapping[str, Any] | None = None
) -> ResolvedDC:
    """Resolve the DC settings the generator will see, with SSOT precedence.

    Mirrors ``generator_kwargs`` step 3c: ``physics.data_consistency`` wins
    whenever it is present (that step raises on a ``model_kwargs`` conflict
    rather than merging), and ``model.model_kwargs`` supplies the values only
    when the physics block is absent entirely.

    Args:
        config: A ``TrainingSettings``-shaped object, or the raw config mapping predict holds.
        model_kwargs: Instead of ``config``: a generator's resolved kwargs, read by name.

    Returns:
        The resolved settings. ``enabled`` is False when no DC layer is built.
    """
    if model_kwargs is not None:
        values = {kwarg: model_kwargs[kwarg] for kwarg, _field in DC_SSOT_KEYS if kwarg in model_kwargs}
        return _resolved(values, model_kwargs, "model_kwargs")
    model = _get(config, "model")
    declared = dict(_get(model, "model_kwargs") or {}) if model else {}
    physics = _get(config, "physics")
    dc = _get(physics, "data_consistency") if physics is not None else None
    if dc is None:
        return resolve_effective_dc(model_kwargs=declared)
    return _resolved(dict(ssot_pairs(dc)), declared, "physics")


def _resolved(values: dict[str, Any], model_kwargs: Mapping[str, Any], source: str) -> ResolvedDC:
    enabled = bool(values.get("use_dc", model_kwargs.get("use_dc", True)))
    method = values.get("dc_method", model_kwargs.get("dc_method", DEFAULT_DC_METHOD))
    if is_disabled_dc_method(method):
        enabled, method = False, None
    return ResolvedDC(enabled=enabled, method=method, values=values, source=source)


def schema_defaults() -> dict[str, Any]:
    """Generator kwarg -> ``DataConsistencyConfig`` default, for every SSOT row.

    Read off the schema rather than restated: a copy here kept the noise levels
    at 0.01 / 0.005 after the schema moved them to 0.0, so every non-hard arm was
    reported for noise knobs it never declared.
    """
    from spectramr.config.schemas.physics import DataConsistencyConfig

    fields = DataConsistencyConfig.model_fields
    return {kwarg: fields[field].default for kwarg, field in DC_SSOT_KEYS}


def dc_inert_reason(method: str, knob: str) -> str:
    """Why ``knob`` cannot matter under ``method``: one wording for the checker and the fate."""
    return f"dc_method={method!r} builds a layer that takes no {knob!r} parameter"


def declared_dc_knobs(config: Any) -> tuple[tuple[str, Any, str, bool], ...]:
    """``(kwarg, value, method, read)`` per declared DC knob; empty when no DC layer is built.

    Declared means the value **differs from the schema default**: ``model_dump`` emits
    every field, so presence is a tautology, and a default is not the author's choice.
    """
    resolved = resolve_effective_dc(config)
    if not resolved.enabled or resolved.method is None:
        return ()
    method = resolved.method
    defaults = schema_defaults()
    declared = []
    for knob in DCKnobReadership:
        value = resolved.values.get(knob)
        if value is None or value == defaults.get(knob):
            continue
        declared.append((knob, value, method, reads_knob(method, knob)))
    return tuple(declared)


def inert_dc_knobs(config: Any) -> tuple[tuple[str, Any, str], ...]:
    """``(kwarg, value, reason)`` per :func:`declared_dc_knobs` row the method cannot read."""
    return tuple(
        (knob, value, dc_inert_reason(method, knob))
        for knob, value, method, read in declared_dc_knobs(config)
        if not read
    )


def noise_sigma_source(config: Any) -> str:
    """``dc_noise_sigma_source`` as the generator resolves it, for training and predict alike.

    Accepts a settings object or the raw mapping predict holds; an arm declaring the
    source in ``model.model_kwargs`` (no ``physics`` block) agrees with the generator.
    """
    return str(resolve_effective_dc(config).values.get("dc_noise_sigma_source", DEFAULT_DC_NOISE_SIGMA_SOURCE))
