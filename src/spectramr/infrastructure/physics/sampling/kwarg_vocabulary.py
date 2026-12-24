"""The construction kwargs each registered family reads, and the check that rejects the rest."""

import difflib
import inspect
from typing import Any

from .registry import _ACCELERATOR_REGISTRY, _resolve_accelerator_cls

#: Construction kwargs the BASE consumes through ``kwargs.get`` rather than a named
#: parameter, so signature introspection alone cannot see them. Keep this in step with
#: the reads in :meth:`KSpaceAccelerator.__init__` -- a name dropped from here becomes
#: a spurious "unknown kwarg" rejection, and one added but never read re-opens exactly
#: the silent-absorption hole :func:`_reject_unknown_accelerator_kwargs` closes.
_BASE_DYNAMIC_KWARGS: frozenset[str] = frozenset(
    {"acceleration_range", "seed", "base_acceleration", "min_center_fraction"}
)


#: Spellings :class:`ColdDiffusionAccelerator` translates before dispatch. They are
#: accepted at the boundary and never reach a concrete accelerator under these names.
_ACCELERATOR_KWARG_ALIASES: frozenset[str] = frozenset(
    {"mask_direction", "phase_encode_axis", "schedule_type"}
)


def _accepted_accelerator_kwargs(accelerator_cls: type) -> set[str]:
    """Every construction kwarg *accelerator_cls* itself consumes.

    All of the registered families declare ``**kwargs``, so Python rejects nothing: the
    union of named parameters across the MRO plus the base's dynamic reads IS what the
    class reads, and anything outside it is dropped on the floor.
    """
    accepted = set(_BASE_DYNAMIC_KWARGS) | set(_ACCELERATOR_KWARG_ALIASES)
    for klass in accelerator_cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        for param in inspect.signature(init).parameters.values():
            if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
                accepted.add(param.name)
    accepted.discard("self")
    return accepted


def _accelerator_kwarg_vocabulary() -> set[str]:
    """Every construction kwarg read by ANY registered family.

    Recomputed per call rather than cached at import: the registry is open, and a
    family registered after this module loaded (``test_sampling_registry`` does exactly
    that) must widen the vocabulary rather than be judged against a stale snapshot.
    Nineteen signature walks is a construction-time cost, not a training-loop one.
    """
    vocabulary = set(_BASE_DYNAMIC_KWARGS) | set(_ACCELERATOR_KWARG_ALIASES)
    for name, entry in _ACCELERATOR_REGISTRY.items():
        try:
            vocabulary |= _accepted_accelerator_kwargs(_resolve_accelerator_cls(entry, name))
        except (ImportError, ValueError, AttributeError):
            # An unresolvable entry is a registry defect, but it is not THIS check's to
            # report -- ``test_sampling_reachability`` owns that. Skipping keeps the
            # vocabulary a lower bound, so the worst case is a missed rejection rather
            # than a spurious one.
            continue
    return vocabulary


def _reject_unknown_accelerator_kwargs(accelerator_cls: type, kwargs: dict[str, Any]) -> None:
    """Raise on a construction kwarg NO registered family reads.

    Silently absorbing one is not a cosmetic wart. ``mask_seed`` is the spelling every
    experiment YAML uses; the production resolver translates it to ``seed``
    (``models/diffusion/kspace_process.py:208``), but any direct caller that reaches for
    the YAML spelling got ``self.seed = None``, and mask generation then fell back to the
    GLOBAL RNG. That is still reproducible under ``seed_everything`` -- and still wrong,
    because each call draws a fresh permutation instead of truncating one fixed ranking,
    so the cascade stops being nested (25 of 27 transitions re-add k-space). Cold
    diffusion's forward process assumes ``M_{t+1} subset-of M_t``, and a silent fallback
    that breaks it is exactly what non-negotiable #3 forbids.

    The test is the VOCABULARY, not this family's signature, and the difference is
    deliberate. ``_resolve_process_kwargs`` builds one family-AGNOSTIC dict and hands it
    to whichever family the YAML selected, so ``density_power`` reaching a radial
    accelerator is the dispatch pattern working as designed, not a caller error.
    Per-family strictness would outlaw it. What it cannot be is a name outside the whole
    vocabulary: no family reads it under any dispatch, so it is a typo or a wrong
    spelling every time.

    That leaves knobs a family accepts and discards -- ``random_cartesian`` does 2-D bin
    top-K and structurally has no line axis, yet 36 cohort arms declare
    ``mask_direction: phase``. Real, out of scope here, and measured in issue #1082:
    narrowing that is the per-family schema's job, not construction's.

    Raises:
        TypeError: If any key in *kwargs* is outside the vocabulary, naming near-misses.
    """
    vocabulary = _accelerator_kwarg_vocabulary()
    unknown = sorted(set(kwargs) - vocabulary)
    if not unknown:
        return
    name = getattr(accelerator_cls, "__name__", str(accelerator_cls))
    known = sorted(vocabulary)
    hints = [
        f"{key!r} -> did you mean {close[0]!r}?"
        for key in unknown
        if (close := difflib.get_close_matches(key, known, n=1, cutoff=0.6))
    ]
    detail = (" " + " ".join(hints)) if hints else ""
    raise TypeError(
        f"{unknown!r} is not read by any registered k-space accelerator, so "
        f"{name} would silently discard it.{detail} Known kwargs: {known!r}."
    )
