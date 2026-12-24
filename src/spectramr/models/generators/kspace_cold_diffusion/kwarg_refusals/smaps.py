"""Whether a backbone expects S-maps concatenated onto its input."""

import logging
from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.child_node import (
    DEFAULT_BACKBONE_TYPE,
    child_type,
)
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    _INTERNAL_DC_BACKBONES,
    DEFAULT_CONDITION_WITH_SMAPS,
)

logger = logging.getLogger(__name__)


def model_expects_smaps_concat(model: object, *, default: bool = False) -> bool:
    """Does ``model``'s backbone expect S-maps concatenated onto its input?

    **This is the one resolver for that question** (CLAUDE.md #17). Every site
    that sizes a stack for a cold-diffusion network -- the training strategy,
    ``forward_probe``, ``energy_probe``, ``ColdDiffusionInferenceStrategy`` --
    asks here rather than re-deriving the rule, because re-deriving it is
    exactly what broke: four call sites each read ``condition_with_smaps`` (or,
    in ``_assert_trained_width``, hard-coded ``2 * in_channels``) and so fed a
    doubled stack to the six ``diff_varnet`` / ``diff_varnet_kan`` arms, whose
    backbones run their own data consistency and are built at ``1x``.

    ``condition_with_smaps`` is the *arm's declaration*; it is NOT this answer.
    A generator may honour it and still be built at ``1x`` when its backbone is
    in ``_INTERNAL_DC_BACKBONES``. The generator resolves the two into
    ``expects_smaps_concat`` at construction, so that attribute -- read off the
    built object -- is authoritative.

    The fallback to ``condition_with_smaps`` covers models that predate the
    attribute (and the test stubs that model them); it is deliberately the only
    place in the codebase where that substitution is made.

    ``default`` is the answer for a model carrying *neither* attribute, and it
    is not the same everywhere: the probes and the inference path historically
    read ``getattr(..., "condition_with_smaps", False)`` and so must keep
    answering ``False``, while ``DiffusionTrainingStrategy`` concatenated
    unconditionally and must keep answering ``True`` for the non-cold
    generators it also drives. Passing it explicitly keeps that difference
    visible at the call site instead of hiding it in a second spelling.
    """
    concat = getattr(model, "expects_smaps_concat", None)
    if concat is not None:
        return bool(concat)
    declared = getattr(model, "condition_with_smaps", None)
    if declared is not None:
        return bool(declared)
    return default


def resolve_expects_smaps_concat(*, backbone_type: str, condition_with_smaps: bool) -> bool:
    """The rule deciding whether S-maps are concatenated onto the backbone input.

    **The one owner of that rule** (CLAUDE.md #17).
    :meth:`KSpaceColdDiffusionGenerator.__init__` calls this to set
    ``self.expects_smaps_concat``, and the config auditor reaches it through
    :func:`config_expects_smaps_concat`; neither restates the conjunction.

    It IS a conjunction, and that is the whole point: ``condition_with_smaps``
    is the arm's *declaration*, but an internal-DC backbone is built at ``1x``
    regardless, because its per-cascade ``MaskedReplacementDataConsistency`` compares
    against a channel-preserved measurement. Reading either half alone gives
    the wrong answer for one of the two arm families.
    """
    return bool(condition_with_smaps and backbone_type not in _INTERNAL_DC_BACKBONES)


def config_expects_smaps_concat(model_kwargs: Mapping[str, Any] | None) -> bool:
    """Same answer as :func:`resolve_expects_smaps_concat`, from an arm's YAML.

    Takes ``config.model.model_kwargs`` and applies the generator's own
    defaults, so a *static* consumer -- ``ConfigHealthChecker``, which only
    ever sees the frozen ``TrainingSettings`` and never a built module -- gets
    the identical verdict without constructing the model.

    This exists because :func:`model_expects_smaps_concat` reads
    ``expects_smaps_concat`` off a **built** object and therefore cannot serve
    a pre-construction caller. Issue #1387: the auditor keyed four channel
    checks on ``model_type == "kspace_cold_diffusion"`` alone, which is true
    for the internal-DC arms too -- so six arms that concatenate *nothing* had
    their in_channels checks silently waived.
    """
    kw = dict(model_kwargs or {})
    return resolve_expects_smaps_concat(
        backbone_type=child_type(kw, "backbone", DEFAULT_BACKBONE_TYPE),
        condition_with_smaps=bool(kw.get("condition_with_smaps", DEFAULT_CONDITION_WITH_SMAPS)),
    )
