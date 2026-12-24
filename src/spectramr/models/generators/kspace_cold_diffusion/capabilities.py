"""Capability properties of the k-space cold-diffusion generator."""

import logging
from typing import Any

from torch import nn

from spectramr.infrastructure.physics.data_consistency import (
    canonical_dc_method,
)
from spectramr.models.generators.backbone_capabilities import (
    backbone_capabilities,
)
from spectramr.models.generators.kspace_geometry_stamp import (
    PE_GAP_RULE_KNOB,
)
from spectramr.models.generators.kspace_horizon_stamp import (
    CROSS_HORIZON_KNOB,
    LEGACY_TIMESTEPS_KNOB,
)
from spectramr.models.generators.kspace_legacy_declaration import (
    LEGACY_MARKERS_ATTR,
    LEGACY_MARKERS_KNOB,
)

logger = logging.getLogger(__name__)


def supports_repetition_fusion(self) -> bool:
    """Whether this instance actually carries a repetition-fusion layer.

    Answers "did the arm opt into NEX/repetition fusion?" -- and, unlike the
    ``hasattr(gen, "rep_fusion")`` test it replaces, it CAN return ``False``.
    That test was a constant ``True`` for every instance of this class,
    because ``__init__`` built ``rep_fusion`` unconditionally (#1173).

    Scope, stated precisely so callers do not over-read it: ``True`` means
    the layer EXISTS and is sized to the declared ``num_repetitions``. It
    does not promise the layer will ever execute -- the forward gate that
    would invoke it expects a rep-major ``[B, Reps, Coils, Ky, Kx]`` layout
    that no dataset in this repository produces (see the comment on that
    gate in :meth:`forward`). Reporting existence honestly is this
    property's job; making the layer reachable is a separate, owner-scoped
    change.
    """
    return self.rep_fusion is not None


def supports_5d_input(self) -> bool:
    """Whether ``forward`` can consume a 5D ``[B, C, H, W, D]`` batch.

    This is a DIFFERENT question from
    :attr:`supports_repetition_fusion`, and conflating the two is the defect
    this property exists to end. Two call sites in ``diffusion.py`` decided
    "may I keep this batch 5D?" by testing ``hasattr(gen, "rep_fusion")`` --
    i.e. they asked about repetition fusion in order to learn about 5D
    consumption. One predicate, two invariants (CLAUDE.md non-negotiable
    17).

    The answer here does not depend on ``rep_fusion`` at all: 5D input is
    handled by the ``FourierBridgeNetwork`` backbone, which reshapes
    ``(B, C, H, W, D) -> (B*D, C, H, W)`` internally and restores the depth
    axis afterwards. That path is unconditional, so this is ``True`` for
    every instance -- which is what the old predicate evaluated to in
    practice as well, making this substitution behaviour-preserving while
    the repetition-fusion probe becomes answerable.
    """
    return True


def classical_solver(self) -> nn.Module | None:
    """The weightless solver in the backbone seat, or None when the backbone is a network."""
    return self._classical_solver


def score_prior(self) -> nn.Module | None:
    """The backbone whose network ``ScoreSDEEngine`` trains by DSM, or None.

    A property, not a stored attribute: an assigned module would be registered a second
    time and duplicate its weights in the state dict.
    """
    caps = backbone_capabilities(self.backbone_type)
    if caps is None or not caps.trains_by_score_matching:
        return None
    return getattr(self.backbone, "backbone", self.backbone)


def solver_record(self) -> dict[str, Any] | None:
    """What a classical backbone solved, for provenance; None on a network."""
    solver = self._classical_solver
    return None if solver is None else solver.solver_record


def mechanism_record(self) -> dict[str, Any] | None:
    """The backbone's record plus what the generator does around it; None without a record."""
    inner = getattr(self.backbone, "backbone", self.backbone)
    record = getattr(inner, "mechanism_record", None)
    if record is None:
        return None
    generator = {
        "use_dc": bool(self.use_dc),
        "dc_method": canonical_dc_method(self.dc_method) if self.use_dc else None,
        "dc_layer": None if self.dc_layer is None else type(self.dc_layer).__name__,
        "dc_owner": "backbone"
        if self.backbone_type in self._IMAGE_DOMAIN_DC_BACKBONES
        else ("generator" if self.dc_layer is not None else None),
        "sense_projection": "applied when coil maps arrive with the prediction's coil count",
        "coil_maps_concatenated": bool(self.expects_smaps_concat),
        "backbone_reads_coil_maps": self._backbone_reads_coil_maps,
        # Observed so far: False until a forward met maps of another coil count.
        "sense_projection_bypassed_observed": self.sense_projection_bypassed,
        "num_timesteps": int(self.num_timesteps),
        LEGACY_TIMESTEPS_KNOB: self._legacy_checkpoint_timesteps,
        CROSS_HORIZON_KNOB: self._cross_horizon_weights,
        LEGACY_MARKERS_KNOB: getattr(self, LEGACY_MARKERS_ATTR, None),
        PE_GAP_RULE_KNOB: self._pe_gap_rule_setting,
    }
    conditioning = self.contrast_conditioning
    return {**record, "contrast_conditioning": conditioning, "generator": generator}
