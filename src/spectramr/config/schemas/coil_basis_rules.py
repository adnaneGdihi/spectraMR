"""Which coil basis an arm may be served and scored in: the load-time coil-basis refusals.

One decision, ``coil_basis_refusals``, read by the validators that raise each refusal
(``CoilsConfigSchema``, ``DataConfigSchema``, ``TrainingSettings``); each keeps its own
message and raise site, so the order a refusal reaches the user is unchanged. The data
blocks cannot see the run, so their facts carry no ``run`` part and only the block
routes are decided there. Proven model: ``verification/bend/declare/coil_basis_admissibility``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from spectramr.config.schemas.child_node import child_type
from spectramr.config.schemas.loader import served_coil_mode
from spectramr.config.schemas.model import is_coil_agnostic_backbone, is_kspace_cold_diffusion
from spectramr.config.schemas.physics import DEFAULT_DC_NOISE_SIGMA_SOURCE

if TYPE_CHECKING:
    from spectramr.config.schemas.data.coils import CoilsConfigSchema

SUBSET_ON_COMBINED_COILS = "subset_on_combined_coils"
WHITENING_ON_COMBINED_COILS = "whitening_on_combined_coils"
WHITENED_SOURCE_UNWHITENED = "whitened_source_unwhitened"
WHITENING_WITH_RAW_SOURCE = "whitening_with_raw_source"
WHITENING_OUTSIDE_KSPACE_COLD_DIFFUSION = "whitening_outside_kspace_cold_diffusion"
SUBSET_UNWHITENED = "subset_unwhitened"
SUBSET_BACKBONE_NOT_COIL_AGNOSTIC = "subset_backbone_not_coil_agnostic"
FULL_REFERENCE_UNPAIRED = "full_reference_unpaired"

#: Routes the data block decides alone, then those that need the run, in raise order.
BLOCK_ROUTES = (SUBSET_ON_COMBINED_COILS, WHITENING_ON_COMBINED_COILS)
RUN_ROUTES = (
    WHITENED_SOURCE_UNWHITENED,
    WHITENING_WITH_RAW_SOURCE,
    WHITENING_OUTSIDE_KSPACE_COLD_DIFFUSION,
    SUBSET_UNWHITENED,
    SUBSET_BACKBONE_NOT_COIL_AGNOSTIC,
    FULL_REFERENCE_UNPAIRED,
)
ROUTES = BLOCK_ROUTES + RUN_ROUTES

#: The Bend model's inputs, in its argument order.
FLAGS = ("sub", "wh", "src", "kcd", "ag", "pn", "ekf", "sa")

__all__ = [
    "BLOCK_ROUTES",
    "FLAGS",
    "ROUTES",
    "RUN_ROUTES",
    "CoilBasisFacts",
    "RunDeclarations",
    "block_facts",
    "coil_basis_facts",
    "coil_basis_refusals",
    "eval_keep_full",
    "run_declarations",
    "sense_adjoint_scored",
]


@dataclass(frozen=True)
class RunDeclarations:
    """What the run declares beside the data block; values as declared, not classified."""

    noise_sigma_source: object
    model_type: object
    backbone_type: object
    eval_keep_full: bool
    output_transform: object


@dataclass(frozen=True)
class CoilBasisFacts:
    """The declarations the refusals read; ``run`` is None inside the data blocks."""

    subsets: bool
    whitening: bool
    processing_mode: str
    run: RunDeclarations | None = None

    def flags(self) -> dict[str, bool]:
        """The model's inputs by ``FLAGS`` name; only the block flags when ``run`` is None."""
        out = {"sub": self.subsets, "wh": self.whitening, "pn": self.processing_mode == "none"}
        if self.run is not None:
            r = self.run
            out |= {
                "src": r.noise_sigma_source == "whitened",
                "kcd": is_kspace_cold_diffusion(r.model_type),
                "ag": is_coil_agnostic_backbone(r.backbone_type),
                "ekf": r.eval_keep_full,
                "sa": sense_adjoint_scored(r.output_transform),
            }
        return out


def coil_basis_refusals(facts: CoilBasisFacts) -> tuple[str, ...]:
    """Every route that refuses these facts, in ``ROUTES`` order (run routes only with ``run``)."""
    f = facts.flags()
    fired = {
        SUBSET_ON_COMBINED_COILS: f["sub"] and not f["pn"],
        WHITENING_ON_COMBINED_COILS: f["wh"] and not f["pn"],
    }
    if facts.run is not None:
        fired |= {
            WHITENED_SOURCE_UNWHITENED: f["src"] and not f["wh"],
            WHITENING_WITH_RAW_SOURCE: f["wh"] and not f["src"],
            WHITENING_OUTSIDE_KSPACE_COLD_DIFFUSION: f["wh"] and not f["kcd"],
            SUBSET_UNWHITENED: f["sub"] and not f["wh"],
            SUBSET_BACKBONE_NOT_COIL_AGNOSTIC: f["sub"] and not f["ag"],
            FULL_REFERENCE_UNPAIRED: f["ekf"] and not f["sa"],
        }
    return tuple(r for r in ROUTES if fired.get(r))


def eval_keep_full(coils: CoilsConfigSchema) -> bool:
    """Whether an ``eval_keep`` pass scores its image metrics against the full-coil target."""
    return coils.eval_keep is not None and coils.eval_keep_reference == "full"


def sense_adjoint_scored(output_transform: object) -> bool:
    """Whether ``validation.scoring.output_transform`` is the SENSE adjoint of the prediction."""
    return output_transform == "ifft_sense_adjoint"


def block_facts(coils: CoilsConfigSchema) -> CoilBasisFacts:
    """The facts ``data.coils`` alone declares; ``subsets_coils`` owns what a subset is."""
    return CoilBasisFacts(
        subsets=coils.subsets_coils(),
        whitening=bool(coils.whitening.enabled),
        processing_mode=served_coil_mode(coils),
    )


def run_declarations(settings: Any) -> RunDeclarations:  # Any: TrainingSettings imports this
    """What a loaded run declares beside ``data.coils``.

    The noise source is resolved as ``dc_settings.resolve_effective_dc`` resolves it (the
    physics block when present, else ``model_kwargs``); config cannot import that owner.
    """
    coils = settings.data.coils
    kwargs = settings.model.model_kwargs
    if settings.physics is not None:
        source = settings.physics.data_consistency.noise_sigma_source
    else:
        source = kwargs.get("dc_noise_sigma_source", DEFAULT_DC_NOISE_SIGMA_SOURCE)
    scoring = None if settings.validation is None else settings.validation.scoring
    return RunDeclarations(
        noise_sigma_source=source,
        model_type=settings.model.model_type,
        backbone_type=child_type(kwargs, "backbone", ""),
        eval_keep_full=eval_keep_full(coils),
        output_transform=None if scoring is None else scoring.output_transform,
    )


def coil_basis_facts(settings: Any) -> CoilBasisFacts:
    """Every fact the refusals read, from a loaded run."""
    block = block_facts(settings.data.coils)
    return CoilBasisFacts(
        block.subsets, block.whitening, block.processing_mode, run_declarations(settings)
    )
