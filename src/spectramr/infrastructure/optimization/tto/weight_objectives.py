r"""Weight-space test-time objectives (SPEC-LIFECYCLE-001 F9): what a test-time-training strategy minimises.

They live in ``register_tto_objective``'s registry under ``kind="weights"``, apart from the
tissue-map objectives, whose Bloch protocol they cannot satisfy. ``SpectraTTAConfig.objective`` is a
``Literal`` pinned to this registry by ``assert_registry_pinned``, which ``resolve_objective`` runs.

``ssdu_holdout`` splits the acquired set Omega into Lambda (network input), Theta (loss) and Gamma
(early-stop set, a fixed split drawn first and never part of a gradient); the loss is
:math:`\lVert \Theta \odot (\mathcal{F} f(\mathcal{F}^{-1}(\Lambda \odot y)) - y)\rVert_1`.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import ClassVar, get_args

import torch

from spectramr.config.schemas.training.spectra_tta import SpectraTTAConfig
from spectramr.core.seed_lookup import fixed_seed_with_alias
from spectramr.core.seeding import generator_from_seed
from spectramr.infrastructure.optimization.tto.objectives import (
    WEIGHT_OBJECTIVES,
    register_tto_objective,
)
from spectramr.infrastructure.training.strategies.robust_ssdu import image_of, split_acquired_mask
from spectramr.models.losses.kspace_consistency_tta_loss import KspaceConsistencyTTALoss

__all__ = [
    "HoldoutSplit",
    "KspaceConsistencyObjective",
    "SsduHoldoutObjective",
    "StepBudgetMissingError",
    "UndeclaredObjectiveError",
    "UnknownObjectiveError",
    "assert_registry_pinned",
    "draw_early_stop_set",
    "gamma_validation_metrics",
    "require_step_budget",
    "resolve_objective",
    "split_three_way",
]

Forward = Callable[[torch.Tensor], torch.Tensor]


class UnknownObjectiveError(ValueError):
    """The requested objective is not registered (rule 3: never a default)."""


class UndeclaredObjectiveError(ValueError):
    """The registry and ``SpectraTTAConfig.objective`` disagree on the objective names."""


class StepBudgetMissingError(ValueError):
    """``training.max_iterations`` is None or non-positive for a test-time-training arm."""


@dataclass(frozen=True)
class HoldoutSplit:
    """Disjoint masks with ``lam + theta + gamma == omega`` per sample."""

    lam: torch.Tensor
    theta: torch.Tensor
    gamma: torch.Tensor


_GAMMA_CACHE: list = []  # [(omega, version, fraction, seed, gamma)]: the last scan's Gamma


def draw_early_stop_set(
    omega: torch.Tensor, holdout_fraction: float, split_seed: int
) -> torch.Tensor:
    """Gamma: the same set on every pass; re-fits of one mask tensor reuse it instead of redrawing.

    The cache holds ``omega`` itself, so its address cannot be reused, and its in-place version
    invalidates the entry when the mask is edited.
    """
    ident = (omega._version, float(holdout_fraction), int(split_seed))
    if _GAMMA_CACHE and _GAMMA_CACHE[0][0] is omega and _GAMMA_CACHE[0][1:4] == ident:
        return _GAMMA_CACHE[0][4]
    gen = generator_from_seed(int(split_seed))
    gamma = split_acquired_mask(omega, holdout_fraction, gen)[1]
    _GAMMA_CACHE[:] = [(omega, *ident, gamma)]
    return gamma


def gamma_seed(config: SpectraTTAConfig) -> int:
    """The early-stop set's seed: ``run.seeds.spectra_tta_split`` (default 0) or the deprecated field."""
    return fixed_seed_with_alias(
        "spectra_tta_split", config.split_seed, "training.spectra_tta.split_seed"
    )


def split_three_way(
    omega: torch.Tensor, config: SpectraTTAConfig, generator: torch.Generator
) -> HoldoutSplit:
    """Gamma (fixed seed) first, then Lambda/Theta of ``omega - gamma`` from ``generator``."""
    gamma = draw_early_stop_set(omega, config.holdout_fraction, gamma_seed(config))
    lam, theta = split_acquired_mask(omega - gamma, config.theta_fraction, generator)
    return HoldoutSplit(lam=lam, theta=theta, gamma=gamma)


def _image_input(measured: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    if measured.shape[1] != 1:
        raise ValueError(
            f"ssdu_holdout needs single-coil k-space [B,1,H,W], got {tuple(measured.shape)}."
        )
    return image_of(measured, None, lam)


def require_step_budget(max_iterations: int | None) -> int:
    """The declared ``training.max_iterations``; None or <= 0 raises (the schema default is None)."""
    if max_iterations is None or max_iterations <= 0:
        raise StepBudgetMissingError(
            "a test-time-training objective needs training.max_iterations > 0 as its step budget."
        )
    return int(max_iterations)


@register_tto_objective("kspace_consistency", kind="weights")
class KspaceConsistencyObjective:
    """Masked k-space consistency on all of Omega: the ``spectra_tta`` loss, unchanged."""

    loss_key: ClassVar[str] = "kspace_consistency_tta"
    #: The registered loss an arm declares for this objective; None trains nothing.
    required_loss: ClassVar[str | None] = "kspace_consistency_tta"
    needs_image_input: ClassVar[bool] = False
    needs_step_budget: ClassVar[bool] = False
    holdout_validation: ClassVar[bool] = False
    updates_weights: ClassVar[bool] = True

    def __init__(self, config: SpectraTTAConfig, consistency: KspaceConsistencyTTALoss) -> None:
        self._consistency = consistency

    def loss(
        self,
        forward: Forward,
        input_batch: torch.Tensor,
        measured: torch.Tensor,
        omega: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        return self._consistency(forward(input_batch), measured, mask=omega)

    def validation_metrics(
        self, forward: Forward, measured: torch.Tensor, omega: torch.Tensor
    ) -> Mapping[str, torch.Tensor]:
        return {}


@register_tto_objective("ssdu_holdout", kind="weights")
class SsduHoldoutObjective:
    """Loss on Theta of the forward fed Lambda; Gamma is carved out first and never read.

    The splits are ``split_acquired_mask``'s; the loss is L1 (``MultiMaskSSDULoss(norm="l1")``), not SSDU's L2.
    """

    loss_key: ClassVar[str] = "ssdu_holdout_tta"
    required_loss: ClassVar[str | None] = "multi_mask_ssdu"
    needs_image_input: ClassVar[bool] = True
    needs_step_budget: ClassVar[bool] = True
    holdout_validation: ClassVar[bool] = True
    updates_weights: ClassVar[bool] = True

    def __init__(self, config: SpectraTTAConfig, consistency: KspaceConsistencyTTALoss) -> None:
        self._config = config
        self._consistency = consistency

    def loss(
        self,
        forward: Forward,
        input_batch: torch.Tensor,
        measured: torch.Tensor,
        omega: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        measured = self._consistency._to_complex(measured)
        split = split_three_way(omega, self._config, generator)
        out = forward(_image_input(measured, split.lam))
        return self._consistency(out, measured, mask=split.theta)

    @torch.no_grad()
    def validation_metrics(
        self, forward: Forward, measured: torch.Tensor, omega: torch.Tensor
    ) -> Mapping[str, torch.Tensor]:
        return gamma_validation_metrics(
            forward,
            self._consistency._to_complex(measured),
            omega,
            config=self._config,
            consistency=self._consistency,
        )


@torch.no_grad()
def gamma_validation_metrics(
    forward: Forward,
    measured: torch.Tensor,
    omega: torch.Tensor,
    *,
    config: SpectraTTAConfig,
    consistency: KspaceConsistencyTTALoss,
) -> Mapping[str, torch.Tensor]:
    """``{"val_ssdu_holdout": 0-d}``: the loss on Gamma of the forward fed Omega minus Gamma."""
    gamma = draw_early_stop_set(omega, config.holdout_fraction, gamma_seed(config))
    out = forward(_image_input(measured, omega - gamma))
    return {"val_ssdu_holdout": consistency(out, measured, mask=gamma)}


def assert_registry_pinned(registered: Mapping[str, object]) -> None:
    """Raise unless ``registered`` names exactly the ``SpectraTTAConfig.objective`` Literal."""
    declared = set(get_args(SpectraTTAConfig.model_fields["objective"].annotation))
    extra, missing = sorted(set(registered) - declared), sorted(declared - set(registered))
    if extra or missing:
        raise UndeclaredObjectiveError(
            f"weight objectives registered but not declared on SpectraTTAConfig: {extra}; "
            f"declared but not registered: {missing}."
        )


def resolve_objective(name: str) -> type:
    """The registered weight objective class; raises ``UnknownObjectiveError`` naming the set."""
    assert_registry_pinned(WEIGHT_OBJECTIVES)
    if name not in WEIGHT_OBJECTIVES:
        raise UnknownObjectiveError(
            f"unknown tta objective {name!r}; registered: {', '.join(sorted(WEIGHT_OBJECTIVES))}."
        )
    return WEIGHT_OBJECTIVES[name]
