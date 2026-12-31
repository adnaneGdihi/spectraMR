"""The SSDU training objective, split out of ``ssdu_strategy``.

``ssdu_objective`` is the one owner of the SSDU loss: split, (corrupt,) reconstruct and
score. ``SSDUReconstructionStrategy._ssdu_objective`` delegates here with itself as
``strategy``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch

from spectramr.infrastructure.physics.multicoil_ei_operator import interleaved_to_complex
from spectramr.infrastructure.training.strategies.equivariant_imaging_band import batch_support
from spectramr.infrastructure.training.strategies.robust_ssdu import (
    inject_noisier_kspace,
    robust_loss_weights,
    split_acquired_mask,
)


def check_loss_pairing(num_masks: int, loss_names: Iterable[str]) -> None:
    """``num_masks > 1`` pairs with ``multi_mask_ssdu`` alone; one split with the other SSDU losses.

    The single-split losses read one Theta, so under K splits they would score K - 1
    reconstructions on nothing; ``multi_mask_ssdu`` refuses a single reconstruction.
    """
    declared = sorted(name for name in loss_names if "ssdu" in name)
    if num_masks > 1 and declared != ["multi_mask_ssdu"]:
        raise ValueError(
            f"ssdu.num_masks={num_masks} requires the multi_mask_ssdu loss, and no other SSDU "
            f"loss (one forward per split, each scored on its own Theta); built: {declared}."
        )
    if num_masks == 1 and "multi_mask_ssdu" in declared:
        raise ValueError(
            "multi_mask_ssdu needs num_masks > 1; with one split declare the ssdu loss."
        )


#: The split options of an arm that declares none; also what a strategy built without ``__init__`` reads.
DEFAULT_SPLIT_OPTIONS: dict[str, Any] = {
    "split_density": "uniform",
    "split_density_std": None,
    "acs_lines": 0,
    "phase_encode_axis": -1,
}


def split_options(ssdu: Any, config: Any) -> dict[str, Any]:
    """``split_acquired_mask``'s density and ACS options, read off ``training.ssdu``.

    The ACS block is a set of phase-encode lines, so ``acs_lines > 0`` needs the arm's
    declared ``data.acquisition.phase_encode_axis``; the axis is never assumed.
    """
    options = {
        **DEFAULT_SPLIT_OPTIONS,
        "split_density": str(ssdu.split_density),
        "split_density_std": ssdu.split_density_std,
        "acs_lines": int(ssdu.acs_lines),
    }
    if options["acs_lines"]:
        acquisition = config.data.acquisition
        if acquisition is None:
            raise ValueError(
                f"ssdu.acs_lines={options['acs_lines']} keeps phase-encode lines in Lambda, but "
                "the arm declares no data.acquisition, so the phase-encode axis is unknown."
            )
        options["phase_encode_axis"] = int(acquisition.phase_encode_axis)
    return options


def split_record(strategy: Any) -> dict[str, Any]:
    """The Lambda/Theta split knobs as applied, for the start-up line and the snapshot manifest."""
    return {
        "theta_fraction": strategy.theta_fraction,
        "num_masks": strategy.num_masks,
        "split_seed": strategy._split_seed,
        **strategy.split_options,
    }


@dataclass(frozen=True, slots=True)
class SsduSplit:
    """One draw of the split: what the network is fed and what its outputs are scored on."""

    source: torch.Tensor
    lams: torch.Tensor
    maps: torch.Tensor | None
    loss_context: dict[str, Any]


def ssdu_split(
    strategy: Any,
    batch_context: dict[str, Any],
    generator: torch.Generator | None,
    batch: Any,
    *,
    split_generators: Any = None,
    noise_generators: Any = None,
) -> SsduSplit:
    """Split the acquired mask and, under Robust SSDU, corrupt the measurement first."""
    y, acquired, maps = strategy._measurement(batch_context)

    # ``num_masks`` splits from one draw, stacked (K, B, 1, H, W); each Lambda gets its
    # own forward below, so every Theta is disjoint from the input that is scored on it.
    lams, thetas = split_acquired_mask(
        acquired,
        theta_fraction=strategy.theta_fraction,
        generator=None if split_generators is not None else generator,
        sample_generators=split_generators,
        num_splits=max(1, strategy.num_masks),
        **strategy.split_options,
        # The ACS-fit check reads the device once, on the first step only.
        check_support="_acs_fit_checked" not in vars(strategy),
    )
    strategy._acs_fit_checked = True
    source = y
    loss_weights: torch.Tensor | None = None
    if strategy.noisier2noise:
        # Eq. 25: corrupt, then split. The loss covers all of Omega (Eq. 26),
        # weighted (1+a^2)/a^2 on Lambda (Eq. 35).
        source = inject_noisier_kspace(
            y,
            acquired,
            strategy.alpha * strategy._sigma(y, maps, acquired),
            generator=None if noise_generators is not None else generator,
            coil_factor=strategy._coil_factor,
            sample_generators=noise_generators,
        )
        theta_masks = [acquired]
        loss_weights = robust_loss_weights(lams[0], acquired, strategy.alpha)
    else:
        if strategy.score_structural_zeros:
            # y is zero off the acquired band by construction, so these are scored without a reference.
            thetas = thetas.bool() | ~batch_support(batch, acquired)
        theta_masks = list(thetas.unbind(0))
    loss_context = {
        "target_kspace": y,
        "theta_masks": theta_masks,
        "loss_weights": loss_weights,
        "coil_sensitivities": maps,
    }
    if len(lams) == 1:
        # The single-split losses read this key; under K splits it is absent, so they raise.
        loss_context["theta_mask"] = theta_masks[0]
    return SsduSplit(source, lams, maps, loss_context)


def ssdu_reconstruct(
    strategy: Any, batch_context: dict[str, Any], split: SsduSplit, *, declare_input: bool = False
) -> torch.Tensor:
    """One forward per Lambda, complex: ``[B, ...]`` for one split, ``[K, B, ...]`` for several."""
    fakes: list[torch.Tensor] = []
    for index, lam in enumerate(split.lams.unbind(0)):
        lr_image, forward_kwargs, bc = strategy._network(
            batch_context, split.source * lam.to(split.source.real.dtype), lam, split.maps
        )
        if declare_input and index == 0:
            strategy._declare_model_input(
                {"model_input_image": lr_image},
                extra={"model_input_key": "model_input_image"},
                in_kspace_keys=set(),
            )
        fake = strategy._generate_predictions(lr_image, forward_kwargs, bc)[0]
        fakes.append(interleaved_to_complex(fake))
    return fakes[0] if len(fakes) == 1 else torch.stack(fakes)


def ssdu_losses(strategy: Any) -> dict[str, Callable[..., torch.Tensor]]:
    """``loss_<name>`` to ``f(prediction, target, context)``, at its declared live weight."""
    env_losses: dict[str, Any] = (
        (getattr(strategy.env, "losses", None) or {}) if strategy.env else {}
    )
    weights = strategy._ssdu_weights()
    scored: dict[str, Callable[..., torch.Tensor]] = {}
    for name, loss_fn in env_losses.items():
        if "ssdu" not in name:
            continue
        if name not in weights:
            raise ValueError(
                f"the SSDU loss {name!r} was built but the loss-weight table has "
                f"no entry for it ({sorted(weights)})."
            )
        scored[f"loss_{name}"] = partial(_weighted, strategy, name, loss_fn)
    if not scored:
        raise ValueError(
            "SSDU strategy requires an 'ssdu' or 'multi_mask_ssdu' loss in "
            "config.objectives -- none was built. (pitfall #9: no silent fallback.)"
        )
    return scored


def _weighted(
    strategy: Any, name: str, loss_fn: Any, prediction: Any, target: Any, context: dict[str, Any]
) -> torch.Tensor:
    return strategy._live_loss_weight(name) * loss_fn(prediction, target, context=context)


def ssdu_objective(
    strategy: Any,
    batch_context: dict[str, Any],
    target_batch: torch.Tensor,
    batch: Any,
    *,
    split_generators: Any,
    noise_generators: Any = None,
) -> torch.Tensor:
    """The training objective's total on per-sample seeded splits, for validation."""
    split = ssdu_split(
        strategy,
        batch_context,
        None,
        batch,
        split_generators=split_generators,
        noise_generators=noise_generators,
    )
    prediction = ssdu_reconstruct(strategy, batch_context, split)
    total = split.source.real.new_zeros(())
    for loss in ssdu_losses(strategy).values():
        total = total + loss(prediction, target_batch, split.loss_context)
    return total
