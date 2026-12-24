"""The SSDU training objective, split out of ``ssdu_strategy``.

``ssdu_objective`` is the one owner of the SSDU loss: split, (corrupt,) reconstruct and
score. ``SSDUReconstructionStrategy._ssdu_objective`` delegates here with itself as
``strategy``.
"""

from __future__ import annotations

from collections.abc import Iterable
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


def ssdu_objective(
    strategy: Any,
    batch_context: dict[str, Any],
    target_batch: torch.Tensor,
    generator: torch.Generator,
    batch: Any,
    *,
    declare_input: bool = False,
    split_generators: Any = None,
    noise_generators: Any = None,
) -> dict[str, torch.Tensor]:
    """Split, (corrupt,) reconstruct and score: the one owner of the SSDU loss."""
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
    lam = lams[0]
    mask_dtype = y.real.dtype
    source = y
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
        loss_mask = acquired
        loss_weights: torch.Tensor | None = robust_loss_weights(lam, acquired, strategy.alpha)
    else:
        loss_weights = None
        if strategy.score_structural_zeros:
            # y is zero off the acquired band by construction, so these are scored without a reference.
            thetas = thetas.bool() | ~batch_support(batch, acquired)
        loss_mask = thetas[0]

    fakes: list[torch.Tensor] = []
    for index, split_lam in enumerate(lams.unbind(0)):
        lr_image, forward_kwargs, bc = strategy._network(
            batch_context, source * split_lam.to(mask_dtype), split_lam, maps
        )
        if declare_input and index == 0:
            strategy._declare_model_input(
                {"model_input_image": lr_image},
                extra={"model_input_key": "model_input_image"},
                in_kspace_keys=set(),
            )
        fakes.append(strategy._generate_predictions(lr_image, forward_kwargs, bc)[0])
    hr_fakes = fakes[0]

    env_losses: dict[str, Any] = (
        (getattr(strategy.env, "losses", None) or {}) if strategy.env else {}
    )
    theta_masks = [loss_mask] if strategy.noisier2noise else list(thetas.unbind(0))
    context = {
        "target_kspace": y,
        "theta_masks": theta_masks,
        "loss_weights": loss_weights,
        "coil_sensitivities": maps,
    }
    if len(fakes) == 1:
        # The single-split losses read this key; under K splits it is absent, so they raise.
        context["theta_mask"] = loss_mask
        prediction = interleaved_to_complex(hr_fakes)
    else:
        prediction = torch.stack([interleaved_to_complex(fake) for fake in fakes])
    total = hr_fakes.new_zeros(())
    components: dict[str, torch.Tensor] = {}
    ran_ssdu = False
    weights = strategy._ssdu_weights()
    for name, loss_fn in env_losses.items():
        if "ssdu" in name:
            if name not in weights:
                raise ValueError(
                    f"the SSDU loss {name!r} was built but the loss-weight table has "
                    f"no entry for it ({sorted(weights)})."
                )
            # At its declared weight (non-negotiable 8); it used to be ignored.
            val = strategy._live_loss_weight(name) * loss_fn(
                prediction, target_batch, context=context
            )
            total = total + val
            components[f"loss_{name}"] = val
            ran_ssdu = True
    if not ran_ssdu:
        raise ValueError(
            "SSDU strategy requires an 'ssdu' or 'multi_mask_ssdu' loss in "
            "config.objectives -- none was built. (pitfall #9: no silent fallback.)"
        )

    result: dict[str, torch.Tensor] = {"g_total_loss": total, "loss": total}
    result.update(components)
    return result
