"""What a ``spectramr_io`` solver returns, and the one tensor this path scores of it.

The role of an output comes from the solver's row: ``output_domain`` says what the first output
is, ``task`` whether the row is a fit. No method and no output is known by name here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch

from spectramr.data.volume_types import complex_to_channel_stacked
from spectramr.infrastructure.physics.coil_sensitivity import coil_power_and_support
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.generators.classical_recon_arrays import ARRAY_OWNERS
from spectramr.models.generators.classical_recon_frames import BASIS
from spectramr.models.generators.classical_recon_noncartesian import off_grid, undeliverable
from spectramr.models.generators.classical_recon_volumes import mask_is_region, solves_volume

__all__ = [
    "COIL_RESOLVED",
    "DELIVERED",
    "combine_coils",
    "delivered",
    "expected_out_channels",
    "on_support",
    "one_image",
    "refuse_undeliverable",
    "required_arrays",
    "returns_maps",
    "unscored_outputs",
]


#: ``output_domain`` -> the coils' k-space, from the outputs in the row's order. The metric
#: transform combines it exactly as it combines the target.
COIL_RESOLVED: dict[str, Callable[..., torch.Tensor]] = {
    "kspace": lambda kspace: kspace,
    "coil_images": lambda images: fft2c(images),
    # The maps are the method's own and share their scale with the image: only the product counts.
    "image_and_coils": lambda image, maps: fft2c(image.unsqueeze(-3) * maps),
}


#: What a strategy hands the model beside the k-space.
DELIVERED = frozenset({"mask", "maps", BASIS}) | frozenset(ARRAY_OWNERS)


def returns_maps(meta: Mapping[str, Any]) -> bool:
    """The method is a fit: it returns named parameter maps."""
    return meta["task"] == "parameter_mapping"


def expected_out_channels(meta: Mapping[str, Any], in_channels: int) -> int | None:
    """The k-space's channels for a coil-resolved method, one real/imag pair for an image, and
    ``None`` for a fit: one channel per ``data.quantitative.target_maps``, which the audit checks."""
    if returns_maps(meta):
        return None
    return in_channels if meta["output_domain"] in COIL_RESOLVED else 2


def unscored_outputs(meta: Mapping[str, Any]) -> str | None:
    """Why nothing downstream can score what ``meta``'s method returns, else ``None``."""
    domain = meta["output_domain"]
    if returns_maps(meta) or domain == "image" or domain in COIL_RESOLVED:
        return None
    return (
        f"method {meta['name']!r} returns {[o[0] for o in meta['outputs']]} in the {domain!r} "
        f"domain, which this path cannot score: it scores an image, {sorted(COIL_RESOLVED)}, or "
        "a fit's parameter maps."
    )


def required_arrays(meta: Mapping[str, Any]) -> tuple[str, ...]:
    """The method's own arrays it cannot run without."""
    return tuple(n for n, spec in meta["arrays"].items() if spec["required"])


def refuse_undeliverable(meta: Mapping[str, Any], params: Mapping[str, Any]) -> None:
    """Raise on a method, or a parameter of it, that needs what nothing hands this model."""
    name = meta["name"]
    if off_grid(meta):
        if reason := undeliverable(meta):
            raise ValueError(f"classical_recon: {reason}")
        return
    if reason := unscored_outputs(meta):
        raise ValueError(f"classical_recon: {reason}")
    needs = set(meta["required"]) | set(required_arrays(meta))
    if missing := sorted(needs - DELIVERED):
        raise ValueError(
            f"classical_recon: method {name!r} requires {missing}, which nothing hands this "
            f"model yet. It hands {sorted(DELIVERED)}."
        )
    if mask_is_region(meta) and "mask" in meta["required"] and not solves_volume(meta):
        raise ValueError(
            f"classical_recon: method {name!r} takes an object mask, and this route hands only "
            "the sampling mask."
        )
    if params.get("output_phase", "restored") != "restored":
        raise ValueError(
            f"classical_recon: {name!r} with output_phase={params['output_phase']!r} drops the "
            "coil phases, and the metric combines its coils with the target's maps: use 'restored'."
        )
    # A parameter that names an array, as its key or its value, asks for that array.
    for key, value in params.items():
        for array in (key, value):
            if isinstance(array, str) and array in meta["arrays"] and array not in DELIVERED:
                raise ValueError(
                    f"classical_recon: {name!r} with {key}={value!r} reads the array {array!r}, "
                    "which nothing hands this model."
                )
    for array, spec in meta["arrays"].items():
        unit = spec["unit"]
        if array in ARRAY_OWNERS and ARRAY_OWNERS[array].unit != unit:
            raise ValueError(
                f"classical_recon: {name!r} reads {array!r} in {unit!r}, its owner declares "
                f"{ARRAY_OWNERS[array].unit!r}."
            )


def delivered(
    outputs: Mapping[str, torch.Tensor],
    meta: Mapping[str, Any],
    sensitivity_maps: torch.Tensor | None,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """The scored tensor, real/imag interleaved, or a fit's outputs by name.

    An image is zero where the maps measure nothing, as for the network arms it is compared with.
    An adjoint one, :math:`S^H F^H y`, carries the coil power :math:`\\sum_c |S_c|^2`; dividing by
    it makes it an estimate of the image, which is what the SENSE metric transforms expect.
    """
    if returns_maps(meta):
        return dict(outputs)
    in_order = [outputs[name] for name, _, _ in meta["outputs"]]
    if (as_kspace := COIL_RESOLVED.get(meta["output_domain"])) is not None:
        return complex_to_channel_stacked(as_kspace(*in_order))
    # Any further output is a part of the first one (its low-rank or sparse share, coefficients).
    image = in_order[0].unsqueeze(-3)
    if sensitivity_maps is not None:
        image = on_support(image, sensitivity_maps, adjoint=carries_coil_power(meta))
    return complex_to_channel_stacked(image)


def carries_coil_power(meta: Mapping[str, Any]) -> bool:
    """Whether the image is the plain adjoint. ``sense_unfold`` is also listed as ``adjoint``, but it
    inverts the coil maps and so needs a uniform lattice, where an adjoint takes any samples."""
    return meta["algorithm"] == "adjoint" and meta["sampling"] == "any"


def combine_coils(coils: torch.Tensor, maps: torch.Tensor | None) -> torch.Tensor:
    """``coils (..., C, H, W)`` as one image ``(..., H, W)``: the least-squares combination by
    ``maps``, or the root sum of squares without maps of these coils."""
    if maps is None or maps.shape[-3] != coils.shape[-3]:
        return coils.abs().square().sum(-3).sqrt()
    combined = (coils * maps.conj()).sum(-3, keepdim=True)
    return on_support(combined, maps, adjoint=True)[..., 0, :, :]


def one_image(
    meta: Mapping[str, Any], outputs: Mapping[str, torch.Tensor], maps: torch.Tensor | None
) -> torch.Tensor:
    """``(..., H, W)``: the method's image where ``maps`` measure something, or its coils combined."""
    in_order = [outputs[name] for name, _, _ in meta["outputs"]]
    if (as_kspace := COIL_RESOLVED.get(meta["output_domain"])) is not None:
        reads = 2 if meta["output_domain"] == "image_and_coils" else 1
        return combine_coils(ifft2c(as_kspace(*in_order[:reads])), maps)
    if maps is None:
        return in_order[0]
    image = on_support(in_order[0].unsqueeze(-3), maps, adjoint=carries_coil_power(meta))
    return image[..., 0, :, :]


def on_support(image: torch.Tensor, maps: torch.Tensor, *, adjoint: bool) -> torch.Tensor:
    """``image (..., 1, H, W)`` where ``maps (..., C, H, W)`` measure something, zero elsewhere; an
    ``adjoint`` one is divided by the coil power it carries."""
    *lead, coils, height, width = maps.shape
    flat = maps.reshape(-1, coils, height, width)
    plane = (*lead, 1, height, width)
    power, support = coil_power_and_support(flat)
    if adjoint:
        image = image / power.reshape(plane)
    return image * support.reshape(plane)
