"""The ``bart_kspace`` route's refusals, source and ``DatasetIndex`` options, from config alone.

The dataset instantiator, the plane shell and ``build_plane_spec`` call :func:`bart_block` and
:func:`bart_options`, so an inert or unserved ``data.bart`` knob is refused at spec time. The
Cartesian recon is the source ``bart_kspace``; a non-Cartesian ``sampling`` is the source
``bart_kspace_radial``, whose recon is its heads (``datasets/specs_files.rs``), so the density
compensation and ``delta_te`` go to them as ``head.<stage>.*``.
"""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.bart import BART_ROLE_ORDER
from spectramr.data.plane_spec.coil_plan import coil_plan_of
from spectramr.data.plane_spec.errors import SVD_CHAIN_OWNED_MESSAGE
from spectramr.data.precision import PrecisionPlan, precision_options

#: The source serving the owner's non-Cartesian recon (``datasets/bart_radial.rs``).
RADIAL_FAMILY = "bart_kspace_radial"
#: The roles the owner's ``_b0_map_from_echoes`` permutes; any other declared role fails it.
B0_ROLES = frozenset({"coil", "echo", "readout", "spoke", "slice", "repetition"})


def bart_block(data: Any) -> Any:
    """``data.bart``, refused when off, or when a knob it declares would be ignored."""
    block = getattr(data, "bart", None)
    if block is None or not block.enabled:
        raise ValueError(
            "dataset_type='bart_kspace' requires data.bart.enabled=true "
            "and a validated data.bart.bart_dim_map."
        )
    if block.sampling == "cartesian":
        if block.b0_from_echo:
            raise ValueError(
                "data.bart.b0_from_echo=true with sampling='cartesian': the owner derives B0 "
                "from radial coil images (a 'spoke' role), so the Cartesian recon cannot serve it."
            )
        for name in ("trajectory_source", "density_compensation"):
            if getattr(block, name) != "none":
                raise ValueError(
                    f"data.bart.{name}={getattr(block, name)!r} with sampling='cartesian': only "
                    "the non-Cartesian recon reads it, so it would be ignored."
                )
    for name, flag in (("delta_te", "b0_from_echo"), ("b1_nominal_flip_deg", "b1_from_dam")):
        if getattr(block, name) is not None and not getattr(block, flag):
            raise ValueError(
                f"data.bart.{name}={getattr(block, name)!r} without data.bart.{flag}: only that "
                "derivation reads it, so it would be ignored."
            )
    return block


def bart_family(block: Any) -> str:
    """The source serving ``block``'s recon."""
    return "bart_kspace" if block.sampling == "cartesian" else RADIAL_FAMILY


def radial_refusals(block: Any) -> None:
    """What the radial route refuses: the owner's item-time errors, raised at construction, and
    the combinations whose owner output the heads do not reproduce."""
    if block.trajectory_source != "golden_angle":
        raise NotImplementedError(
            "BART non-Cartesian recon with trajectory_source="
            f"'{block.trajectory_source}' is not yet wired; only "
            "'golden_angle' is implemented (spec E2 follow-up)."
        )
    if block.b1_from_dam:
        raise ValueError(
            f"data.bart.b1_from_dam=true with sampling={block.sampling!r}: the owner's double-angle "
            "map is the Cartesian (readout, phase) recon, which the radial route does not serve."
        )
    if not block.b0_from_echo:
        return
    if block.density_compensation == "iterative":
        raise ValueError(
            "data.bart.b0_from_echo=true with density_compensation='iterative': the owner's B0 "
            "images skip the iterative weights its recon applies, and the heads share one adjoint."
        )
    extra = sorted(set(block.bart_dim_map) - B0_ROLES)
    if extra or "coil" not in block.bart_dim_map:
        raise ValueError(
            f"data.bart.b0_from_echo=true with roles {sorted(block.bart_dim_map)}: the owner's B0 "
            f"reads exactly 'coil', 'echo', 'readout' and 'spoke' (plus the selected 'slice' and "
            f"'repetition'), so it fails on {extra or ['a missing coil']}."
        )


def bart_options(block: Any, precision: PrecisionPlan) -> list[tuple[str, Any]]:
    """Each canonical role's BART dim (-1: absent); for the Cartesian source
    ``b1_nominal_flip_deg`` when the B1 map is derived, for the radial source the density
    compensation and ``delta_te`` (None: no ``b0_map``) of its heads; then the precision pair."""
    dims = [int(block.bart_dim_map.get(role, -1)) for role in BART_ROLE_ORDER]
    options: list[tuple[str, Any]] = [("role_dims", dims)]
    if block.sampling == "cartesian":
        if block.b1_from_dam:
            options.append(("b1_nominal_flip_deg", float(block.b1_nominal_flip_deg)))
    else:
        radial_refusals(block)
        delta_te = float(block.delta_te) if block.b0_from_echo else None
        options += [
            ("head.NufftAdjointRecon.density_compensation", str(block.density_compensation)),
            ("head.B0FromEcho.delta_te", delta_te),
        ]
    return [*options, *precision_options(precision)]


def bart_split(
    data: Any, *, validation: bool, precision: PrecisionPlan
) -> tuple[str, list[tuple[str, Any]]]:
    """The spec's item: the source and its options, the same for every role group. An arm whose
    chain compresses coils with SVD is refused on both sources (owner ruling 2026-12-07), with
    the fastMRI route's message."""
    del validation
    block = bart_block(data)
    plan = coil_plan_of(data)
    if plan is not None and plan.chain_compresses:
        raise ValueError(SVD_CHAIN_OWNED_MESSAGE)
    return bart_family(block), bart_options(block, precision)
