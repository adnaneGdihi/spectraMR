"""How an arm handles its coils, decided once from ``physics.coil_processing``.

The block is the single source of coil handling. The config bridges derive
``data.coils.processing_mode`` from it (``config/schemas/loader.py``, which owns the pure
axes-to-mode lookup because settings load cannot import ``data/``), and
:func:`resolve_coil_plan` turns block and mode into one :class:`CoilPlan`. The chain and the
loader both read the plan: the chain mounts the steps of :attr:`CoilPlan.mode`, the loader
applies :meth:`CoilPlan.loader_mode` and, where it reads the block, receives the plan itself.
Readers of a loaded run (audits, strategies, inference) ask :func:`coil_plan_of`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, get_args

from spectramr.config.schemas.data import CoilsConfigSchema
from spectramr.config.schemas.loader import (
    _MODE_TO_AXES,
    block_axes,
    legacy_mode_of_axes,
    refuse_mode_against_block,
)
from spectramr.config.schemas.loader_mask_rules import loader_builds_line_mask

#: Routes with a loader coil home, and whether that loader can combine coils itself.
LOADER_CAN_COMBINE: dict[str, bool] = {"kspace": True, "m4raw": False}
#: What a loader serves for ``rss_image`` when the chain combines: every coil, in the mode
#: that yields that layout (real/imaginary interleaved on ``kspace``, complex on M4Raw).
_COILS_AS: dict[str, str] = {"kspace": "flatten", "m4raw": "none"}
#: The legacy modes that need the serving loader to act; M4Raw acts on ``rss`` alone.
_M4RAW_ACTS = frozenset({"rss"})


def unknown_coil_mode_error(mode: object) -> ValueError:
    """Error for a mode the schema does not accept; the valid set is read from the schema."""
    modes = get_args(CoilsConfigSchema.model_fields["processing_mode"].annotation)
    return ValueError(
        f"[COIL] Unknown coil_processing_mode: {mode!r}. "
        f"Valid values: {', '.join(repr(m) for m in modes)}."
    )


@dataclass(frozen=True)
class CoilPlan:
    """The resolved coil handling of one arm.

    Attributes:
        mode: The legacy mode the chain mounts, derived from the block by the config bridge.
        axes: ``(compression, combine, domain, channels)`` of the block, defaults filled.
        block_declared: Whether settings carry a block (authored, or synthesized from the mode
            by the config bridge; the plan cannot tell the two apart).
        num_virtual_coils: SVD virtual coils, when the chain compresses.
        calibration_lines: SVD calibration rows (``None``: the full field of view).
        combine_after_mask: ``rss_image`` combines after the loader's masking, so a combining
            loader hands every coil to the chain (the documented hand-off). ``None`` on a plan
            read from settings alone (:func:`coil_plan_of`), which cannot see the chain.
        output_domain_declared: The block's ``output.domain`` was set, not defaulted.
    """

    mode: str
    axes: tuple[str, str, str, str]
    block_declared: bool
    num_virtual_coils: int | None
    calibration_lines: int | None
    combine_after_mask: bool | None
    output_domain_declared: bool = False

    @property
    def block_mode(self) -> str | None:
        """The legacy mode the block reproduces, or ``None`` for a combination with none."""
        return legacy_mode_of_axes(*self.axes)

    @property
    def chain_compresses(self) -> bool:
        """The chain compresses the coils with SVD at its head (svd is chain-owned)."""
        return self.mode == "svd"

    def loader_mode(self, route: str) -> str | None:
        """The mode the ``route``'s loader applies, or ``None`` for a route with no coil home.

        ``rss_image`` is handed to the chain as every coil when the loader cannot combine or the
        chain combines after its own masking; any other mode goes through unchanged.
        """
        if route not in LOADER_CAN_COMBINE:
            return None
        if route == "m4raw" and self.mode == "flatten":
            raise ValueError(
                "coils.processing_mode 'flatten' on the M4Raw route: its loader would serve the "
                "complex coils unchanged. Declare 'none' and mount ComplexToRealTransform, or "
                "serve the arm through dataset_type: kspace."
            )
        if self.mode == "rss_image" and LOADER_CAN_COMBINE[route]:
            if self.combine_after_mask is None:
                raise ValueError(
                    "the rss_image hand-off depends on the chain's masking; ask "
                    "TransformChainConfig.coil_plan, not a plan read from settings alone."
                )
            if self.combine_after_mask:
                return _COILS_AS[route]
        elif self.mode == "rss_image":
            return _COILS_AS[route]
        return self.mode

    def loader_reads_block(self, route: str) -> bool:
        """A block-reading loader obeys the block; withheld during the ``rss_image`` hand-off."""
        return (
            self.block_declared
            and LOADER_CAN_COMBINE.get(route, False)
            and self.loader_mode(route) == self.mode
        )

    def handoff(self, route: str) -> tuple[str | None, CoilPlan | None]:
        """The loader's mode for ``route`` and the plan a block-reading loader obeys (else None)."""
        return self.loader_mode(route), (self if self.loader_reads_block(route) else None)

    def description_only(self, route: str) -> bool:
        """A block with no legacy mode, on a route where nothing reads it, only describes the data.

        The validation twin reads its ``output`` fields as the layout the dataset serves.
        """
        return self.block_declared and self.block_mode is None and route not in LOADER_CAN_COMBINE

    def acting(self, route: str) -> str:
        """Which home changes the coils: ``loader``, ``chain``, ``both`` (hand-off) or ``neither``.

        ``loader_refuses``: the loader obeys a compressing block it cannot run (svd is chain-owned).
        """
        loader = self.loader_mode(route)
        if self.loader_reads_block(route) and self.block_mode is None and self.axes[0] == "svd":
            return "loader_refuses"
        if route == "m4raw":
            loader_acts = loader in _M4RAW_ACTS
        elif self.loader_reads_block(route) and self.block_mode is None:
            loader_acts = True
        else:
            loader_acts = loader not in (None, "none", "svd")
        chain_acts = self.mode in {"svd", "flatten", "sense", "rss_per_channel", "rss_image"}
        if route == "kspace" and self.mode == "flatten":
            chain_acts = False  # the loader already interleaved; the chain's pass is a no-op
        if self.mode == "rss_image" and loader == self.mode:
            chain_acts = False
        return {(True, True): "both", (True, False): "loader", (False, True): "chain"}.get(
            (loader_acts, chain_acts), "neither"
        )

    def provenance(self, route: str) -> dict[str, Any]:
        """Declared versus derived, and who acts on ``route``, for the run record."""
        compression, combine, domain, channels = self.axes
        return {
            "source": "physics.coil_processing"
            if self.block_declared
            else "data.coils.processing_mode",
            "block": {
                "compression": compression,
                "combine": combine,
                "domain": domain,
                "channels": channels,
            },
            "derived_mode": self.mode,
            "block_mode": self.block_mode,
            "route": route,
            "loader_mode": self.loader_mode(route),
            "loader_reads_block": self.loader_reads_block(route),
            "chain_compresses": self.chain_compresses,
            "num_virtual_coils": self.num_virtual_coils if self.chain_compresses else None,
            "calibration_lines": self.calibration_lines if self.chain_compresses else None,
            "combine_after_mask": self.combine_after_mask,
            "description_only": self.description_only(route),
            "acting": self.acting(route),
        }


def coil_inputs(data: Any, physics: Any) -> dict[str, Any]:
    """The chain-config fields the plan resolves from: the derived mode and the block."""
    return {
        "coil_processing_mode": data.coils.processing_mode,
        "coil_block": getattr(physics, "coil_processing", None),
    }


def _leaf(node: Any, name: str) -> Any:
    if node is None:
        return None
    return node.get(name) if isinstance(node, Mapping) else getattr(node, name, None)


def _mode_row(mode: str) -> tuple[str, str, str, str]:
    row = _MODE_TO_AXES.get(mode)
    if row is None:
        return block_axes(None)
    return row["compression"], row["combine"], row["domain"], row["channels"]


def coil_plan_of(data: Any, physics: Any = None) -> CoilPlan | None:
    """The plan a loaded run carries: its derived mode and its block, without the chain.

    Reads settings, a dumped dict or a partial config; ``data.coil_processing_mode`` is the
    folded flat spelling a dumped legacy config still carries. The config bridge already refused
    a mode that disagrees with the block, so nothing is refused here. ``None`` when neither the
    mode nor the block is present.
    """
    coils = _leaf(data, "coils")
    mode = _leaf(coils, "processing_mode")
    if mode is None:
        mode = _leaf(data, "coil_processing_mode")
    block = _leaf(physics, "coil_processing")
    if mode is None and block is None:
        return None
    axes = block_axes(block) if block is not None else _mode_row(str(mode))
    svd_block = axes[0] == "svd"  # the bridge derives the svd leaves from the block
    compression = _leaf(block, "compression") if svd_block else None
    output = _leaf(block, "output")
    set_fields = (
        output.keys() if isinstance(output, Mapping) else getattr(output, "model_fields_set", ())
    )
    return CoilPlan(
        mode=str(mode) if mode is not None else legacy_mode_of_axes(*axes) or "none",
        axes=axes,
        block_declared=block is not None,
        num_virtual_coils=_leaf(compression or coils, "num_virtual_coils"),
        calibration_lines=_leaf(compression, "calibration_lines")
        if svd_block
        else _leaf(coils, "svd_calibration_lines"),
        combine_after_mask=None,
        output_domain_declared="domain" in set_fields,
    )


def coil_mode_of(data: Any, default: str | None = None) -> str | None:
    """The derived mode of a loaded run's ``data`` node, or ``default`` when it carries none."""
    plan = coil_plan_of(data)
    return default if plan is None else plan.mode


def plan_without_chain(data: Any) -> CoilPlan:
    """The plan of a caller that brings no chain: the declared mode, no block, no hand-off."""
    plan = coil_plan_of(data)
    if plan is None:
        raise ValueError("the config carries no data.coils.processing_mode")
    return replace(plan, combine_after_mask=False)


def resolve_coil_plan(
    *,
    mode: str,
    block: Any,
    num_virtual_coils: int,
    calibration_lines: int | None,
    acceleration: float,
    trajectory_type: str | None,
    digital_twin_on: bool,
    keep_measurement: str,
) -> CoilPlan:
    """Decide the coil handling from the derived mode and the block.

    The chain refuses a mode it has no step for (:func:`unknown_coil_mode_error`).

    Raises:
        ValueError: The mode disagrees with the block.
    """
    if block is not None:
        axes = block_axes(block)
        refuse_mode_against_block(mode, legacy_mode_of_axes(*axes), axes)
    else:  # a mode-only arm: the single documented mode->block entry
        axes = _mode_row(mode)
    # rss_image collapses the coils, so a loader mask (or the acquired measurement) runs first.
    follows = mode == "rss_image" and (
        keep_measurement == "acquired"
        or loader_builds_line_mask(acceleration, trajectory_type, digital_twin_on)
    )
    return CoilPlan(
        mode=mode,
        axes=axes,
        block_declared=block is not None,
        num_virtual_coils=num_virtual_coils,
        calibration_lines=calibration_lines,
        combine_after_mask=follows,
        output_domain_declared=block is not None
        and "domain" in getattr(_leaf(block, "output"), "model_fields_set", ()),
    )


def loader_mode_of(kw: Mapping[str, Any]) -> str:
    """The coil mode in an M4Raw constructor-kwargs dict, which :meth:`CoilPlan.loader_mode` filled."""
    return kw["coil_processing_mode"]


__all__ = [
    "LOADER_CAN_COMBINE",
    "CoilPlan",
    "coil_inputs",
    "coil_mode_of",
    "coil_plan_of",
    "loader_mode_of",
    "plan_without_chain",
    "resolve_coil_plan",
    "unknown_coil_mode_error",
]
