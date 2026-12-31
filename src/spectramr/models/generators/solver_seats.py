"""A generator with ``spectramr_io`` solvers before, inside and after it (``physics.solvers``).

:class:`SeatedGenerator` takes the place of the network, so training, validation and inference run the
same seats in the same order: ``kspace_fill``, ``coil_maps``, ``initial_recon`` or ``input_fit``, the
network with its data-consistency solver, ``image_step``, ``output_fit``. Every seat is a
:class:`~spectramr.models.generators.classical_recon.ClassicalRecon`, which owns the scale, the mask
and the arrays of its method. Which solver may sit where is ``infrastructure/solver_seats``'s to decide.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.core.fp32_precision import autocast_off
from spectramr.data.volume_types import channel_stacked_to_complex, complex_to_channel_stacked
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.physics.solver_positions import BEFORE_NETWORK, Position
from spectramr.models.generators.classical_recon_arrays import stack_maps
from spectramr.models.generators.classical_recon_inputs import measured_mask, sampled_bins
from spectramr.models.generators.classical_recon_noncartesian import off_grid
from spectramr.models.generators.classical_recon_outputs import (
    combine_coils,
    one_image,
)
from spectramr.models.generators.classical_recon_thermometry import post_solve_arrays
from spectramr.models.generators.solver_seats_items import refine_item, slot_reads

__all__ = ["NETWORK_INPUTS", "SeatedGenerator", "SlotSolver"]

#: What the network is handed on a loader of slices.
NETWORK_INPUTS = ("image", "coil_images", "kspace", "maps")
#: Attributes of the network that would run it without its seats.
_NOT_THE_NETWORKS = frozenset({"forward_with_intermediates", "generate", "pipeline_stages"})
#: What a network that keeps the coils apart reads, made from the k-space the seats leave.
_PER_COIL_INPUT = {"kspace": torch.Tensor.contiguous, "coil_images": ifft2c}


class SlotSolver(nn.Module):
    """The solver of the data-consistency slot on ``solver_items``: a slot passes planes of k-space
    on a grid, a mask and maps, and an item may hold frames, slices, samples off the grid or arrays
    of the method. So the item's measurement is bound here before the network runs."""

    def __init__(self, layer: nn.Module, meta: Mapping[str, Any]) -> None:
        super().__init__()
        self.layer = layer
        self.reads, self.off_grid = slot_reads(meta), off_grid(meta)
        self._bound: tuple[Any, ...] | None = None

    def bind(
        self,
        kspace: torch.Tensor,
        maps: torch.Tensor | None,
        arrays: Mapping[str, torch.Tensor],
        lead: tuple[int, ...],
    ) -> None:
        """Hold one item's measurement until the next; its image is ``(*lead, H, W)``."""
        own = {n: v for n, v in arrays.items() if n in self.reads}
        self._bound = (kspace, maps, None if self.off_grid else arrays.get("mask"), own, lead)

    def forward(
        self,
        kspace: torch.Tensor,
        image: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        maps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The layer's answer ``[N, H, W]`` for the bound item and the network's ``image``."""
        if self._bound is None:
            raise RuntimeError("physics.solvers: no measurement is bound to the solver's slot.")
        kspace, maps, mask, own, lead = self._bound
        whole = image.reshape(*lead, *image.shape[-2:])
        return self.layer(kspace, whole, mask=mask, maps=maps, arrays=own or None).reshape(
            image.shape
        )


class SeatedGenerator(nn.Module):
    """``network`` with solvers around it.

    Args:
        network: any registered generator; its ``data_consistency`` slot is filled already.
        seats: position to solver, for the positions outside the network.
        reads: what the network takes, one of :data:`NETWORK_INPUTS`.
        in_channels: the network's input channels.
        target_maps: the maps an ``input_fit`` hands over, in the order of the loader's target.
        on_items: the batch is one item of a ``solver_items`` manifest.
        domain: what an item's data are; ``None`` on a loader of slices.
        slot: the slot's solver when the measurement is bound to it.
        record: what provenance says of the seats.
    """

    #: The reconstruction strategy hands such a model the batch's k-space, mask and coil maps.
    reads_acquisition: ClassVar[bool] = True
    #: The synthetic Tier-2 batch carries no mask or maps, so there is nothing to solve.
    synthetic_forward_probe_skip: ClassVar[frozenset[str]] = frozenset({"forward"})

    def __init__(
        self,
        network: nn.Module,
        seats: Mapping[str, nn.Module],
        *,
        reads: str,
        in_channels: int,
        target_maps: Sequence[str] = (),
        on_items: bool = False,
        domain: str | None = None,
        slot: SlotSolver | None = None,
        record: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if reads not in NETWORK_INPUTS:
            raise ValueError(f"reads is one of {NETWORK_INPUTS}, got {reads!r}.")
        self.network = network
        self.seats = nn.ModuleDict({p.value: seats[p] for p in Position if p in seats})
        self.reads, self.in_channels = reads, in_channels
        self.target_maps, self.on_items, self.domain = tuple(target_maps), on_items, domain
        # Not a submodule here: the network registers it in its slot.
        object.__setattr__(self, "slot", slot)
        self.record = dict(record or {})
        self.returns_maps = reads == "maps" and not on_items
        names = [n for s in self.seats.values() for n in getattr(s, "array_names", ())]
        #: The arrays a strategy collects from their owners.
        self.array_names = tuple(dict.fromkeys(names))
        parameters = inspect.signature(network.forward).parameters
        self._open = any(p.kind is p.VAR_KEYWORD for p in parameters.values())
        self._named = frozenset(parameters)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            # A strategy reads auxiliary losses and the like off the generator.
            if name in _NOT_THE_NETWORKS or name.startswith("_") or name == "network":
                raise
            return getattr(super().__getattr__("network"), name)

    @property
    def solver_record(self) -> dict[str, Any]:
        """The seats as they run, stamped into provenance."""
        seats = {position: seat.solver_record for position, seat in self.seats.items()}
        return {**self.record, "seats": seats}

    def clear_solve_report(self) -> None:
        """Drop the counts a pass that never reported left behind."""
        for seat in dict[str, Any](self.seats.items()).values():
            seat.clear_solve_report()

    def take_solve_report(self) -> dict[str, float]:
        """Every seat's counts since the last call, under its position."""
        return {
            name.replace("val_solver_", f"val_solver_{position}_", 1): value
            for position, seat in dict[str, Any](self.seats.items()).items()
            for name, value in seat.take_solve_report().items()
        }

    def seat(self, position: Position) -> Any:
        """The solver at ``position``, or ``None``."""
        return dict(self.seats.items()).get(position.value)

    def speaking_for(
        self, outputs: Mapping[str, torch.Tensor], output: str
    ) -> dict[str, torch.Tensor]:
        """``outputs`` without the ``valid`` of a fit behind the network, for what it did not fit."""
        fit = self.seat(Position.OUTPUT_FIT)
        if fit is None or output in {o[0] for o in fit.meta["outputs"]}:
            return dict(outputs)
        return {name: value for name, value in outputs.items() if name != "valid"}

    def network_kwargs(self, **offered: Any) -> dict[str, Any]:
        """Those of ``offered`` that hold a value and that the network's forward takes."""
        return {
            name: value
            for name, value in offered.items()
            if value is not None and (self._open or name in self._named)
        }

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        sensitivity_maps: torch.Tensor | None = None,
        solver_arrays: Mapping[str, torch.Tensor] | None = None,
        image_shape: tuple[int, int] | None = None,
        refines: Any = None,
        **context: Any,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """The network's output for one batch as loaded: linear k-space ``[B, 2C, H, W]`` real or
        ``[B, C, H, W]`` complex, or an image series for ``input_fit``. For an item of
        ``solver_items``, every output by name (:func:`~.solver_seats_items.refine_item`).
        """
        # DataParallel's threads do not inherit the context that marks the scored forward.
        if getattr(self, "_is_replica", False):
            raise ValueError("physics.solvers: 'dp' is not supported; use 'none' or 'ddp'.")
        if self.on_items:
            return refine_item(self, x, solver_arrays or {}, image_shape, refines)
        if context.pop("k_trajectory", None) is not None or context.pop("dcf", None) is not None:
            raise ValueError(
                "physics.solvers: samples off the grid reach a network through data.dataset_type: "
                "solver_items, not this loader."
            )
        with torch.no_grad(), autocast_off(x):
            given, measured = self._before(x, mask, sensitivity_maps, solver_arrays or {})
        return self.network(given, **self.network_kwargs(**{**context, **measured}))

    def _before(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        maps: torch.Tensor | None,
        arrays: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """The network's input, and the measurement its data consistency uses."""
        if self.reads == "maps":
            fit = self.seat(Position.INPUT_FIT)
            outputs = fit(x, mask, maps, solver_arrays=_own(fit, arrays))
            # The network sees 0 where the fit failed; no convolution takes a NaN.
            stack = stack_maps(outputs, self.target_maps, fit.meta)
            return stack.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0), {}
        if mask is None:
            raise ValueError("physics.solvers: the batch holds no sampling mask.")
        kspace = x if x.is_complex() else channel_stacked_to_complex(x.float())
        kspace = kspace.to(torch.complex64)
        maps = None if maps is None else maps.to(torch.complex64)
        _same_coils(kspace, maps)
        mask, _ = measured_mask(kspace, mask)
        measured = {"kspace_measured": kspace, "mask": mask, "sensitivity_maps": maps}
        image = None
        for position in BEFORE_NETWORK:
            solver = self.seat(position)
            if solver is None:
                continue
            own = _own(solver, arrays)
            outputs = solver.plane_outputs(kspace, mask, maps, own)
            if position is Position.KSPACE_FILL:
                kspace = outputs[solver.meta["outputs"][0][0]]
                mask = sampled_bins(kspace)[:, None]
            elif position is Position.COIL_MAPS:
                # Maps of virtual coils come with those coils' k-space, on the same mirrored mask.
                maps, kspace = outputs["maps"], outputs.get("kspace", kspace)
                if maps.shape[-3] == measured["kspace_measured"].shape[-3]:
                    measured["sensitivity_maps"] = maps
            else:
                image = one_image(solver.meta, outputs, maps)
        if (per_coil := _PER_COIL_INPUT.get(self.reads)) is not None:
            return complex_to_channel_stacked(per_coil(kspace)), measured
        if image is None:
            image = combine_coils(ifft2c(kspace), maps)
        if not image.is_complex():
            raise ValueError(
                "physics.solvers: no coil maps reach the combination of the network's input; "
                "declare data.coil_maps_root or a coil_maps solver."
            )
        return complex_to_channel_stacked(image[:, None]), measured


def _own(solver: Any, arrays: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor] | None:
    """Those of the batch's ``arrays`` that ``solver`` reads."""
    reads = {*solver.meta["arrays"], *post_solve_arrays(solver.drift_order)}
    return {n: v for n, v in arrays.items() if n in reads} or None


def _same_coils(kspace: torch.Tensor, maps: torch.Tensor | None) -> None:
    if maps is not None and maps.shape[-3] != kspace.shape[-3]:
        raise ValueError(
            f"physics.solvers: k-space of {kspace.shape[-3]} coils and maps of {maps.shape[-3]}."
        )
