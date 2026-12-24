r"""Parameter-free reconstruction by a named ``spectramr_io`` solver.

``model.model_kwargs`` holds ``method`` and ``solver_params``. The methods and what each takes,
needs and returns are the ``spectramr_io.solvers`` table; none is copied here. The model takes
linear k-space and the acquisition (``reads_acquisition``) and returns the image or the coils'
k-space, real/imag interleaved, or the method's named maps. The tensors' device picks the backend.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.core.acquired_lines import acquired_windows
from spectramr.models.generators import classical_recon_noncartesian as samples
from spectramr.models.generators import classical_recon_volumes as volumes
from spectramr.models.generators.classical_recon_frames import (
    BASIS,
    TemporalBasis,
    is_series,
    solve_series,
)
from spectramr.models.generators.classical_recon_health import SolveTally, solver_record
from spectramr.models.generators.classical_recon_inputs import (
    grid_multiple,
    measured_mask,
    plane_inputs,
    schema_parameters,
    solve_in_windows,
    solver_data,
)
from spectramr.models.generators.classical_recon_outputs import (
    delivered,
    expected_out_channels,
    refuse_undeliverable,
    required_arrays,
    returns_maps,
)
from spectramr.models.generators.classical_recon_scan import with_scan_parameters
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.branch_knobs import (
    KwargRefusal,
)
from spectramr.models.interfaces.bottleneck import in_held_out_scoring, in_scored_call
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

try:
    import spectramr_io
    from spectramr_io import solvers

    HAVE_SOLVERS = True
except ImportError:
    HAVE_SOLVERS = False

__all__ = [
    "HAVE_SOLVERS",
    "ClassicalRecon",
    "required_arrays",
    "solver_meta",
]

logger = logging.getLogger(__name__)

_ABSENT = "the installed spectramr_io has no `solvers` module; install a build that ships it."


def solver_meta(method: object) -> dict[str, Any]:
    """The ``spectramr_io`` description of ``method``; raises on an unknown one."""
    if not HAVE_SOLVERS:
        raise ImportError(f"classical_recon: {_ABSENT}")
    if method not in solvers.list_solvers():
        raise ValueError(
            f"classical_recon: unknown method {method!r} in the installed spectramr_io "
            f"{spectramr_io.__version__}; a method newer than this build needs a newer one. Set "
            f"model.model_kwargs.method to one of {solvers.list_solvers()}."
        )
    return solvers.solver_meta(method)


def _resolved_parameters(
    meta: Mapping[str, Any], params: Mapping[str, Any], weighted: bool = False
) -> dict[str, Any]:
    """Every parameter of the method of ``meta``, resolved; raises on a bad one."""
    refuse_undeliverable(meta, params)
    # By name against the row first: ``check`` would also take its call options.
    declared = schema_parameters(meta, params)
    if meta["coupled"]:
        # A shape check would need the axis length, which only the data knows.
        return declared
    inputs = (
        samples.check_inputs(weighted) if samples.off_grid(meta) else plane_inputs(meta, params)
    )
    return solvers.check(meta["name"], **inputs, **params)["parameters"]


@register_model(
    name="classical_recon",
    training_mode="reconstruction",
    spatial_dims=(2, 3),  # 3 for a method that solves a volume
    # By method: linear k-space, or for an image method its series.
    input_domain=("kspace", "image"),
    output_domain="image",
    accepts_complex=False,
    expects_real_imag_interleaved=True,
    requires_paired_data=False,
)
class ClassicalRecon(nn.Module, IGenerator):
    """A ``spectramr_io`` solver in the generator's seat.

    Args:
        in_channels: 2 per coil (real/imag interleaved k-space).
        out_channels: ``in_channels`` for a coil-resolved method, 2 for an image, for a fit
            the number of target maps.
        method: a ``spectramr_io.solvers`` name.
        solver_params: that method's own parameters; unset ones take its defaults.
        temporal_basis: ``{kind, components}`` for a method that reads a ``basis``.
        density_weights: hand an off-grid method the loader's density weights.
        field_geometry: the builder's, from ``data.quantitative``; never a YAML key.
        scan_values: the builder's, from ``data.acquisition_metadata``; never a YAML key.
    """

    parameter_free: ClassVar[bool] = True
    #: The reconstruction strategy hands such a model the batch's mask and coil maps.
    reads_acquisition: ClassVar[bool] = True
    #: The synthetic Tier-2 batch carries no mask or maps, so there is nothing to solve.
    synthetic_forward_probe_skip: ClassVar[frozenset[str]] = frozenset({"forward"})

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        *,
        method: str,
        solver_params: Mapping[str, Any] | None = None,
        temporal_basis: Mapping[str, Any] | None = None,
        phase_rad_per_ppm: float | None = None,
        magnitude_weights: bool = False,
        density_weights: bool = False,
        field_geometry: Mapping[str, float] | None = None,
        scan_values: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        meta = solver_meta(method)
        expected = expected_out_channels(meta, in_channels)
        if expected is not None and out_channels != expected:
            raise ValueError(
                f"classical_recon: {method!r} returns {meta['output_domain']}: out_channels "
                f"must be {expected}, got {out_channels}."
            )
        self.method = method
        self.meta = meta
        self.returns_maps = returns_maps(meta)
        self.phase_scale, weighted = volumes.volume_options(
            meta, phase_rad_per_ppm, magnitude_weights
        )
        #: The arrays a strategy collects from their owners for this method.
        self.array_names = (*(n for n in required_arrays(meta) if n != BASIS), *weighted)
        self.basis = TemporalBasis.declared(temporal_basis, meta)
        params = with_scan_parameters(meta, solver_params or {}, scan_values)
        self.params = volumes.with_field_geometry(meta, params, field_geometry)
        self.density_weights = samples.density_weighted(meta, density_weights)
        self.resolved = _resolved_parameters(meta, self.params, self.density_weights)
        self._announced = False
        self._tally = SolveTally()

    def clear_solve_report(self) -> None:
        """Drop the counts a pass that never reported left behind."""
        self._tally.clear()

    def take_solve_report(self) -> dict[str, float]:
        """The solves since the last call, counted by status and quality check."""
        return self._tally.report()

    @staticmethod
    def model_kwarg_refusals(
        model_kwargs: Mapping[str, Any], *, out_channels: int | None
    ) -> list[KwargRefusal]:
        """Why the constructor refuses its keywords, for the audit."""
        options = ("phase_rad_per_ppm", "magnitude_weights", "density_weights")
        try:
            meta = solver_meta(model_kwargs.get("method"))
            params = model_kwargs.get("solver_params") or {}
            params = with_scan_parameters(meta, params, model_kwargs.get("scan_values"))
            geometry = model_kwargs.get("field_geometry")
            weighted = samples.density_weighted(meta, model_kwargs.get("density_weights", False))
            params = volumes.with_field_geometry(meta, params, geometry)
            _resolved_parameters(meta, params, weighted)
            TemporalBasis.declared(model_kwargs.get("temporal_basis"), meta)
            volumes.volume_options(
                meta,
                model_kwargs.get("phase_rad_per_ppm"),
                model_kwargs.get("magnitude_weights", False),
            )
        except (ImportError, TypeError, ValueError) as exc:
            keys = ("method", "solver_params", "temporal_basis", *options)
            return [KwargRefusal(keys, str(exc))]
        return []

    @property
    def solver_record(self) -> dict[str, Any]:
        """What the run solved, stamped into provenance."""
        return solver_record(self, spectramr_io.__version__)

    def reconstruct(
        self,
        kspace: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        maps: torch.Tensor | None = None,
        arrays: Mapping[str, torch.Tensor] | None = None,
        weights: torch.Tensor | None = None,
    ) -> Any:
        """``SolveResult`` for complex ``kspace (..., C, H, W)``; extra leading dims pass through."""
        ran: dict[str, Any] = {}
        result = solvers.solve(
            self.method,
            kspace,
            mask=mask,
            maps=None if maps is None else maps.to(torch.complex64),
            arrays=arrays,
            weights=weights,
            provenance=ran,
            **self.params,
        )
        # The scored forward only: the image capture and held-out levels solve the items again.
        if not self.training and in_scored_call() and not in_held_out_scoring():
            self._tally.add(result)
        if not self._announced:
            self._announced = True
            logger.info(
                "[classical_recon] spectramr_io.solvers %r ran: backends=%s",
                self.method,
                ran.get("backends"),
            )
        return result

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        sensitivity_maps: torch.Tensor | None = None,
        k_trajectory: torch.Tensor | None = None,
        dcf: torch.Tensor | None = None,
        solver_arrays: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Linear k-space ``[B, ..., 2C, H, W]`` real (``C`` if complex), or for an image
        method its series ``[B, ..., H, W]``, to the method's result.

        A series ``[B, C, E, T, H, W]`` gives complex images ``[B, E, T, H, W]``, else an image
        method ``[B, ..., 2, H, W]``, a coil-resolved one the k-space ``[B, ..., 2C, H, W]``
        and a fit its outputs by name, a volume's from ``[B, 1, H, W, D]``. An off-grid method
        takes complex samples ``[B, C, M]`` with ``k_trajectory`` ``[B, 2, M]``.
        """
        # DataParallel's threads do not inherit the context that marks the scored forward.
        if getattr(self, "_is_replica", False):
            raise ValueError("classical_recon: 'dp' is not supported; use 'none'.")
        if samples.off_grid(self.meta):
            outputs = samples.solve_samples(self, x, sensitivity_maps, k_trajectory, dcf)
            return delivered(outputs, self.meta, sensitivity_maps)
        if k_trajectory is not None or dcf is not None:
            raise ValueError(
                f"classical_recon: {self.method!r} is Cartesian and was handed a trajectory or "
                "density weights."
            )
        if is_series(x):
            return solve_series(self, x, mask, sensitivity_maps, meta=self.meta)
        if volumes.solves_volume(self.meta):
            return volumes.solve_volume(self, x, mask, solver_arrays)
        takes = {*self.meta["required"], *self.meta["optional"]}
        data = solver_data(x, self.meta)
        maps = sensitivity_maps if "maps" in takes else None
        # The batch's mask is the sampling mask, never an object region.
        if "mask" not in takes or volumes.mask_is_region(self.meta):
            mask = None
        if self.basis is not None:
            columns = self.basis.columns(data.shape[-4], data.device)
            solver_arrays = {**(solver_arrays or {}), BASIS: columns}
        windows = None
        if mask is not None and self.meta["input_domain"] == "kspace":
            mask, bins = measured_mask(data, mask)
            if self.meta["output_domain"] == "kspace":
                windows = acquired_windows(bins)
        if windows is None:
            outputs = self.reconstruct(data, mask=mask, maps=maps, arrays=solver_arrays).outputs
        else:
            multiple = grid_multiple(self.resolved)
            solved = solve_in_windows(self.reconstruct, data, mask, windows, multiple)
            outputs = {"kspace": solved}
        return delivered(outputs, self.meta, sensitivity_maps)
