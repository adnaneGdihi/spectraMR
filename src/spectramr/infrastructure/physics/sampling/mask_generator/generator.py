"""The static, timestep-free mask generator."""

from typing import Any

import torch

from ..mask_type import MaskType
from ..native_spec import masks
from . import native_lines, pdf, poisson_backend, sle, trajectory_raster


class MaskGenerator:
    """Central utility for generating sampling masks with reproducible seeds.

    Now consolidated into sampling.py to serve as the unified source of truth for all mask logic.
    """

    def __init__(self, seed: int | None = None):
        """Initialize mask generator with optional seed for reproducibility.

        ``seed`` is stored and used to build *local* RNGs
        (``np.random.RandomState(self.seed)`` / ``torch.Generator().manual_seed``)
        inside the generation methods — so reproducibility does NOT depend on
        the process-global RNG state. Reseeding the global ``random`` /
        ``numpy`` / ``torch`` generators here (the old behaviour) clobbered
        dataloader-shuffle / dropout entropy on every construction; since
        ``MaskGenerator(seed=epoch)`` is built inside the per-step loss path of
        SSL pretraining, that froze the global RNG to ``epoch`` every step
        (audit 2026-06, pitfall: determinism via initialize_accelerator, not
        ad-hoc global reseeds). The global reseed is removed; per-call masks stay
        reproducible via ``self.seed``.
        """
        self.seed = seed

    trajectory_bin_indices = staticmethod(trajectory_raster.trajectory_bin_indices)
    variable_density_poisson_disc = staticmethod(poisson_backend.variable_density_poisson_disc)
    _rasterize_trajectory = trajectory_raster._rasterize_trajectory

    def generate_mask(
        self,
        mask_type: str | MaskType,
        shape: tuple[int, ...],
        acceleration_factor: float = 2.0,
        **kwargs,
    ) -> torch.Tensor:
        """Generate sampling mask.

        Args:
            mask_type: Type of mask to generate
            shape: Shape of the mask (height, width) or (height, width, coils)
            acceleration_factor: Undersampling factor
            **kwargs: Additional parameters for specific mask types

        Returns:
            Binary mask tensor

        .. mermaid::

            flowchart TD
                Start[generate_mask] --> CheckType{MaskType?}
                CheckType -->|UNIFORM/CARTESIAN| Cartesian[Cartesian Lines]
                CheckType -->|VARIABLE_DENSITY| VarDensity[Variable Density]
                CheckType -->|RADIAL| Radial[Radial Trajectory]
                CheckType -->|SPIRAL| Spiral[Spiral Trajectory]
                CheckType -->|GAUSSIAN| Gaussian[Gaussian PDF]

                Cartesian --> ACS{Center Fraction?}
                VarDensity --> PDF[Generate PDF]
                Radial --> Traj[TrajectoryFactory]
                Spiral --> Traj

                ACS -->|Yes| SampleCenter
                ACS -->|No| SampleOuter

                PDF --> Sample[Weighted Random Sample]
                Traj --> Raster[Rasterize to Grid]

                SampleCenter --> Output
                SampleOuter --> Output
                Sample --> Output
                Raster --> Output
        """
        if isinstance(mask_type, str):
            mask_type = MaskType(mask_type)

        if mask_type in native_lines.LINE_MASK_TYPES:
            return native_lines.line_mask(mask_type, shape, acceleration_factor, self.seed, **kwargs)
        if mask_type in (MaskType.RADIAL, MaskType.SPIRAL):
            return self._native_trajectory_mask(mask_type.value, shape, acceleration_factor, **kwargs)
        if mask_type == MaskType.SLE_KAPPA:
            return self._generate_sle_kappa(shape, acceleration_factor, **kwargs)
        raise ValueError(f"Unknown mask type: {mask_type}")

    def _native_trajectory_mask(
        self, kind: str, shape: tuple[int, ...], acceleration_factor: float, **kwargs
    ) -> torch.Tensor:
        """``masks.static_mask`` of the plane, broadcast over a leading channel axis."""
        golden = bool(kwargs.get("golden_angle", False))
        plane = masks.static_mask(kind, shape, acceleration_factor, golden_angle=golden)
        return plane.expand(shape[0], -1, -1).contiguous() if len(shape) == 3 else plane

    _generate_sle_kappa = sle._generate_sle_kappa
    get_variable_density_pdf = staticmethod(pdf.get_variable_density_pdf)

    def get_mask_properties(self, mask: torch.Tensor) -> dict[str, Any]:
        """Get properties of a sampling mask."""
        mask_sum = mask.sum().item()
        total_elements = mask.numel()

        acceleration_factor = float("inf") if mask_sum == 0 else total_elements / mask_sum

        properties = {
            "shape": mask.shape,
            "acceleration_factor": acceleration_factor,
            "sampling_ratio": mask_sum / total_elements,
            "center_sampled": self._is_center_sampled(mask),
        }
        return properties

    def _is_center_sampled(self, mask: torch.Tensor) -> bool:
        """Check if center region is properly sampled."""
        height, width = mask.shape[:2]
        center_y, center_x = height // 2, width // 2
        center_radius = min(8, min(height, width) // 4)

        y_indices, x_indices = torch.meshgrid(
            torch.arange(height),
            torch.arange(width),
            indexing="ij",
        )
        distances = torch.sqrt(
            (y_indices - center_y) ** 2 + (x_indices - center_x) ** 2,
        )
        center_mask = distances <= center_radius

        return (mask * center_mask).sum().item() > 0

    def generate_mask_4d(
        self,
        mask_type: str | MaskType,
        shape_4d: tuple[int, int, int, int],
        acceleration_factor: float = 2.0,
        *,
        per_timepoint: bool = False,
        device: torch.device | str | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Generate a 4-D Cartesian mask of shape ``(T, S, H, W)``.

        Extension of :meth:`generate_mask` for spatiotemporal fMRI / MRF
        cohorts (audit_plan_novel_fmri.md fMRI §1 / MRF §1).

        Args:
            mask_type: Any value accepted by :meth:`generate_mask`.
            shape_4d: ``(n_time, n_slice, H, W)``.
            acceleration_factor: Per-(T, S) acceleration.
            per_timepoint: When ``True`` re-draws the in-plane mask
                independently per ``(t, s)`` (breaks temporal aliasing);
                when ``False`` (default) shares the same in-plane mask
                across the full 4-D volume.
            device: Optional output device.
            **kwargs: Passed through to :meth:`generate_mask`.

        Returns:
            Boolean tensor of shape ``(T, S, H, W)``.
        """
        n_time, n_slice, H, W = shape_4d
        if n_time < 1 or n_slice < 1:
            raise ValueError(f"shape_4d must have positive T and S, got {shape_4d}")
        if per_timepoint:
            slabs = []
            for _ in range(n_time):
                inner = []
                for _ in range(n_slice):
                    inner.append(
                        self.generate_mask(
                            mask_type=mask_type,
                            shape=(H, W),
                            acceleration_factor=acceleration_factor,
                            **kwargs,
                        )
                    )
                slabs.append(torch.stack(inner, dim=0))
            mask = torch.stack(slabs, dim=0)
        else:
            base = self.generate_mask(
                mask_type=mask_type,
                shape=(H, W),
                acceleration_factor=acceleration_factor,
                **kwargs,
            )
            mask = base.unsqueeze(0).unsqueeze(0).expand(n_time, n_slice, H, W).contiguous()
        return mask.to(device) if device is not None else mask
