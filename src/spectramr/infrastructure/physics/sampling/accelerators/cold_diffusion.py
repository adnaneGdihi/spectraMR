"""The wrapper every caller sees: dispatch, nesting enforcement and the timestep contract."""

import logging
from typing import Any

import torch

from spectramr.infrastructure.physics.bounded_cache import BoundedLRUCache
from spectramr.infrastructure.physics.line_axis import line_axis_for

from ..kwarg_vocabulary import _reject_unknown_accelerator_kwargs
from ..native_cascade import build_cascade
from ..native_spec import is_native
from ..registry import _ACCELERATOR_REGISTRY, _resolve_accelerator_cls
from . import first_drop

logger = logging.getLogger(__name__)


class ColdDiffusionAccelerator:
    """Primary entry point that instantiates a configured accelerator."""

    def __init__(
        self,
        num_timesteps: int,
        acceleration_type: str = "variable_density",
        enforce_nested: bool = False,
        nested_tolerance: float = 0.5,
        **kwargs: Any,
    ):
        """Wrap a concrete accelerator, optionally enforcing nested sampling.

        Args:
            num_timesteps: Diffusion horizon.
            acceleration_type: Key into the accelerator registry.
            enforce_nested: When True, coerce the cascade so that
                ``M_{t+1} subset-of M_t`` holds for every timestep. Cold
                diffusion's forward process assumes k-space is only ever
                removed as ``t`` grows; several families violate that by
                re-drawing their pattern per timestep instead of truncating one
                ranking (radial, spiral and multi_mask most severely). Defaults
                to False so existing runs are byte-identical.
            nested_tolerance: Minimum share of the family's OWN raw draw at each
                timestep that the coerced mask must retain before this raises.
                Coercion can only remove samples, so a family that re-draws
                heavily collapses towards the ACS; failing loudly beats training
                on a cascade that silently lost most of its k-space.

                The denominator is the raw draw, deliberately -- NOT the
                continuous ``1 / declared_R``. Cartesian families quantise in
                whole k-space lines and so can never match a continuous target
                exactly; measuring against it made this guard fire on sub-line
                rounding and left ``nested_tolerance=1.0`` unsatisfiable even for
                a family that nests perfectly. Against the raw draw, 1.0 is the
                meaningful strict setting: "enforcement must be a no-op".
                Whether the family's raw draw honours its declared R is a
                separate question, answered by
                ``KSpaceUndersamplingProcess.declared_ladder_defects``.

        Raises:
            ValueError: If ``acceleration_type`` is unknown, or if
                ``enforce_nested`` collapses the cascade below
                ``nested_tolerance``.
        """
        self.num_timesteps = num_timesteps
        self.acceleration_type = acceleration_type
        self.enforce_nested = bool(enforce_nested)
        if not 0.0 < float(nested_tolerance) <= 1.0:
            raise ValueError(f"nested_tolerance must lie in (0, 1], got {nested_tolerance!r}.")
        self.nested_tolerance = float(nested_tolerance)
        # (shape, device, seed) -> per-bin first timestep at which the raw
        # cascade drops the bin. ``M_t = first_drop > t`` is then nested by
        # construction, and costs one int16 map rather than T masks.
        # Bounded for the same reason as ``DensityNestedKSpaceAccelerator``'s
        # ranking memo: the key carries ``seed``. Enforcement is currently switched
        # off on the seed-mutating path, so this one does not grow today -- it is
        # bounded so that re-enabling it cannot reintroduce the leak silently.
        self._nested_cache: BoundedLRUCache[tuple[Any, ...], torch.Tensor] = BoundedLRUCache()
        # Native families: (shape, device, seed, nesting) -> the whole ``[T, 1, H, W]`` cascade.
        self._cascades: BoundedLRUCache[tuple[Any, ...], torch.Tensor] = BoundedLRUCache()

        try:
            registry_entry = _ACCELERATOR_REGISTRY[acceleration_type]
        except KeyError as exc:
            available = ", ".join(sorted(_ACCELERATOR_REGISTRY))
            msg = f"Unknown acceleration type: {acceleration_type}. Available types: {available}"
            raise ValueError(msg) from exc

        # Direct class, ``{"class": ...}`` registration and lazy import paths all resolve
        # through the one owner, which ``_accelerator_kwarg_vocabulary`` also uses.
        accelerator_cls = _resolve_accelerator_cls(registry_entry, acceleration_type)

        # [LOGGING] Trace object creation parameters as requested
        logger.info(
            f"Creating Accelerator: {getattr(accelerator_cls, '__name__', str(accelerator_cls))} "
            f"| Timesteps: {num_timesteps} | Params: {kwargs}"
        )

        # ``phase``/``readout`` name a physical axis, so they resolve through the
        # arm's declared phase-encode axis. The axis is consumed whether
        # or not a direction was declared: every family would swallow it.
        phase_encode_axis = kwargs.pop("phase_encode_axis", None)
        if "mask_direction" in kwargs:
            direction = kwargs.pop("mask_direction")
            resolved_axis = line_axis_for(direction, phase_encode_axis)
            declared_axis = kwargs.get("line_axis")
            if declared_axis is not None and declared_axis != resolved_axis:
                raise ValueError(
                    f"mask_direction={direction!r} resolves to line_axis={resolved_axis!r} "
                    f"but line_axis={declared_axis!r} was also passed; declare one."
                )
            kwargs["line_axis"] = resolved_axis

        # [COMPATIBILITY] Map 'schedule_type' to 'acceleration_schedule' if present
        # If schedule_type is explicitly provided (not None), use it instead of acceleration_schedule
        if "schedule_type" in kwargs:
            schedule_type_value = kwargs.pop("schedule_type")
            if schedule_type_value is not None:
                # schedule_type takes priority over the default acceleration_schedule
                kwargs["acceleration_schedule"] = schedule_type_value

        # Last gate before dispatch, and deliberately AFTER the two alias mappings above
        # so a translated spelling is judged on the name that actually arrives.
        _reject_unknown_accelerator_kwargs(accelerator_cls, kwargs)

        self.accelerator = accelerator_cls(
            num_timesteps=num_timesteps,
            **kwargs,
        )

    @property
    def seed(self) -> int | None:
        """Get seed from underlying accelerator."""
        return getattr(self.accelerator, "seed", None)

    _first_drop_map = first_drop._first_drop_map

    @property
    def native(self) -> bool:
        """Whether the wrapped family draws through ``spectramr_io.masks``."""
        return is_native(self.accelerator)

    def cascade_table(self, image_shape: tuple[int, int], device: torch.device) -> torch.Tensor:
        """``[T, 1, H, W]`` bool cascade at the accelerator's live seed, built once per key."""
        shape = (int(image_shape[0]), int(image_shape[1]))
        key = (*shape, str(device), self.seed, self.enforce_nested, self.nested_tolerance)
        table = self._cascades.get(key)
        if table is None:
            table = build_cascade(
                self.accelerator,
                shape,
                device,
                enforce_nested=self.enforce_nested,
                nested_tolerance=self.nested_tolerance,
            )
            self._cascades[key] = table
        return table

    def get_acceleration_mask(
        self,
        kspace_shape: tuple[int, ...],
        timestep: int,
        device: torch.device = torch.device("cpu"),  # noqa: B008
    ) -> torch.Tensor:
        """Get acceleration mask for cold diffusion timestep."""
        channels = kspace_shape[0] if len(kspace_shape) == 3 else 1
        if self.native:
            table = self.cascade_table((kspace_shape[-2], kspace_shape[-1]), device)
            if not 0 <= int(timestep) < self.num_timesteps:
                raise ValueError(
                    f"timestep {int(timestep)} is outside the schedule [0, {self.num_timesteps})."
                )
            return table[int(timestep)].expand(channels, -1, -1).contiguous()
        if not self.enforce_nested:
            return self.accelerator.get_acceleration_mask(kspace_shape, timestep, device=device)

        # ``_generate_batch_masks_dynamic`` mutates the inner seed per sample to
        # vary the PATTERN at a fixed acceleration. A cascade built for one seed
        # says nothing about another, and rebuilding per sample would cost T mask
        # evaluations per item, so enforcement deliberately applies to the
        # fixed-seed cascade only -- which is the path the reverse trajectory and
        # validation walk, and the only place nesting has to hold.
        first_drop = self._first_drop_map(kspace_shape, device)
        mask = (first_drop > int(timestep)).unsqueeze(0)
        if channels > 1:
            mask = mask.expand(channels, -1, -1)
        return mask

    def get_acceleration_factor(self, timestep: int) -> float:
        """Get acceleration factor for given timestep."""
        return self.accelerator.get_acceleration_factor(timestep)

    def timestep_for_acceleration(self, acceleration: float) -> int:
        """Delegate the schedule-aware inverse to the wrapped accelerator.

        See :meth:`KSpaceAccelerator.timestep_for_acceleration`. The
        validation cascade in ``infrastructure/training/strategies/diffusion.py``
        resolves the wrapped ``ColdDiffusionAccelerator`` through the strategy's
        ``KSpaceMaskGenerator`` and calls this method to pick a timestep
        whose mask realises the requested ``acceleration`` under the YAML's
        ``acceleration.schedule_type``.
        """
        return self.accelerator.timestep_for_acceleration(acceleration)

    def apply_acceleration(
        self,
        kspace: torch.Tensor,
        timestep: int,
        device: torch.device = torch.device("cpu"),  # noqa: B008
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply acceleration to k-space data.

        Args:
            kspace: Full k-space data
            timestep: Current diffusion timestep
            device: Target device

        Returns:
            Tuple of (accelerated_kspace, mask)

        """
        if kspace.dim() not in (3, 4):
            raise ValueError(f"Unsupported k-space dimensions: {kspace.shape}")
        mask = self.get_acceleration_mask(kspace.shape[-2:], timestep, device)

        # Clone the fully sampled k-space and apply mask in-place
        accelerated_kspace = kspace.clone()
        if kspace.dim() == 3:  # (channels, height, width)
            accelerated_kspace.masked_fill_(~mask, 0)
        elif kspace.dim() == 4:  # (batch, channels, height, width)
            accelerated_kspace.masked_fill_(~mask.unsqueeze(0), 0)
        else:
            raise ValueError(f"Unsupported k-space dimensions: {kspace.shape}")

        return accelerated_kspace, mask
