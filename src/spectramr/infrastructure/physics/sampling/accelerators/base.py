"""The abstract k-space accelerator: construction, schedule and mask contract."""

from abc import ABC, abstractmethod
from typing import Any

import torch

from .. import center_floor, schedule, timestep_inverse
from ..constants import MAX_ACCELERATION
from ..schedule import _SUPPORTED_SCHEDULES, _schedule_name
from . import budget


class KSpaceAccelerator(ABC):
    """Abstract base class for k-space acceleration patterns."""

    #: Every rung truncates one fixed ranking, so ``M_{t+1} ⊆ M_t`` at any size without
    #: ``enforce_nested``. Read through :func:`family_nests_by_construction`.
    nested_by_construction: bool = False
    #: The family keeps a fixed core only under a declared ``min_center_fraction``. Read
    #: through :func:`accelerator_core_kind`.
    core_needs_floor: bool = False

    def _require_core_floor(self) -> None:
        if self.min_center_fraction is None:
            raise NotImplementedError(
                f"{type(self).__name__} declares no guaranteed ACS core without a declared "
                "undersampling.min_center_fraction."
            )

    def guaranteed_core_lines(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        """``[N]`` bool lines every mask of this family keeps, at every rung and any seed.

        A family overrides this only when it can state such a core; the base declares none.
        """
        raise NotImplementedError(f"{type(self).__name__} declares no guaranteed ACS core.")

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        acceleration_schedule: str = "linear",
        schedule_power: float = 2.0,
        **kwargs: Any,
    ):
        if num_timesteps <= 0:
            msg = "num_timesteps must be a positive integer"
            raise ValueError(msg)
        limit = self.max_supported_acceleration
        if limit is not None and max_acceleration > limit:
            family = getattr(self, "native_family", type(self).__name__)
            raise ValueError(
                f"{family} supports at most R={limit:g} (got max_acceleration="
                f"{max_acceleration:g}); declare max_acceleration <= {limit:g}."
            )
        self.num_timesteps = num_timesteps
        self.max_acceleration = max(1.0, max_acceleration)
        # Normalised to the plain string value and validated HERE rather than at
        # first use: an unsupported schedule is a config error, and surfacing it
        # when the accelerator is built puts it inside `spectramr audit` instead of
        # a few thousand steps into a run (non-negotiable #3 -- an unknown
        # registered-option value raises, it never degrades to a default).
        self.acceleration_schedule = _schedule_name(acceleration_schedule)
        if self.acceleration_schedule not in _SUPPORTED_SCHEDULES:
            msg = (
                f"unknown acceleration_schedule {self.acceleration_schedule!r}. "
                f"Supported: {', '.join(sorted(_SUPPORTED_SCHEDULES))}."
            )
            raise ValueError(msg)
        self.schedule_power = schedule_power
        # Track whether the user explicitly provided acceleration_range.
        # The auto-default [1.0, max_acceleration] silently overrode
        # base_acceleration in the step schedule (returned 1.0 for
        # ratio<0.5 instead of the user's base, e.g., 2.0). Distinguishing
        # explicit vs default lets ``get_acceleration_factor`` route to
        # the base/max binary fallback when no range was declared.
        self._acceleration_range_explicit = "acceleration_range" in kwargs
        self.acceleration_range = kwargs.get("acceleration_range", [1.0, self.max_acceleration])
        # Declared on the base because ``_ensure_sample_budget`` reads it. Every
        # concrete accelerator that randomises overwrites it in its own __init__;
        # the trajectory families leave it None.
        self.seed: int | None = kwargs.get("seed")
        # Likewise for the acceleration floor. ``get_acceleration_factor`` reads it
        # as ``getattr(self, "base_acceleration", 1.0)``, and only two of sixteen
        # accelerators ever stored it -- so for the other fourteen the configured
        # value was swallowed by **kwargs and silently replaced by 1.0, making
        # ``base_acceleration: 4`` mean "fully sampled at t=0".
        # Subclasses that declare it as a named parameter still assign it after
        # this, with the same clamp, so their behaviour is unchanged.
        # FractionalVariableDensityAccelerator exposes ``base_acceleration`` as a
        # read-only property aliasing ``min_acceleration``; that is deliberate, so
        # do not clobber it.
        if not isinstance(getattr(type(self), "base_acceleration", None), property):
            self.base_acceleration: float = max(1.0, float(kwargs.get("base_acceleration", 1.0)))
        # Likewise the ACS floor; ``None`` means "not declared", read as "ACS does not shrink".
        if "min_center_fraction" not in vars(self):
            self.min_center_fraction: float | None = kwargs.get("min_center_fraction")
        # The one place a declared floor is checked against the tightest budget, so
        # the answer cannot depend on which family the arm picked.
        self._validate_center_floor(self.max_acceleration)

    _guaranteed_core_fraction = center_floor._guaranteed_core_fraction

    _validate_center_floor = center_floor._validate_center_floor

    #: Whether ``_ensure_sample_budget`` may add or drop samples to hit the exact
    #: point budget. Geometric trajectories (radial, spiral) and the contiguous
    #: partial-Fourier block define their own support and must not be topped up:
    #: doing so would put samples off-trajectory. Set False in those subclasses
    #: rather than isinstance-checking them from the base (open/closed).
    enforces_sample_budget: bool = True

    #: False for a family whose support is one fixed block (partial Fourier): the acquired-line
    #: budget has no ladder to scale, so the process neither ranks nor refuses it.
    acquired_line_budget: bool = True

    #: The highest R the family can realise; a higher ``max_acceleration`` raises at build.
    max_supported_acceleration: float | None = None

    #: Kwargs the family cannot draw without. Read through :func:`family_required_kwargs`.
    required_kwargs: tuple[str, ...] = ()

    def _make_generator(self, device: torch.device, timestep: int) -> torch.Generator | None:
        """Create a timestep-INVARIANT RNG for mask generation.

        The seed deliberately does not include ``timestep``: cold diffusion needs
        the nested property ``M_{t+1} subset-of M_t``, and re-seeding per timestep
        makes lines twinkle in and out between adjacent steps instead of being
        truncated from one fixed ranking.

        Args:
            device: Device the generator draws on.
            timestep: Accepted and ignored; kept so subclasses can override with
                a timestep-dependent policy if one is ever justified.

        Returns:
            A seeded generator, or None when the accelerator has no seed (callers
            then fall back to the global RNG).
        """
        if self.seed is None:
            return None
        gen = torch.Generator(device=device)
        gen.manual_seed(self.seed)
        return gen

    @abstractmethod
    def get_acceleration_mask(
        self,
        kspace_shape: tuple[int, ...],
        timestep: int,
        device: torch.device = torch.device("cpu"),  # noqa: B008
    ) -> torch.Tensor:
        """Generate acceleration mask for given timestep.

        Args:
            kspace_shape: Shape of k-space data (height, width) or
                (channels, height, width)
            timestep: Current diffusion timestep (0 to num_timesteps-1)
            device: Target device for the mask

        Returns:
            Binary mask tensor of rank 3, ``(channels, height, width)``, where True
            indicates a sampled point. **The returned rank is always 3, whatever the
            rank of ``kspace_shape``** -- a 2-tuple yields ``(1, height, width)``, not
            ``(height, width)``.

        The rank is part of the contract because consumers index it. It used to be
        left unstated, and the two family groups then disagreed: every Cartesian
        family allocated ``(channels, H, W)`` unconditionally, while the trajectory
        families returned ``MaskGenerator._rasterize_trajectory`` verbatim, which
        drops to ``(H, W)`` for a 2-tuple shape. ``ColdDiffusionAccelerator.
        _first_drop_map`` took ``[0]`` of the result, so for a trajectory family under
        a 2-tuple that selected k-space ROW 0 and broadcast it -- turning a declared
        R=7.8 mask into R=128 with every row identical. Subclasses must therefore
        normalise before returning; :meth:`_as_channelled` does it in one call.
        """

    @staticmethod
    def _unpack_shape(kspace_shape: tuple[int, ...]) -> tuple[int, int, int]:
        if len(kspace_shape) == 2:
            height, width = kspace_shape
            channels = 1
        elif len(kspace_shape) == 3:
            channels, height, width = kspace_shape
        else:
            msg = f"Unsupported k-space shape: {kspace_shape}"
            raise ValueError(msg)
        return channels, height, width

    @staticmethod
    def _as_channelled(mask: torch.Tensor, channels: int) -> torch.Tensor:
        """Normalise a mask to the rank-3 ``(channels, H, W)`` return contract.

        The trajectory families build their mask through
        :meth:`MaskGenerator._rasterize_trajectory`, which mirrors the rank of the
        shape it was handed and so returns ``(H, W)`` for a 2-tuple. Every consumer
        that indexes the result -- ``_first_drop_map`` most consequently -- reads
        that as a channel axis and silently takes a single k-space row. Normalising
        here rather than at each consumer keeps the fix at the contract boundary:
        a family that forgets to call this is caught by the rank check in
        :meth:`ColdDiffusionAccelerator._first_drop_map` instead of producing a
        plausible-looking mask at the wrong acceleration.

        Args:
            mask: A ``(H, W)`` or ``(C, H, W)`` boolean mask.
            channels: The channel count the caller's ``kspace_shape`` declared.

        Returns:
            The mask as ``(channels, H, W)``.
        """
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        if mask.dim() != 3:
            msg = f"acceleration mask must be rank 2 or 3, got shape {tuple(mask.shape)}"
            raise ValueError(msg)
        if mask.shape[0] == channels:
            return mask
        if mask.shape[0] == 1:
            # ``.contiguous()`` because callers write into the result (the ACS patch
            # below does); an expanded view aliases one row of memory per channel and
            # an in-place write to it raises.
            return mask.expand(channels, -1, -1).contiguous()
        msg = (
            f"acceleration mask has {mask.shape[0]} channels but the k-space shape "
            f"declared {channels}"
        )
        raise ValueError(msg)

    _clamp_timestep = schedule._clamp_timestep

    _normalized_progress = schedule._normalized_progress

    get_acceleration_factor = schedule.get_acceleration_factor

    timestep_for_acceleration = timestep_inverse.timestep_for_acceleration

    _target_sampling_fraction = schedule._target_sampling_fraction

    _apply_center_patch = staticmethod(budget._apply_center_patch)

    _ensure_sample_budget = budget._ensure_sample_budget
