"""The first timestep at which each k-space point leaves the mask."""

import logging

import torch

logger = logging.getLogger(__name__)


def _first_drop_map(
    self,
    kspace_shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """First timestep at which the raw cascade drops each k-space bin.

    Building this once costs ``num_timesteps`` raw mask evaluations; every
    later query is a comparison. The enforced mask is ``first_drop > t``,
    which is the cumulative intersection ``M_0 and M_1 and ... and M_t`` —
    monotone by construction, so nesting is guaranteed rather than hoped for.
    """
    key = (tuple(kspace_shape), str(device), self.seed)
    cached = self._nested_cache.get(key)
    if cached is not None:
        return cached

    first_drop = torch.full(kspace_shape[-2:], self.num_timesteps, dtype=torch.int16, device=device)
    shortfalls: list[str] = []
    for t in range(self.num_timesteps):
        raw_mask = self.accelerator.get_acceleration_mask(kspace_shape, t, device=device)
        # Rank is contractual (see ``KSpaceAccelerator.get_acceleration_mask``); check it here
        # so a rank-2 mask is not blamed on the family's geometry by the shortfall guard below.
        if raw_mask.dim() != 3:
            msg = (
                f"{self.acceleration_type!r} returned a rank-{raw_mask.dim()} "
                f"mask {tuple(raw_mask.shape)} for kspace_shape={kspace_shape}; "
                f"get_acceleration_mask must return (channels, height, width). "
                f"Normalise with KSpaceAccelerator._as_channelled before returning."
            )
            raise ValueError(msg)
        raw = raw_mask[0]
        # A bin drops at the FIRST t where the raw cascade omits it.
        newly = (~raw) & (first_drop == self.num_timesteps)
        first_drop[newly] = t

        # What enforcement COSTS is ``raw_fraction - enforced_fraction``, measured against the
        # family's own raw draw, never the continuous ``1 / declared_R``: Cartesian families
        # quantise in whole k-space lines, so the two can never be equal and sub-line rounding
        # would read as a collapse. Family-vs-declared drift belongs to
        # ``KSpaceUndersamplingProcess.declared_ladder_defects``.
        #
        # ``enforced ⊆ raw(t)`` holds by construction, so the ratio lies in [0, 1] and
        # ``nested_tolerance=1.0`` means enforcement must be a no-op.
        enforced_fraction = float((first_drop > t).float().mean())
        raw_fraction = float(raw.float().mean())
        declared_r = max(1.0, self.accelerator.get_acceleration_factor(t))
        realised_r = 1.0 / enforced_fraction if enforced_fraction > 0.0 else float("inf")
        if enforced_fraction < self.nested_tolerance * raw_fraction:
            shortfalls.append(
                f"t={t}: nesting kept {enforced_fraction:.4f} of k-space where "
                f"the family's own draw kept {raw_fraction:.4f} "
                f"(declared R={declared_r:.2f}, realised R={realised_r:.2f})"
            )
        elif enforced_fraction < raw_fraction:
            # Inside the tolerance band: not an error, but say what enforcement deleted so an
            # arm is not reported at its DECLARED R while realising a lower one.
            logger.warning(
                "enforce_nested: nesting deleted %.4f of k-space at t=%d that "
                "%s's own draw had kept (%.4f enforced vs %.4f raw), so the "
                "masks realise R=%.2f where the schedule declares R=%.2f. This "
                "is within nested_tolerance=%g so it is allowed, but metrics "
                "and provenance record the DECLARED value. Lower "
                "max_acceleration, pick a family that nests exactly, or raise "
                "nested_tolerance deliberately.",
                raw_fraction - enforced_fraction,
                t,
                self.acceleration_type,
                enforced_fraction,
                raw_fraction,
                realised_r,
                declared_r,
                self.nested_tolerance,
            )

    if shortfalls:
        raise ValueError(
            f"enforce_nested collapsed the {self.acceleration_type!r} cascade "
            f"below nested_tolerance={self.nested_tolerance:g} of its own raw "
            f"draw. Nesting can only REMOVE samples, so a family that re-draws "
            f"its pattern per timestep loses everything the redraws disagree "
            f"on. Offending timesteps: {'; '.join(shortfalls[:5])}"
            f"{' ...' if len(shortfalls) > 5 else ''}. Either pick a family "
            f"that already nests, or lower nested_tolerance deliberately."
        )

    self._nested_cache[key] = first_drop
    return first_drop
