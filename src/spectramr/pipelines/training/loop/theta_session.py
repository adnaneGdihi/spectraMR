"""The run's theta-prior session: one draw per training step, one log line per epoch (D1, D10).

Built once per run by ``build_loop_services`` (rule 26) and only when
``physics.digital_twin.theta_prior`` is declared; without a prior the loop holds ``None`` and
draws nothing, so an arm with no prior consumes no random number it did not consume before.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from spectramr.config.schemas.theta_prior import ThetaPriorConfig
from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan, require_plan
from spectramr.infrastructure.physics.digital_twin.provider import TwinProvider
from spectramr.infrastructure.physics.digital_twin.theta_log import (
    THETA_LOG_NAME,
    RealisedThetaLog,
    ThetaCoverageError,
)
from spectramr.infrastructure.physics.digital_twin.theta_prior import (
    ThetaPriorSampler,
    require_valid_prior,
)

logger = logging.getLogger(__name__)

__all__ = ["THETA_LOG_NAME", "ThetaPriorSession", "build_theta_session"]


class ThetaPriorSession:
    """Draws theta for each training step, holds the strategy's twin at it and logs the epoch."""

    def __init__(
        self,
        provider: TwinProvider,
        prior: Any,
        *,
        plan: SeedPlan,
        steps_per_epoch: int,
        out_dir: Path | None,
        tb_writer: Any = None,
    ) -> None:
        self.provider, self.plan, self.steps_per_epoch = provider, plan, int(steps_per_epoch)
        self.sampler = ThetaPriorSampler(prior)
        self.log = RealisedThetaLog(self.sampler, floor=prior.min_regime_mass)
        self.out_dir, self.tb_writer = out_dir, tb_writer
        self._epoch: int | None = None
        self._first_iteration = 0

    @contextmanager
    def step(self, iteration: int, epoch: int) -> Iterator[None]:
        """Hold the twin at the draw of ``iteration`` for the length of one training step.

        The draw is a pure function of ``(plan master, iteration)`` from its own CPU generator:
        a resumed run redraws the same theta and the global RNG stream is untouched. Host
        floats only, no device sync. Cost class: host-side, once per step.
        """
        if self._epoch is not None and epoch != self._epoch:
            self._close(
                complete=self._first_iteration <= max(1, self._epoch * self.steps_per_epoch)
            )
        if self._epoch != epoch:
            self._epoch, self._first_iteration = epoch, iteration
        draw = self.sampler.draw(self.plan.generator(SeedStream.THETA_PRIOR, iteration), epoch=epoch)
        self.log.observe(self.sampler.as_row(draw).unsqueeze(0))
        with self.provider.at_theta(draw):
            yield

    def finish(self) -> None:
        """Close the epoch the run stopped in; it is cut short, so it is logged and not judged."""
        if self._epoch is not None:
            self._close(complete=False)
            self._epoch = None

    def _close(self, *, complete: bool) -> None:
        epoch = int(self._epoch)  # type: ignore[arg-type]
        self._epoch = None
        try:
            record = self.log.close_epoch(epoch, complete=complete)
        except ThetaCoverageError as starved:
            # Written before the run stops: the starved epoch is the evidence.
            self._write(
                {**(starved.record or {}), "starved": [starved.axis, starved.regime]}, epoch
            )
            raise
        self._write(record, epoch)
        self._publish(record, epoch)

    def _write(self, record: dict[str, Any], epoch: int) -> None:
        record["analytic_mass"] = self.sampler.analytic_mass(epoch)
        if self.out_dir is not None:
            with (self.out_dir / THETA_LOG_NAME).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")

    def _publish(self, record: dict[str, Any], epoch: int) -> None:
        if self.tb_writer:
            masses = {
                f"{axis}/{regime}_mass": cell["mass"]
                for axis, body in record["axes"].items()
                for regime, cell in body["regimes"].items()
                if cell["mass"] is not None
            }
            if masses:
                self.tb_writer.scalars(masses, epoch, "theta_prior")
        logger.info(
            "[theta_prior] epoch %d (%s, %d draws): %s",
            epoch,
            "partial" if record["partial"] else "complete",
            record["n_rows"],
            {a: {r: c["mass"] for r, c in b["regimes"].items()} for a, b in record["axes"].items()},
        )


def build_theta_session(
    config: Any,
    strategy: Any,
    *,
    steps_per_epoch: int,
    out_dir: Path | None,
    tb_writer: Any = None,
) -> ThetaPriorSession | None:
    """The session of a run that declares a prior; ``None`` when it declares none.

    Raises:
        ValueError: The prior is invalid against the twin, or the strategy holds no twin
            provider as ``simulator``, so the declared prior would never be applied.
    """
    physics = getattr(config, "physics", None)
    dt = getattr(physics, "digital_twin", None)
    prior = getattr(dt, "theta_prior", None)
    if prior is None:
        return None
    if not isinstance(prior, ThetaPriorConfig):
        raise TypeError(
            f"physics.digital_twin.theta_prior is a {type(prior).__name__}, not a validated "
            "ThetaPriorConfig; load the config through TrainingSettings"
        )
    require_valid_prior(dt)
    provider = getattr(strategy, "simulator", None)
    if not isinstance(provider, TwinProvider):
        raise ValueError(
            "physics.digital_twin.theta_prior is declared but "
            f"{type(strategy).__name__} holds no twin provider as `simulator`, so no training "
            "step would be drawn from it; remove the prior or use a twin strategy"
        )
    return ThetaPriorSession(
        provider,
        prior,
        plan=require_plan(),
        steps_per_epoch=steps_per_epoch,
        out_dir=out_dir,
        tb_writer=tb_writer,
    )
