"""Train a vendored baseline through its AUTHORS' forward process, not this repo's.

Every other strategy here owns a degradation schedule and an objective. This one owns
neither: it hands the clean target to the adapter and the adapter runs the upstream
diffusion object -- CDiffMR's ``GaussianDiffusion``, FDB's ``DiffusionBridge``, Shen's
``KspaceDiffusion`` -- which draws its own timestep, applies its own degradation and
returns its own loss.

That is the whole difference between a reproduction and an architecture comparison, and
it is the difference #2080 records. Running these arms on ``GraphColdDiffusionStrategy``
gave three papers one Cartesian mask ladder and one loss; the three published methods
degrade in three different ways, and only their own code knows how.

The dispatch is polymorphic. There is no branch on baseline name anywhere in this file:
:meth:`BaselineAdapter.training_loss` is abstract, and each adapter answers for itself
(non-negotiable 6).

Validation scores the cohort's way (``_validation``) on masks from the adapter's
``VALIDATION_MASK_SOURCE``: the cohort ladder of ``training.scoring_ladder``
(``_scoring_ladder``), or the adapter's own mask table.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, ClassVar

import torch

from spectramr.core.cascade_levels import resolve_cascade_levels
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.models.baselines._base import ValidationMaskSource
from spectramr.models.capabilities import StrategyCapabilities
from spectramr_baselines._arm_checks import (
    point_calibration_at_the_run,
    reject_cohort_only_metrics,
    reject_objective_mismatch,
)
from spectramr_baselines._batch_rows import row_contrasts, row_identities
from spectramr_baselines._cohort_seam import cohort_only_metrics
from spectramr_baselines._normalization import to_complex
from spectramr_baselines._scoring_ladder import LADDER_KEY, ScoringLadder, build_scoring_ladder
from spectramr_baselines._validation import validate

logger = logging.getLogger(__name__)


class UpstreamProcessStrategy(BaseTrainingStrategy):
    """Delegate the whole training step to the model's upstream diffusion object.

    The model must be a :class:`~spectramr.models.baselines._base.BaselineAdapter`;
    anything else is refused at setup rather than at the first backward pass.
    """

    #: Every loss term is computed inside the upstream object, so no declarative loss
    #: list reaches the objective. Declaring this is what stops the loss-ownership gate
    #: from reporting an arm's ``image_losses`` as UNVERIFIED (#1918) -- the honest
    #: answer here is "the strategy computes it", not "nothing checked".
    inline_losses: ClassVar[frozenset[str]] = frozenset({"l1", "l2"})
    folds_image_losses: ClassVar[bool] = False
    #: Written by :meth:`validation_step` beside the registry computer's keys.
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        emitted_metrics=frozenset({"val_hfen_vs_zf_mean", "val_hfen_vs_zf_mean_partial"})
    )
    #: Rung indices training masks are drawn from; set by setup for adapters that train on them.
    _training_timesteps: torch.Tensor | None = None
    inference_requires: ClassVar[str | None] = (
        "It reconstructs with the vendored baseline's own reverse sampler from the "
        "undersampled measurement and its mask; no inference strategy runs that sampler."
    )

    def setup(self, *args: Any, **kwargs: Any) -> None:
        """Bind the environment, then check the arm agrees with the upstream method."""
        super().setup(*args, **kwargs)
        adapter = self._adapter()
        self._reject_objective_mismatch(adapter)
        self._point_calibration_at_the_run(adapter)
        self._bind_scoring_ladder()

    def _bind_scoring_ladder(self) -> None:
        """Resolve where each level's mask comes from, check the arm against it, stamp it.

        ``cohort_ladder`` adapters need ``training.scoring_ladder``; ``own_ladder`` adapters
        must not declare one, since they would not be scored on it.
        """
        adapter = self._adapter()
        source = ValidationMaskSource(str(adapter.VALIDATION_MASK_SOURCE))
        declared = self.config.training.scoring_ladder is not None
        self._reject_cohort_only_metrics()
        self._last_cascade_rows: list[dict[str, Any]] = []
        self._ladder_lines_logged = False
        self.validation_levels = resolve_cascade_levels(self.config.validation)
        self.scoring_ladder: ScoringLadder | None = None
        self._training_timesteps: torch.Tensor | None = None
        self._training_support_checked = False
        if source is ValidationMaskSource.OWN_LADDER:
            if declared:
                raise ValueError(
                    f"{type(adapter).__name__} validates on its own mask ladder, so "
                    f"{LADDER_KEY} would describe masks it is never scored on. Remove it."
                )
            self._log_info(
                f"[upstream-process] {type(adapter).__name__} scored on its own mask ladder at "
                f"levels {list(self.validation_levels)}"
            )
        else:
            self.scoring_ladder = build_scoring_ladder(self.config, getattr(self, "device", None))
            self._log_info(f"[upstream-process] scoring ladder: {self.scoring_ladder.record()}")
        train_levels = tuple(adapter.training_accelerations())
        if train_levels:
            if self.scoring_ladder is None:
                raise ValueError(
                    f"{type(adapter).__name__} trains on cohort rung masks but declares "
                    "VALIDATION_MASK_SOURCE=own_ladder; the two must agree."
                )
            if not self.scoring_ladder.process.enable_dynamic_mask:
                raise ValueError(
                    f"{type(adapter).__name__} trains on the cohort's training masks, which "
                    f"{LADDER_KEY}.undersampling.enable_dynamic_mask: false makes the fixed "
                    "validation cascade; the cohort draws them fresh per sample."
                )
            rungs = [self.scoring_ladder.rung(level) for level in train_levels]
            self._training_timesteps = torch.tensor(
                [int(r.timestep) for r in rungs], dtype=torch.long
            )
            self._log_info(
                "[upstream-process] training masks: the cohort's dynamic per-sample draws at "
                + ", ".join(
                    f"R={lv} -> t={r.timestep}" for lv, r in zip(train_levels, rungs, strict=True)
                )
                + " (levels from the global CPU torch RNG; mask seeds keyed on mask seed, step,"
                " rank and sample)"
            )

    def _reject_cohort_only_metrics(self) -> None:
        reject_cohort_only_metrics(self.config, type(self).__name__)

    def _log_info(self, message: str) -> None:
        """The run log where the strategy has one, else this module's logger."""
        service = getattr(self, "logging_service", None)
        if service is not None:
            service.log_info(message)
        else:
            logger.info(message)

    def _adapter(self) -> Any:
        """The generator, refused unless it can run an upstream process."""
        model = getattr(self.env, "generator", None)
        unwrapped = getattr(model, "module", model)
        if not hasattr(unwrapped, "training_loss"):
            raise TypeError(
                f"{type(self).__name__} trains a model through its authors' own "
                f"forward process, so the model must be a BaselineAdapter that "
                f"implements `training_loss`. Got {type(unwrapped).__name__}. Use a "
                "strategy that owns a degradation schedule instead."
            )
        return unwrapped

    def _reject_objective_mismatch(self, adapter: Any) -> None:
        reject_objective_mismatch(self.config, adapter)

    def _point_calibration_at_the_run(self, adapter: Any) -> None:
        point_calibration_at_the_run(self.config, adapter)

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Run the authors' training step.

        ``input_batch`` is deliberately unused: all three upstreams degrade the CLEAN
        target themselves, and handing them an already-undersampled measurement would
        apply the degradation twice.

        The target is brought to image domain first: all three upstreams train on a
        complex image, and the M4Raw arms' loader serves k-space.

        Args:
            input_batch: The loader's model input. Unused here.
            target_batch: The clean target, ``[B, 2, H, W]`` real / imaginary, in
                whichever domain ``data.domain.output`` declares.
            epoch: Unused -- the upstream draws its own timestep per step.
            **kwargs: Passed through as the batch for upstreams that need more.

        Returns:
            ``{"g_total_loss": <the upstream's own loss>}``.
        """
        del input_batch, epoch
        adapter = self._adapter()
        target_batch = self._ensure_image_domain_target(target_batch)
        batch_data = kwargs.get("batch_data")
        if self._training_timesteps is None:
            loss = adapter.training_loss(target_batch, batch_data)
        else:
            loss = adapter.training_loss(
                target_batch, batch_data, mask=self._training_masks(target_batch, batch_data)
            )
        return {"g_total_loss": loss}

    def _training_masks(self, target_img: torch.Tensor, batch_data: Any) -> torch.Tensor:
        """The cohort's dynamic training masks at a level drawn uniformly per sample.

        Levels come from the global CPU torch RNG, which ``initialize_accelerator`` seeds and the
        checkpoint restores on resume; mask seeds are keyed on (mask seed, step, rank, sample) by
        the process (``process_forward._dynamic_seeds``). The support
        is checked against the declaration on the first batch only.
        """
        ladder = self.scoring_ladder
        kspace = fft2c(to_complex(target_img))
        rows = kspace.shape[0]
        check = ladder.support == "band" and not self._training_support_checked
        self._training_support_checked = True
        acquired = ladder.acquired(
            kspace,
            batch_data,
            ids=row_identities(batch_data, rows, 0) if check else None,
            contrasts=row_contrasts(batch_data, rows) if check else None,
        )
        pick = torch.randint(len(self._training_timesteps), (rows,))
        return ladder.training_masks(kspace, acquired, self._training_timesteps[pick])

    def _run_reverse_process(
        self,
        adapter: Any,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_data: Any = None,
        *,
        mask: torch.Tensor,
        acceleration: float,
        slice_keys: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Call the adapter's own reverse process; translate its refusal, never its silence.

        Left with no override, :class:`~spectramr.models.baselines._base.BaselineAdapter`'s
        ``validation_sample`` raises ``NotImplementedError``. Swallowing that and falling
        back to a bare ``forward()`` is exactly the shape this strategy exists to close
        (finding 21): reported here as a named ``RuntimeError`` instead, which ``train.py``'s
        "every validation batch raised" gate turns into a failed run rather than a green one
        reporting a number that grades nothing (non-negotiable 3).
        """
        try:
            output = adapter.validation_sample(
                input_batch,
                target_batch,
                batch=batch_data,
                mask=mask,
                acceleration=acceleration,
                slice_keys=slice_keys,
            )
        except NotImplementedError as exc:
            raise RuntimeError(
                f"{type(adapter).__name__} has no reverse-sampling process this strategy "
                f"can drive during validation, so no honest reconstruction metric exists "
                f"for it: {exc}"
            ) from exc
        if isinstance(output, (tuple, list)):
            output = output[0]
        return output

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Validate on the cohort's rung masks through the adapter's OWN reverse process.

        Left undefined here, ``validation_step`` would resolve to
        ``MetricsMixin.validation_step`` -- one ``generator(input_batch)`` call with no
        timestep. Instead, for every cohort level the measurement is the input's
        k-space under the cohort's rung mask, the adapter reconstructs it, and both the
        reconstruction and the zero-filled measurement are scored against the target.
        The keys are the cohort's: ``val_<m>_<R>x``, ``val_zf_<m>_<R>x``,
        ``val_zf_delta_<m>_<R>x``, ``val_<m>_mean`` and ``val_hfen_vs_zf_mean``, and one
        fingerprinted cascade row per level. A level that cannot be reconstructed raises.
        The means are ``_mean_partial`` unless the levels are the default cascade. Each
        row's reverse process is seeded on the slice's identity, not its batch position.
        """
        batch_index = kwargs.get("batch_idx")
        self.env.generator.eval()
        try:
            with torch.no_grad():
                return validate(self, input_batch, target_batch, batch_data, batch_index)
        finally:
            self.env.generator.train()


__all__ = [
    "ScoringLadder",
    "UpstreamProcessStrategy",
    "ValidationMaskSource",
    "build_scoring_ladder",
    "cohort_only_metrics",
]
