"""BALD — Bayesian Active Learning by Disagreement (PR-25 / Part-I G).

Closed-loop active acquisition. The strategy maintains a running mask
of acquired k-space lines, and every ``retrain_every`` gradient steps
uses a posterior-disagreement score to pick the next ``query_batch``
lines from the unsampled set.

Reference: Houlsby et al. "Bayesian Active Learning for Classification
and Preference Learning" (arXiv:1112.5745); Sanchez et al. "Scalable
learning-based sampling optimization" (2020).
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage, Regime, Task
from spectramr.core.rank_select import topk
from spectramr.infrastructure.builders.leaf.adapter_builders import declared_chain_domain
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.utils.domain_inference import loader_serves_kspace
from spectramr.models.capabilities import StrategyCapabilities

from .line_undersampling import undersample_lines
from .mixins.metrics_mixin import validation_prepared_input
from .reconstruction import ReconstructionTrainingStrategy

logger = logging.getLogger(__name__)


def posterior_samples(config: Any) -> int:
    """``model_kwargs.num_posterior_samples`` (default 8); BALD needs at least two."""
    model_kwargs = getattr(config.model, "model_kwargs", None) or {}
    n = int(model_kwargs.get("num_posterior_samples", 8))
    if n < 2:
        raise ValueError(f"model_kwargs.num_posterior_samples={n}: BALD compares at least 2 samples")
    return n


def require_image_input(config: Any) -> None:
    """Raise unless the network input is an image, the only domain BALD masks and scores in.

    The line mask is applied through ``fft2c``/``ifft2c`` and the score takes ``fft2c`` of the
    predictions, so a k-space input would be masked along image columns.
    """
    domain = str(getattr(config.model, "model_domain", None) or "image").lower()
    chain = declared_chain_domain(getattr(config, "adapters", None), "pre_model")
    declared = str(getattr(config.model, "input_type", None) or "image").lower()
    if domain != "image" or chain is not None:
        raise ValueError(
            f"BALD masks an image-domain network input; got model.model_domain={domain!r} and an "
            f"adapters.pre_model chain ending in {chain!r}. Use model_domain 'image' with no "
            "domain-changing pre_model adapter."
        )
    if loader_serves_kspace(config) != (declared == "kspace"):
        raise ValueError(
            f"BALD cannot tell its input domain: model.input_type={declared!r} but the loader "
            f"{'serves' if declared != 'kspace' else 'does not serve'} k-space. Make them agree."
        )


class BALDAcquisitionStrategy(ReconstructionTrainingStrategy):
    """Active-acquisition strategy with MC-dropout posterior."""

    validation_restored_state: ClassVar[tuple[str, ...]] = (
        "_acquired_mask",
        "_n_acquired",
        "_step_count",
    )

    #: Declared rather than inherited — see :class:`PILOTStrategy` for why.
    #: BALD *chooses which k-space lines to acquire next* from a posterior
    #: disagreement score, which is acquisition design in the closed-loop sense,
    #: and reconstructs from what it has acquired.
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        paradigm="active_acquisition",
        workflows=frozenset({Regime.STRUCTURAL}),
        tasks=frozenset({Task.RECONSTRUCTION, Task.ACQUISITION_DESIGN}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    @classmethod
    def standalone_infer_blocker(cls, config: Any) -> str | None:
        if not config.acquisition.active.enabled:
            return None
        return (
            "the model is trained on the acquired k-space lines only, and infer would feed it "
            "the fully sampled input; score it through validation or infer --test-split"
        )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._active = self.config.acquisition.active
        if not self._active.enabled:
            logger.warning(
                "BALDAcquisitionStrategy instantiated but acquisition.active.enabled is False — "
                "the active loop is dormant; falling back to pure reconstruction."
            )
        else:
            require_image_input(self.config)
        self._acquired_mask: torch.Tensor | None = None
        self._n_acquired: int = 0  # host-side count, so the budget check needs no device read
        self._step_count: int = 0
        self._n_samples = posterior_samples(self.config)

    def _initialize_seed_mask(self, w: int) -> torch.Tensor:
        """Acquire low-frequency centre lines as the seed mask."""
        n_lf = max(1, int(self._active.seed_mask_lf_fraction * w))
        mask = torch.zeros(w, device=self.device, dtype=torch.bool)
        centre = w // 2
        half = n_lf // 2
        mask[centre - half : centre + half + 1] = True
        self._n_acquired = len(range(w)[centre - half : centre + half + 1])
        return mask

    @torch.no_grad()
    def _bald_score(self, image: torch.Tensor) -> torch.Tensor:
        """Predictive disagreement across MC-dropout samples per k-space line.

        The variance is taken over the k-space of the predicted images (``fft2c``), one
        value per phase-encode line (dim -1), the axis the mask acquires along.
        Cost-aware utility (Sanchez 2020 Eq. 6): score = variance / cost,
        where cost = 1 + alpha * |k|² so high-frequency lines pay more.
        """
        model = self.env.generator
        inner = getattr(model, "module", model)
        if getattr(inner, "mc_dropout_p", 0.0) <= 0.0:
            raise RuntimeError(
                "BALD needs MC dropout (model_kwargs.mc_dropout_p > 0); without it the "
                "posterior samples are identical and every line scores zero"
            )
        # Eval mode keeps normalisation statistics fixed; mc_active keeps dropout on.
        was_training = model.training
        model.eval()
        inner.mc_active = True
        try:
            preds = torch.stack([model(image) for _ in range(self._n_samples)], dim=0)
        finally:
            inner.mc_active = False
            model.train(was_training)
        k_pred = fft2c(torch.complex(preds.float(), torch.zeros_like(preds.float())))
        spread = (k_pred - k_pred.mean(dim=0, keepdim=True)).abs().pow(2).mean(dim=0)
        per_line_var = spread.mean(dim=tuple(range(spread.dim() - 1)))

        # Cost-aware utility: |k|^2 penalty + acquisition-time prior.
        W = per_line_var.shape[0]
        k = torch.arange(W, device=per_line_var.device).float() - W / 2
        cost = 1.0 + 1e-3 * k.pow(2)
        return per_line_var / cost

    def _maybe_acquire_lines(self, batch: torch.Tensor) -> None:
        """Run the BALD inner loop if it's time and the strategy is enabled."""
        self._step_count += 1
        if not self._active.enabled:
            return
        if self._step_count % self._active.retrain_every:
            return

        w = batch.shape[-1]
        budget = int(self._active.target_rate * w)
        if self._n_acquired >= budget:
            return
        scores = self._bald_score(self._masked(batch))
        scores = scores.masked_fill(self._acquired_mask, float("-inf"))
        n_new = min(self._active.query_batch, budget - self._n_acquired)
        self._acquired_mask.scatter_(0, topk(scores, n_new)[1], True)  # index_put would sync
        self._n_acquired += n_new
        logger.debug(
            "BALD acquired %d lines (total %d / %d budget)",
            n_new,
            self._n_acquired,
            budget,
        )

    def strategy_state_dict(self) -> dict[str, Any]:
        state = super().strategy_state_dict()
        state["bald_acquired_mask"] = None if self._acquired_mask is None else self._acquired_mask.cpu()
        state["bald_counts"] = {"n_acquired": self._n_acquired, "step_count": self._step_count}
        return state

    def load_strategy_state_dict(
        self, state: dict[str, Any] | None, *, load_optimizer: bool = True
    ) -> None:
        super().load_strategy_state_dict(state, load_optimizer=load_optimizer)
        if not state or state.get("bald_counts") is None:
            return
        mask = state.get("bald_acquired_mask")
        self._acquired_mask = None if mask is None else mask.to(self.device)
        self._n_acquired = int(state["bald_counts"]["n_acquired"])
        self._step_count = int(state["bald_counts"]["step_count"])

    def _masked(self, image: torch.Tensor) -> torch.Tensor:
        """``image`` with the k-space lines (dim -1) not yet acquired zeroed; seeds on first use."""
        if not self._active.enabled:
            return image
        if self._acquired_mask is None:
            self._acquired_mask = self._initialize_seed_mask(image.shape[-1])
        return undersample_lines(image, self._acquired_mask)

    def _compute_losses_impl(
        self,
        input_batch: Any = None,
        target_batch: Any = None,
        epoch: int = 0,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        # val_loss re-runs this under no_grad; acquiring there would grade another mask
        # than the metrics.
        if torch.is_grad_enabled():
            self._maybe_acquire_lines(input_batch)
        return super()._compute_losses_impl(
            input_batch=self._masked(input_batch), target_batch=target_batch, epoch=epoch, **kwargs
        )

    def _prepare_validation_data(
        self, batch: Any, input_batch: Any, target_batch: Any, batch_data: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The preview's input, converted to the image domain as training converts it."""
        if input_batch is None or target_batch is None:
            loaded, target = self._unpack_batch(batch)
            input_batch = loaded if input_batch is None else input_batch
            target_batch = target if target_batch is None else target_batch
        return super()._prepare_validation_data(
            batch, validation_prepared_input(self, input_batch), target_batch, batch_data
        )

    def undersampled_input(
        self, input_batch: torch.Tensor, batch_context: dict[str, Any]
    ) -> torch.Tensor:
        """Metrics and previews run on the acquired lines, not the fully sampled input."""
        return self._masked(input_batch)
