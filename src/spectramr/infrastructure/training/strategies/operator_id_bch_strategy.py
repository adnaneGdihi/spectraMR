r"""Operator-identification training strategy (Proposal 1).

Fits the composite degradation operator

.. math::

    \mathcal D(\cdot\,;\theta) = \mathcal N_{\Sigma(u)}\circ
        \exp\!\big(\Omega(s(u))\big)

of an MRI scanner from data. Per batch the strategy:

1. runs the conditioner :math:`\psi` (``bch_operator_conditioner``) to map the
   contrast/field coordinate :math:`u=(c,\beta)` to per-mode severities
   :math:`s`, the noise PSD :math:`\rho`, and the low-rank covariance gains;
2. assembles the Magnus/BCH partial sum :math:`\Omega(s)` as a matrix-free
   :class:`~spectramr.infrastructure.physics.magnus_exponential.LinearOperator`;
3. applies the Krylov action :math:`\exp(\Omega)x` to the clean reference;
4. evaluates the structured-Gaussian NLL on paired samples and the
   pushforward-MMD on unpaired samples, combined as
   :math:`\mathcal L = \mathcal L_{\mathrm{pair}} + \lambda\,
   \mathcal L_{\mathrm{unpair}}`.

The deterministic generators and the structured covariance are the single
sources of truth under ``infrastructure/physics/``; this strategy only
orchestrates them.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.degradation_generators import build_generators
from spectramr.infrastructure.physics.magnus_exponential import (
    assemble_omega,
    expm_multiply,
)
from spectramr.infrastructure.physics.structured_covariance import radial_to_grid
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.column_report import ColumnsReport
from spectramr.infrastructure.training.strategies.engine import (
    LossTerm,
    Prediction,
    PreparedInputs,
    StepContext,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.engine.protocols import StepReporter
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.infrastructure.training.strategies.listed_loss_build import build_listed_losses
from spectramr.infrastructure.training.strategies.mixins.kspace import KspaceMixin
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.infrastructure.training.strategies.operator_id_conditioning import (
    resolve_conditioning,
)
from spectramr.models.capabilities import StrategyCapabilities

logger = logging.getLogger(__name__)


class OperatorIdBCHTrainingStrategy(InlineObjectiveMixin, BaseTrainingStrategy, KspaceMixin):
    """Lie-algebraic BCH effective-generator identification strategy.

    Declared ``training_mode = "operator_id_bch"``.
    """

    capabilities = StrategyCapabilities(
        paradigm="operator_id_bch",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "Its generator takes a contrast index and a field coordinate, not an image."
    )

    training_mode = "operator_id_bch"

    # parallel_compat: Calls generator.build_lowrank outside the wrapped forward, so DDP/ZeRO
    # reduce no gradient for it and FSDP reads a shard.
    parallel_compat = frozenset()

    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset(
        {"structured_gaussian_nll", "pushforward_mmd"}
    )

    #: Both terms are built and weighted here (``mmd_weight`` in
    #: ``training.operator_id``); no builder module is folded (#1956).
    required_losses: ClassVar[Mapping[str, str]] = {"structured_gaussian_nll": "complex_losses"}
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"pushforward_mmd"})
    folds_image_losses: ClassVar[bool | None] = False

    def __init__(self, env: Any = None, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        self._op_cfg = self._resolve_operator_config()
        self._build_losses()
        # Generator basis is built lazily once the image size is known.
        self._generators: list | None = None
        self._det_modes: list[str] | None = None
        self._noise_modes: list[str] | None = None
        self._gen_shape: tuple[int, int, int] | None = None

    def _build_losses(self) -> None:
        built = build_listed_losses(
            self.config.losses, ("structured_gaussian_nll", "pushforward_mmd"), self.device
        )
        self.nll_loss = built["structured_gaussian_nll"]
        self.mmd_loss = built["pushforward_mmd"]

    # ── configuration ────────────────────────────────────────────────
    def _resolve_operator_config(self):
        """``config.training.operator_id`` (typed at load); an undeclared block is refused."""
        cfg = self.config.training.operator_id
        if cfg is None:
            raise ValueError(
                "OperatorIdBCHTrainingStrategy requires a training.operator_id block; "
                "write the schema defaults out explicitly."
            )
        return cfg

    # ── input coercion ───────────────────────────────────────────────
    @staticmethod
    def _to_complex_image(x: torch.Tensor) -> torch.Tensor:
        """Coerce ``[B, C, H, W]`` complex or ``[B, 2C, H, W]`` real-interleaved → complex."""
        if torch.is_complex(x):
            return x
        if x.dim() == 4 and x.shape[1] % 2 == 0:
            real = x[:, 0::2]
            imag = x[:, 1::2]
            return torch.complex(real.float(), imag.float())
        # Pure real single-channel: treat as zero-phase complex.
        return torch.complex(x.float(), torch.zeros_like(x.float()))

    def _ensure_generators(self, channels: int, height: int, width: int, device, dtype):
        shape = (channels, height, width)
        if self._generators is not None and self._gen_shape == shape:
            return
        gens, det, noise = build_generators(
            self._op_cfg.mode_dictionary,
            height,
            width,
            device=device,
            dtype=dtype,
        )
        if not gens:
            raise ValueError(
                "operator_id mode_dictionary has no deterministic generators; "
                "at least one non-noise mode is required to form exp(Ω)."
            )
        self._generators = gens
        self._det_modes = det
        self._noise_modes = noise
        self._gen_shape = shape

    def _conditioning(self, batch_size: int, device, batch: Any = None):
        """Resolve the (contrast, field) coordinate u from the batch, as the arm declares."""
        return resolve_conditioning(self._op_cfg, batch_size, device, batch)

    # ── core loss ─────────────────────────────────────────────────────
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """The training objective on the held-out pair, under the chains training applies."""
        input_batch = validation_prepared_input(self, input_batch.to(self.device))
        input_batch, target_batch = self._validation_chained_pair(
            input_batch, target_batch.to(self.device)
        )
        laplace = getattr(self._op_cfg, "operator_posterior", "none") == "laplace"
        self.env.generator.eval()
        try:
            # The Laplace posterior differentiates the NLL, so it needs autograd under no_grad.
            with torch.enable_grad() if laplace else torch.no_grad():
                losses = self._compute_losses_impl(
                    input_batch, target_batch, epoch=0, batch=batch_data
                )
        finally:
            self.env.generator.train()
        return self._convert_metrics_to_floats({f"val_{k}": v for k, v in losses.items()})

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """The complex pair and the conditioning coordinate u.

        ``input_batch`` is the degraded observation :math:`y` (what the M4Raw route delivers
        there), ``target_batch`` the clean reference :math:`x` (the repetition mean). The batch
        carries ``contrast_idx`` / ``field_coord`` (or ``field_strength_t``) when conditioning
        is declared, and ``unpaired`` while ``mmd_weight`` > 0.
        """
        input_batch, target_batch = step.input_batch, step.target_batch
        if input_batch is None or target_batch is None:
            raise ValueError("operator_id requires paired input (degraded) and target (clean).")

        # The operator maps the clean reference onto the observation; reading the
        # roles the other way fitted the inverse direction (#1773).
        x = self._to_complex_image(target_batch)
        y = self._to_complex_image(input_batch)
        b, c, h, w = x.shape
        self._ensure_generators(c, h, w, x.device, x.dtype)

        contrast_idx, field_coord = self._conditioning(b, x.device, step.batch)
        return PreparedInputs(
            contrast_idx,
            forward_kwargs={"field_coord": field_coord},
            batch_context={"x": x, "target": y, "batch": step.batch},
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        r""":math:`\exp(\Omega(s))x`, with the severities and noise model it was built from."""
        x = prepared.batch_context["x"]
        h, w = x.shape[-2:]
        out = self.env.generator(prepared.model_input, prepared.forward_kwargs["field_coord"])
        severities = out["severities"]  # [B, K]
        rho_radial, gains = out["rho_radial"], out["gains"]  # [B, bins], [B, r] complex

        # Deterministic operator action exp(Ω(s)) x.
        omega = assemble_omega(self._generators, severities, order=int(self._op_cfg.bch_order))
        x_deg = expm_multiply(omega, x, krylov_dim=int(self._op_cfg.krylov_dim))

        rho_grid = radial_to_grid(rho_radial.to(torch.float32), h, w)
        u = self.env.generator.build_lowrank(gains)
        return Prediction(x_deg, intermediates=[severities, rho_grid, u])

    def _nll(self, ctx: StepContext, x_deg: torch.Tensor) -> torch.Tensor:
        """The structured-Gaussian NLL of the residual ``y - x_deg``."""
        _, rho_grid, u = ctx.prediction.intermediates
        _, c, h, w = x_deg.shape
        return self.nll_loss(ctx.target - x_deg, rho_grid, u, channels=c, height=h, width=w)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        r""":math:`\mathcal L = \mathcal L_{pair} + \lambda \mathcal L_{unpair}`."""
        lam = float(self._op_cfg.mmd_weight)

        def mmd(ctx: StepContext) -> torch.Tensor:
            x_deg = ctx.prediction.output
            # Unpaired pushforward-MMD: twin-degraded clean marginal vs an observed pool.
            if lam <= 0.0:
                return x_deg.new_zeros((), dtype=torch.float32)
            pool = read_batch_field(ctx.prepared.batch_context["batch"], "unpaired")
            if pool is None:
                raise ValueError(
                    f"operator_id.mmd_weight={lam} declares an unpaired MMD term, and this "
                    "batch carries no 'unpaired' pool. Supply one or set mmd_weight: 0."
                )
            return self.mmd_loss(x_deg, self._to_complex_image(pool.to(x_deg.device)))

        return (
            Term("nll_loss", lambda ctx: self._nll(ctx, ctx.prediction.output), "structured_gaussian_nll"),
            Term("mmd_loss", mmd, lam),
            Term("mean_severity", lambda ctx: ctx.prediction.intermediates[0].mean(), None),
        )

    def _step_reporters(self) -> tuple[StepReporter, ...]:
        return (ColumnsReport(self._posterior_columns),)

    def _posterior_columns(self, ctx: StepContext) -> dict[str, torch.Tensor]:
        # SOTA plan T3: a Laplace posterior over the per-mode severities (Hessian of the
        # structured-Gaussian NLL at the MAP, KxK), reported as the mean posterior std --
        # the uncertainty the point-estimate incumbent (and blind JSMoCo) does not give.
        if getattr(self._op_cfg, "operator_posterior", "none") != "laplace":
            return {}
        x = ctx.prepared.batch_context["x"]
        severities = ctx.prediction.intermediates[0]
        b = x.shape[0]
        from spectramr.models.operator_id.operator_posterior import (
            laplace_posterior,
            operator_posterior_std,
        )

        s_map = severities.mean(dim=0).detach()  # [K]
        order = int(self._op_cfg.bch_order)
        kdim = int(self._op_cfg.krylov_dim)

        def _nll_of_severity(s_vec: torch.Tensor) -> torch.Tensor:
            s_b = s_vec.unsqueeze(0).expand(b, -1)
            omega_s = assemble_omega(self._generators, s_b, order=order)
            x_deg = expm_multiply(omega_s, x, krylov_dim=kdim)
            return self._nll(ctx, x_deg)

        try:
            _, cov = laplace_posterior(
                s_map,
                _nll_of_severity,
                prior_precision=float(self._op_cfg.posterior_prior_precision),
            )
            return {"operator_posterior_std": operator_posterior_std(cov).mean().detach()}
        except Exception as exc:  # never fail training on the diagnostic
            logger.warning("operator posterior (Laplace) failed: %s", exc)
            return {}
