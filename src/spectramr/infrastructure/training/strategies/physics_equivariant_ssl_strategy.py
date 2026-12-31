"""Physics-equivariant SSL pretraining strategy — Idea 6 of audit_plan_novel.

The encoder ``f_θ`` and a small ensemble of latent operators
``g_φ^{(k)}`` are jointly trained so that, for every operator
``O_k`` in the default pool
``{fft_shift, kspace_phase_shift, rigid_rotation_small}``,

    f_θ(O_k(x)) ≈ g_φ^{(k)} ( f_θ(x) ).

The two k-space operators (``fft_shift`` / ``kspace_phase_shift``)
round-trip through the physics SSOT (``fft_ops.fft2c`` / ``ifft2c``)
rather than approximating the transform in the image domain.
A VICReg-style variance regulariser prevents encoder collapse.

This strategy reuses ``BaseTrainingStrategy``'s template-method
machinery and declares its step to the step engine.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.infrastructure.distributed.owned_modules import OWNED_PARAM_GROUP
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.engine import (
    LossInputs,
    LossTerm,
    Prediction,
    PreparedInputs,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
from spectramr.infrastructure.training.strategies.owned_param_groups import add_owned_param_group
from spectramr.infrastructure.training.strategies.physics_equivariant_ssl_parts import (
    _LinearLatentOperator,
    _read_knobs,
    _rotation_theta,
)
from spectramr.infrastructure.training.strategies.rng_streams import strategy_generator
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.elementary import shared_loss
from spectramr.models.losses.entry_kwargs import resolve_entry_kwargs
from spectramr.models.losses.registry import create_loss
from spectramr.models.losses.weights import listed_entry_kwargs

logger = logging.getLogger(__name__)

def _apply_operator(
    x: torch.Tensor, op: str, *, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Apply one of the physics-pool operators to a batch.

    The default operators are deliberately cheap so the SSL pass runs
    well within Tier-2 audit budget; richer operators (random NUFFT
    trajectories, motion fields) can be plugged in later.
    """
    if op == "fft_shift":
        # One FIXED circular k-space shift: latent_ops["fft_shift"] is a single linear g, which
        # is equivariant for one shift only (a random shift family has no common g).
        b, _, h, w = x.shape
        sh, sw = h // 4, w // 4
        k = fft2c(x)
        k = torch.roll(k, shifts=(sh, sw), dims=(-2, -1))
        out = ifft2c(k)
        return torch.real(out).to(x.dtype)
    if op == "kspace_phase_shift":
        # Multiply k-space by the linear phase ramp exp(-i·2π·(δ_h·k_h + δ_w·k_w)),
        # which by the Fourier-shift theorem translates the image by (δ_h, δ_w)
        # sub-pixel offsets. Implemented in the frequency domain via fft_ops.
        b, _, h, w = x.shape
        if generator is not None:
            delta_h = 0.05 * torch.randn(b, generator=generator).to(x.device)
            delta_w = 0.05 * torch.randn(b, generator=generator).to(x.device)
        else:
            delta_h = 0.05 * torch.randn(b, device=x.device)
            delta_w = 0.05 * torch.randn(b, device=x.device)
        kh = torch.fft.fftshift(torch.fft.fftfreq(h, device=x.device))
        kw = torch.fft.fftshift(torch.fft.fftfreq(w, device=x.device))
        phase = (
            -2.0
            * torch.pi
            * (delta_h.view(b, 1, 1) * kh.view(1, h, 1) + delta_w.view(b, 1, 1) * kw.view(1, 1, w))
        )
        ramp = torch.exp(1j * phase).unsqueeze(1)  # [b, 1, h, w] complex
        k = fft2c(x)
        k = k * ramp
        out = ifft2c(k)
        return torch.real(out).to(x.dtype)
    if op == "rigid_rotation_small":
        b, _, _, _ = x.shape
        angles = 0.1 * torch.randn(b, generator=generator).to(x.device)  # ~6 degrees std
        grid = F.affine_grid(_rotation_theta(angles), x.shape, align_corners=False)
        return F.grid_sample(x, grid, align_corners=False)
    raise ValueError(f"Unknown operator: {op}")


class PhysicsEquivariantSSLStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """SSL strategy where the encoder must commute with physics operators.

    The strategy owns one ``nn.ModuleDict`` of latent operators
    (one per pool entry) plus the existing generator (used as the
    encoder ``f_θ``). The encoder must be a registered SSL backbone
    producing a flat latent of size ``latent_dim``.
    """

    capabilities = StrategyCapabilities(paradigm="physics_equivariant_ssl")

    inference_requires: ClassVar[str | None] = (
        "It trains a self-supervised encoder; there is no reconstruction to write."
    )

    # Training's generator call is not the one the default validation step makes (see base.py).
    default_validation_mirrors_training: ClassVar[bool] = False
    validation_output_is_image: ClassVar[bool] = False

    # parallel_compat: The latent operators and projection are bare groups on opt_g, refused under
    # ddp. Each rank draws its operator from a rank-seeded stream, so ranks train different
    # operators each step, and the projection is sized by the first encoder output.
    parallel_compat = frozenset({"replicated"})
    checkpointed_streams: ClassVar[tuple[str, ...]] = ("_rng",)

    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"physics_equivariance"})
    #: The equivariance residual is the registered ``physics_equivariance`` loss at its list
    #: weight; its pair is latent, so no image loss is folded on top.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"physics_equivariance"})
    folds_image_losses: ClassVar[bool | None] = False
    #: The strategy reads the unweighted residual and applies the list weight itself.
    fixed_loss_kwargs: ClassVar[dict[str, dict[str, Any]]] = {
        "physics_equivariance": {"weight": 1.0}
    }

    @classmethod
    def owned_module_declarations(cls, config: Any) -> tuple[tuple[str, str], ...]:
        own = (("latent_ops", OWNED_PARAM_GROUP), ("_projection", OWNED_PARAM_GROUP))
        return (*super().owned_module_declarations(config), *own)

    def __init__(
        self,
        env: TrainingEnvironment,
        **kwargs: Any,
    ) -> None:
        super().__init__(env=env, **kwargs)
        # ``config.training`` uses ``extra="allow"``, so the YAML
        # ``physics_eq_ssl:`` block is parsed as a plain ``dict`` (not a
        # typed sub-model). Read it via dict keys — ``getattr(dict, ...)``
        # would silently fall through to every default (pitfall #15).
        pe = getattr(self.config.training, "physics_eq_ssl", None)
        if pe is not None and not isinstance(pe, dict):
            raise TypeError(
                "training.physics_eq_ssl must be a mapping of knobs "
                f"(latent_dim/lambda_var/gamma_var/...); got {type(pe).__name__}."
            )
        knobs = _read_knobs(pe or {}, self.device)  # raises on an unknown key or value
        self.latent_dim, self.lambda_var, self.gamma_var = knobs[:3]
        self.latent_operator_type, self.operator_pool = knobs[3:]
        self.latent_ops = nn.ModuleDict(
            {op: _LinearLatentOperator(self.latent_dim) for op in self.operator_pool}
        ).to(self.device)
        # Register the latent operators on opt_g or they never train.
        self._register_on_opt_g(self.latent_ops)
        # The operator-draw stream: one per rank, carried through the checkpoint.
        self._rng = strategy_generator("strategy_rng", "physics_equivariance")
        if declared_loss_weights(self.config).get("physics_equivariance") is None:
            raise ValueError(
                "PhysicsEquivariantSSLStrategy trains the physics_equivariance residual; "
                "declare `- {name: physics_equivariance, weight: <w>}` on losses.image_losses."
            )
        kwargs = resolve_entry_kwargs(
            "physics_equivariance",
            listed_entry_kwargs(self.config.losses, "physics_equivariance"),
            self.fixed_loss_kwargs["physics_equivariance"],
        )
        self.equivariance_loss = create_loss("physics_equivariance", **kwargs)

    def _register_on_opt_g(self, module: nn.Module) -> None:
        """Add ``module``'s parameters to ``opt_g`` as one new param group."""
        _opt = getattr(self.env, "opt_g", None)
        if _opt is not None:
            _existing = {p for g in _opt.param_groups for p in g["params"]}
            _new = [p for p in module.parameters() if p not in _existing]
            if _new:
                add_owned_param_group(self, _opt, {"params": _new}, owner="its latent operators")

    def _build_projection(self, in_features: int, device: torch.device) -> None:
        # The encoder's flattened output width is out_channels x H x W, so it is
        # known only once a batch of the run's spatial size has passed through.
        self._projection = nn.Linear(in_features, self.latent_dim).to(device)
        self._register_on_opt_g(self._projection)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.generator_model(x)
        if z.dim() > 2:
            z = z.flatten(start_dim=1)
        if z.shape[-1] != self.latent_dim:
            # The encoder may produce a richer latent; project to latent_dim.
            if getattr(self, "_projection", None) is None:
                self._build_projection(z.shape[-1], z.device)
            z = self._projection(z)
        return z

    def _materialize_owned_state(self, state: dict[str, Any]) -> None:
        """Rebuild a saved projection from its weight shape and register it on ``opt_g``.

        ``checkpointing.resume`` restores strategy state before optimizer state,
        so the param groups match the saved ``opt_g`` when that loads.
        """
        super()._materialize_owned_state(state)
        saved = state.get("modules", {}).get("_projection")
        if saved is not None and getattr(self, "_projection", None) is None:
            out_features, in_features = saved["weight"].shape
            if out_features != self.latent_dim:
                raise ValueError(
                    f"The checkpoint's PE-SSL projection maps to {out_features} "
                    f"features, but physics_eq_ssl.latent_dim is {self.latent_dim}."
                )
            self._build_projection(int(in_features), self.device)

    def _vicreg_variance(self, z: torch.Tensor) -> torch.Tensor:
        return shared_loss("vicreg_variance_hinge")(z, gamma=self.gamma_var)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """SSL: the batch target is unused; one operator is drawn and applied to the input."""
        idx = int(torch.randint(0, len(self.operator_pool), (1,), generator=self._rng))
        x = step.input_batch
        with torch.no_grad():
            x_aug = _apply_operator(x.detach(), self.operator_pool[idx], generator=self._rng)
        return PreparedInputs(x, batch_context={"x_aug": x_aug, "operator_idx": idx})

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        z = self._encode(prepared.model_input)
        z_aug = self._encode(prepared.batch_context["x_aug"])
        op_name = self.operator_pool[prepared.batch_context["operator_idx"]]
        return Prediction(self.latent_ops[op_name](z), intermediates=[z, z_aug])

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        return LossInputs(pred=prediction.output, target=prediction.intermediates[1])

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """The equivariance residual, the VICReg variance regulariser and the drawn operator."""
        return (
            Term(
                "phys_eq_residual",
                lambda ctx: self.equivariance_loss(ctx.target, ctx.graded.pred)[
                    "physics_equivariance"
                ],
                "physics_equivariance",
            ),
            Term(
                "phys_eq_variance_reg",
                lambda ctx: sum(self._vicreg_variance(z) for z in ctx.prediction.intermediates),
                self.lambda_var,
            ),
            Term(
                "phys_eq_operator_idx",
                lambda ctx: torch.tensor(
                    float(ctx.prepared.batch_context["operator_idx"]), device=ctx.graded.pred.device
                ),
                None,
            ),
        )


__all__ = ["PhysicsEquivariantSSLStrategy"]
