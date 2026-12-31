r"""SE(3)-equivariant DC-navigator training strategy (B-3 of the VF campaign).

Trains :class:`spectramr.models.navigation.se3_equivariant_dc_navigator.SE3EquivariantDCNavigator`
to undo synthetic rigid-body motion. Mirrors the motion-meta / VF pipeline:

1. take a clean fully-sampled anatomy target;
2. synthesise a random rigid motion trajectory and corrupt the anatomy with the
   :class:`KinematicForwardOperator` (producing motion-corrupted k-space);
3. forward the corrupted image + measured k-space through the navigator;
4. evaluate the YAML-declared reconstruction losses (routed by tensor domain,
   exactly like the VF strategy) plus the SE(3) equivariance-defect *monitoring*
   loss on the navigator's motion latent.

Composes :class:`BaseTrainingStrategy` (already mixes in :class:`KspaceMixin`)
with :class:`ReconstructionMixin` and :class:`AdversarialMixin`. The adversarial
mixin is inherited so an optional discriminator can be enabled via the config;
when no discriminator is present the strategy runs as a pure reconstruction loop.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.seed_lookup import stream_seed
from spectramr.core.seed_streams import SeedStream
from spectramr.data.plane_spec.patch_plan import declared_patch_size
from spectramr.infrastructure.physics.fft_ops import _to_complex, fft2c, ifft2c
from spectramr.infrastructure.physics.kinematic_forward import KinematicForwardOperator
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.mixins.adversarial import AdversarialMixin
from spectramr.infrastructure.training.strategies.mixins.reconstruction import (
    ReconstructionMixin,
)
from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
    bind_builder_losses,
    declared_domain_losses,
)
from spectramr.infrastructure.training.utils.metric_data_range import (
    physical_unit_slice_data_range,
    registered_psnr,
)
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.computers.base import LossOutput
from spectramr.models.losses.registry import create_loss

from .engine import LossInputs, LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin, ObjectiveComputer
from .engine.protocols import DeclaredLossComputer
from .engine.terms import Term

logger = logging.getLogger(__name__)

_EQ_DEFECT_COMPONENT = "se3_equivariance_defect"


class SE3EquivariantNavigatorStrategy(
    InlineObjectiveMixin, BaseTrainingStrategy, ReconstructionMixin, AdversarialMixin
):
    """Training strategy for the SE(3)-equivariant DC-navigator.

    Attributes:
        kinematic_op: Differentiable rigid-motion forward operator.
        _loss_entries: ``(name, domain)`` declared reconstruction losses; their
            LossBuilder instances are bound from ``env.losses`` on the first step.
        _eq_defect: SE(3) equivariance-defect monitoring loss (or None).
        _lambda_eq: weight on the equivariance-defect monitoring term.
    """

    validation_skips_input_preparation = (
        "validation corrupts the target with a fixed motion seed, as training does"
    )

    capabilities = StrategyCapabilities(
        paradigm="se3_equivariant_navigator",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "It corrupts the target with a simulated rigid motion and passes the measured "
        "k-space to the generator."
    )

    # #183: the training step never scores train_* metrics; declare none.
    reports_train_metrics = False

    # parallel_compat: Calls generator.estimate_motion_latent outside the wrapped forward, so
    # DDP/ZeRO reduce no gradient for it and FSDP reads a shard.
    parallel_compat = frozenset()

    def __init__(
        self,
        env: Any,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(env=env, device=device, **kwargs)
        # No second ``self._setup_strategy_specific_components()``: the base __init__
        # already runs it, and it is not idempotent once it adds optimizer param groups.

    # ------------------------------------------------------------------
    def _setup_strategy_specific_components(self) -> None:
        """Build the kinematic operator, the losses, and read SE(3) knobs."""
        us = getattr(self.config, "undersampling", None)
        if us is not None and not us.declares_no_acceleration:
            raise ValueError(
                "SE3EquivariantNavigatorStrategy trains from the fully sampled target and applies its own learned "
                "trajectory; undersampling.base_acceleration/max_acceleration must both be 1.0 "
                "(the loader would otherwise mask an input this strategy never reads)."
            )
        nav_cfg = getattr(self.config.training, "se3_equivariant_navigator", None)
        if nav_cfg is None:
            raise ValueError(
                "SE3EquivariantNavigatorStrategy requires a training.se3_equivariant_navigator "
                "block; write the schema defaults out explicitly."
            )
        # Image size from data config (SSOT).
        _ps = declared_patch_size(self.config.data.sampling, "the SE(3) navigator strategy")
        _is = getattr(self.config.data, "image_size", None)
        if _ps and len(_ps) >= 2:
            img_size = (int(_ps[0]), int(_ps[1]))
        elif isinstance(_is, (list, tuple)) and len(_is) >= 2:
            img_size = (int(_is[0]), int(_is[1]))
        elif isinstance(_is, int):
            img_size = (int(_is), int(_is))
        else:
            img_size = (256, 256)

        self.kinematic_op = KinematicForwardOperator(
            im_size=img_size, nufft_backend=self.config.data.nufft_backend
        ).to(self.device)

        # ── Reconstruction losses routed by tensor domain (VF convention) ──
        self._loss_entries = declared_domain_losses(
            self.config, ("kspace", "image", "complex"), type(self).__name__
        )
        self._bound_losses: list[tuple[str, torch.nn.Module, str]] | None = None

        # No silent L2 fallback (CLAUDE.md #9).
        if not self._loss_entries:
            raise ValueError(
                "[SE3EquivariantNavigatorStrategy] No enabled reconstruction losses "
                "found. Declare at least one entry under "
                "losses.{image,complex,kspace}_losses. Refusing to fall back to an "
                "implicit L2 — silent fallbacks are forbidden."
            )

        # ── SE(3) equivariance-defect monitoring loss ──
        group = nav_cfg.group
        # The defect loss samples rotations in the same plane the warp uses;
        # SE3 navigator → full SO3 probe, SO3-only → SO3 probe too.
        probe_group = "SO3" if str(group) in ("SO3", "SE3") else "SO2"
        self._eq_defect, self._eq_provenance = self._build_eq_defect(nav_cfg, probe_group)
        # SE(3)-equivariance weight lives on the se3 nav block (extra="forbid",
        # validated). The old read from losses.reconstruction was silently
        # dropped — that schema is extra="ignore" with no such field, so the
        # YAML value never reached the strategy (the objective was monitoring
        # at weight 0.0 regardless of config).
        self._lambda_eq = float(nav_cfg.lambda_se3_equivariance)

        logger.info(
            "[SE3EquivariantNavigatorStrategy] losses=%s, group=%s, lambda_eq=%.3g",
            [f"{n}@{d}" for n, d in self._loss_entries],
            group,
            self._lambda_eq,
        )

    def _build_eq_defect(
        self, nav_cfg: Any, probe_group: str
    ) -> tuple[torch.nn.Module, dict[str, Any]]:
        """The defect loss with its probe knobs and a run-seed-derived rotation seed."""
        # One stream per run: the probe rotations follow run.seed, not a literal.
        seed = stream_seed(SeedStream.STRATEGY_RNG, _EQ_DEFECT_COMPONENT)
        loss = create_loss(
            "se3_equivariance_defect",
            group=probe_group,
            num_rotations=nav_cfg.equivariance_num_rotations,
            reduction=nav_cfg.equivariance_reduction,
            seed=seed,
        ).to(self.device)
        provenance = {
            "map": "generator.refine_motion_latent (equivariant Mamba stack, latent -> latent)",
            "probe_group": probe_group,
            "num_rotations": nav_cfg.equivariance_num_rotations,
            "reduction": nav_cfg.equivariance_reduction,
            "seed": seed,
            "seed_stream": f"{SeedStream.STRATEGY_RNG.value}/{_EQ_DEFECT_COMPONENT}",
        }
        return loss, provenance

    # ------------------------------------------------------------------
    @staticmethod
    def _complex_to_real(t: torch.Tensor) -> torch.Tensor:
        """Complex ``[B, C, H, W]`` → real-interleaved ``[B, 2C, H, W]``."""
        if not torch.is_complex(t):
            return t
        b, c, h, w = t.shape
        out = torch.empty(b, c * 2, h, w, device=t.device, dtype=torch.float32)
        out[:, 0::2] = t.real
        out[:, 1::2] = t.imag
        return out

    def _weighted_loss_specs(self) -> list[tuple[str, torch.nn.Module, float, str]]:
        """``(name, builder instance, weight at this step, domain)`` for each declared loss."""
        if self._bound_losses is None:
            self._bound_losses = bind_builder_losses(
                getattr(self.env, "losses", None), self._loss_entries, type(self).__name__
            )
        iteration = resolve_loop_iteration(self)
        return [
            (name, fn, self._get_loss_weight(name, iteration=iteration), domain)
            for name, fn, domain in self._bound_losses
        ]

    def _apply_domain_losses(
        self,
        loss_specs: list[tuple[str, torch.nn.Module, float, str]],
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Evaluate each ``(name, fn, weight, domain)`` on its declared tensor domain."""
        pred_c = _to_complex(pred)
        target_c = _to_complex(target)
        pred_mag = pred_c.abs()
        target_mag = target_c.abs()

        g_total = torch.zeros((), device=self.device)
        loss_dict: dict[str, torch.Tensor] = {}
        kspace_cache: tuple[torch.Tensor, torch.Tensor] | None = None

        for name, loss_fn, weight, domain in loss_specs:
            if domain == "complex":
                p, t = pred_c, target_c
            elif domain == "kspace":
                if kspace_cache is None:
                    kspace_cache = (fft2c(pred_c), fft2c(target_c))
                p, t = kspace_cache
            else:  # image / magnitude
                p, t = pred_mag, target_mag
            loss_val = loss_fn(p, t)
            g_total = g_total + weight * loss_val
            loss_dict[f"loss_{name}"] = loss_val.detach()
        return g_total, loss_dict

    # ------------------------------------------------------------------
    def _corrupt_and_forward(
        self,
        target_batch: torch.Tensor,
        *,
        seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Synthesise motion, corrupt the target, and run the navigator.

        Returns ``(pred_ri, target_ri, corrupted_kspace_ri)`` all real-interleaved.
        """
        target_complex = _to_complex(target_batch)
        # The data is k-space (``dataset_type: kspace``); the kinematic operator,
        # the loss and the cached visuals are all image-domain, so bring the
        # target into image domain once. Without this the REAL reference rendered
        # as raw |k-space| and the corruption/forward produced a black FAKE
        # (exp_p3, smoke audit 2026-06-13). Idempotent for image-domain data.
        target_complex = self._ensure_image_domain_target(target_complex)
        b = target_complex.shape[0]

        # Random rigid motion (deterministic when ``seed`` given, for val).
        # Uses a SCOPED torch.Generator (repo convention) instead of the old
        # global torch.manual_seed + CPU/CUDA RNG save/restore bracket — the
        # bracket copied the full CUDA RNG state on every seeded val call and
        # still mutated global state mid-call. The scoped generator touches
        # no global stream at all.
        gen: torch.Generator | None = None
        if seed is not None:
            if getattr(self, "_val_motion_generator", None) is None:
                self._val_motion_generator = torch.Generator(device="cpu")
            gen = self._val_motion_generator
            gen.manual_seed(seed)
        theta = self.kinematic_op.generate_random_motion(
            batch_size=b,
            max_translation=5.0,
            max_rotation=0.05,
            motion_type="smooth",
            device=self.device,
            generator=gen,
        )

        corrupted_kspace = self.kinematic_op(target_complex, theta)
        corrupted_image = ifft2c(corrupted_kspace)

        corrupted_ri = self._complex_to_real(corrupted_image)
        corrupted_ksp_ri = self._complex_to_real(corrupted_kspace)

        pred = self.generator_model(corrupted_ri, kspace_measured=corrupted_ksp_ri)
        target_ri = self._complex_to_real(target_complex)
        return pred, target_ri, corrupted_ksp_ri

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        target = step.target_batch
        if target.ndim == 5:
            target = target[..., target.shape[-1] // 2]
        return PreparedInputs(target)

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        pred, target_ri, corrupted_ksp_ri = self._corrupt_and_forward(prepared.model_input)
        return Prediction(pred, intermediates=[target_ri, corrupted_ksp_ri])

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        return LossInputs(pred=prediction.output, target=prediction.intermediates[0])

    def _step_computer(
        self, terms: tuple[LossTerm, ...]
    ) -> tuple[DeclaredLossComputer, dict[str, Any]]:
        return ObjectiveComputer(self, self._score_declared), {}

    def _score_declared(self, pred: torch.Tensor, target: torch.Tensor, **_: Any) -> LossOutput:
        total, components = self._apply_domain_losses(self._weighted_loss_specs(), pred, target)
        return LossOutput(total=total, components=components)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """The equivariance defect; a pure monitor at weight 0."""
        if self._eq_defect is None or not hasattr(self.generator_model, "refine_motion_latent"):
            return ()
        weight = self._lambda_eq if self._lambda_eq > 0 else None
        return (Term("loss_se3_equivariance", self._equivariance_defect, weight),)

    def _equivariance_defect(self, ctx: StepContext) -> torch.Tensor:
        """Defect of the latent-to-latent Mamba stack under Ad_R; the loss acts on [B, L, 6]."""
        gen = self.generator_model
        # No graph at weight 0, so the monitor adds no backward cost.
        with torch.set_grad_enabled(self._lambda_eq > 0 and torch.is_grad_enabled()):
            z = gen.encode_motion_latent(ctx.prediction.intermediates[1])  # [B, L, 6]
            return self._eq_defect(z, lie_input=z, equivariant_fn=gen.refine_motion_latent)

    def _snapshot_context(self) -> dict[str, Any]:
        """Stamp the equivariance-probe settings into the snapshot provenance."""
        extra = super()._snapshot_context()
        extra["se3_equivariance"] = {**self._eq_provenance, "lambda": self._lambda_eq}
        return extra

    # ------------------------------------------------------------------
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Validate with a fixed motion seed and report PSNR + configured metrics."""
        target = self._validation_chained_target(target_batch)
        if target.ndim == 5:
            mid = target.shape[-1] // 2
            target = target[..., mid]

        with torch.no_grad():
            pred, target_ri, _ = self._corrupt_and_forward(target, seed=1234)

            pred_mag = _to_complex(pred).abs()
            target_mag = _to_complex(target_ri).abs()
            peaks = physical_unit_slice_data_range(target_mag)
            psnr = registered_psnr(self.config, pred_mag, target_mag, default_range=peaks)

            self._last_visual_pred = pred_mag.detach().cpu()
            self._last_visual_target = target_mag.detach().cpu()

        result: dict[str, float] = {"val_psnr": float(psnr)}

        computer = getattr(self, "validation_metrics_computer", None)
        if computer is not None:
            result.update({k: float(v) for k, v in computer.compute(pred_mag, target_mag).items()})
        return result


__all__ = ["SE3EquivariantNavigatorStrategy"]
