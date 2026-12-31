"""q-Space Diffusion MRI Strategy (PR-17 / L4).

Plan: TODO/backlog_paradigm_expansion_roadmap.md §PR-17.

Diffusion-weighted MRI reconstruction with a real spherical-harmonic
angular regulariser instead of the previous angular-finite-difference
proxy.

Wired components:

- :func:`build_sh_basis_unit_sphere` — assembles a real-valued SH
  basis matrix ``Y ∈ R^{N×K}`` for the ``N`` diffusion directions in
  ``batch["b_vectors"]`` (the key ``LoadDWIMetadata`` writes; #350).
- :meth:`fit_sh_coefs` — least-squares projection of the per-voxel
  signal onto the SH basis.
- Loss = parent recon + λ_smooth · ‖Δ_SO3 Y c‖²
       + λ_b0 · ‖S(b=0) − M0‖₁     (b=0 anchor)
       + λ_sparse · ‖high-order SH coefs‖₁  (angular sparsity)
"""

from __future__ import annotations

import functools
import logging
import math
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage, Regime, Task
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.elementary import shared_loss

from .engine import LossTerm
from .engine.terms import PredictionTerm
from .reconstruction import ReconstructionTrainingStrategy

logger = logging.getLogger(__name__)

#: The constant spherical harmonic, ``1 / (2 sqrt(pi))``.
_Y00 = 0.5 / math.sqrt(math.pi)


def build_sh_basis_unit_sphere(
    bvecs: torch.Tensor, max_order: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Real spherical-harmonic basis evaluated at unit-vector directions.

    bvecs: (N, 3).  Returns (Y (N, K), order_per_col (K,)).
    Uses Descoteaux 2007 real-SH basis.
    """
    bvecs = bvecs / bvecs.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    x, y, z = bvecs[:, 0], bvecs[:, 1], bvecs[:, 2]
    theta = torch.acos(z.clamp(-1.0, 1.0))
    phi = torch.atan2(y, x)

    cols: list[torch.Tensor] = []
    orders: list[int] = []
    for L in range(0, max_order + 1, 2):
        for m in range(-L, L + 1):
            P_lm = _legendre_assoc(L, abs(m), torch.cos(theta))
            norm = math.sqrt(
                (2 * L + 1)
                / (4 * math.pi)
                * math.factorial(L - abs(m))
                / math.factorial(L + abs(m))
            )
            if m < 0:
                col = math.sqrt(2.0) * norm * P_lm * torch.sin(abs(m) * phi)
            elif m == 0:
                col = norm * P_lm
            else:
                col = math.sqrt(2.0) * norm * P_lm * torch.cos(m * phi)
            cols.append(col)
            orders.append(L)
    Y = torch.stack(cols, dim=1)
    return Y, torch.tensor(orders, device=bvecs.device, dtype=torch.float32)


def _legendre_assoc(L: int, m: int, x: torch.Tensor) -> torch.Tensor:
    """Associated Legendre polynomial P_L^m(x), m ≥ 0.  Recurrence-stable."""
    pmm = torch.ones_like(x)
    if m > 0:
        somx2 = torch.sqrt((1.0 - x) * (1.0 + x))
        fact = 1.0
        for _ in range(m):
            pmm = pmm * (-fact) * somx2
            fact += 2.0
    if m == L:
        return pmm
    pmmp1 = x * (2 * m + 1) * pmm
    if m + 1 == L:
        return pmmp1
    pll = torch.zeros_like(x)
    for ll in range(m + 2, L + 1):
        pll = ((2 * ll - 1) * x * pmmp1 - (ll + m - 1) * pmm) / (ll - m)
        pmm = pmmp1
        pmmp1 = pll
    return pll


def _shared_directions(b_vectors: Any) -> torch.Tensor:
    """Reduce collated gradient directions to the shared ``(N, 3)`` SH basis needs.

    ``LoadDWIMetadata`` attaches ``(N, 3)`` per subject; the default collate stacks
    those to ``(B, N, 3)``. All samples in a batch must share the SAME directions to
    share one spherical-harmonic basis, so a heterogeneous batch (mixed protocols)
    RAISES rather than silently picking or averaging one sample's directions.
    Homogeneous batching (one acquisition protocol) is the realistic single-dataset
    case; ragged per-sample direction sets are a documented follow-up (not silently
    reduced here).
    """
    t = torch.as_tensor(b_vectors, dtype=torch.float32)
    if t.dim() == 2:  # (N, 3) — already a single direction set
        dirs = t
    elif t.dim() == 3:  # (B, N, 3) — collated; require homogeneity across the batch
        if not torch.allclose(t, t[:1].expand_as(t), atol=1e-5):
            raise ValueError(
                "QSpaceDiffusionStrategy: heterogeneous 'b_vectors' across the batch "
                "— samples have different diffusion directions and cannot share one "
                "SH basis. Batch by acquisition protocol (per-sample bases are a "
                "documented follow-up)."
            )
        dirs = t[0]
    else:
        raise ValueError(f"'b_vectors' must be (N, 3) or (B, N, 3); got shape {tuple(t.shape)}.")
    if dirs.shape[-1] != 3:
        raise ValueError(f"'b_vectors' last dim must be 3 (x, y, z); got {tuple(dirs.shape)}.")
    return dirs


class QSpaceDiffusionStrategy(ReconstructionTrainingStrategy):
    """SH-regularised diffusion MRI reconstruction."""

    #: Diffusion-weighted MRI: a real Descoteaux-2007 spherical-harmonic basis is
    #: built from batch['b_vectors'] (the diffusion-encoding directions --
    #: Axis.DIFFUSION_ENCODING, the profile's required axis) and regularised by a
    #: Laplace-Beltrami angular penalty. Reads the exact key LoadDWIMetadata writes
    #: and raises if it is absent (#350 — was 'bvecs', which nothing produced).
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        paradigm="qspace_diffusion",
        workflows=frozenset({Regime.DIFFUSION_WEIGHTED}),
        tasks=frozenset({Task.RECONSTRUCTION}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    sh_max_order: int = 4
    lambda_smooth: float = 1e-3
    lambda_b0: float = 0.1
    lambda_sparse_high: float = 1e-4

    def _setup_strategy_specific_components(self) -> None:
        """Resolve SH-regularisation knobs from the typed
        ``training.qspace_diffusion`` block (pitfall #15: read + validate +
        stamp); fall back to the class-attribute defaults when absent."""
        super()._setup_strategy_specific_components()
        cfg = getattr(self.config.training, "qspace_diffusion", None)
        if cfg is not None:
            self.sh_max_order = int(cfg.sh_max_order)
            self.lambda_smooth = float(cfg.lambda_smooth)
            self.lambda_b0 = float(cfg.lambda_b0)
            self.lambda_sparse_high = float(cfg.lambda_sparse_high)
        logger.info(
            "QSpaceDiffusionStrategy knobs (source=%s): sh_max_order=%d, "
            "lambda_smooth=%.4g, lambda_b0=%.4g, lambda_sparse_high=%.4g",
            "config" if cfg is not None else "defaults",
            self.sh_max_order,
            self.lambda_smooth,
            self.lambda_b0,
            self.lambda_sparse_high,
        )

    def fit_sh_coefs(self, signal: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """Least-squares projection of (B, N_dir, H, W) → (B, K, H, W)."""
        B, N, H, W = signal.shape
        flat = signal.permute(0, 2, 3, 1).reshape(-1, N)  # (B*H*W, N)
        coefs, *_ = torch.linalg.lstsq(
            Y.unsqueeze(0).expand(flat.shape[0], -1, -1), flat.unsqueeze(-1)
        )
        coefs = coefs.squeeze(-1)
        return coefs.view(B, H, W, -1).permute(0, 3, 1, 2)

    def _plan_step(
        self, step: TrainingStepInput
    ) -> tuple[TrainingStepInput, tuple[LossTerm, ...]]:
        """The angular regularisers, on a batch that carries diffusion directions."""
        batch = self._resolve_legacy_batch(step.input_batch, step.extras)
        step, terms = super()._plan_step(step)
        loaded = read_batch_field(batch, "dwi_signal", "prediction")
        if loaded is not None and loaded.dim() != 4:
            loaded = None
        b_vectors = read_batch_field(batch, "b_vectors")
        if b_vectors is None:
            if loaded is None:
                return step, terms  # not a diffusion batch: the angular terms do not apply
            raise ValueError(
                "QSpaceDiffusionStrategy: the batch has a (B, N_dir, H, W) diffusion "
                "signal but no 'b_vectors' (gradient directions), so the SH / "
                "Laplace-Beltrami regulariser cannot run. Ensure LoadDWIMetadata is "
                "in the transform pipeline (it attaches 'b_vectors')."
            )
        basis, orders = build_sh_basis_unit_sphere(
            _shared_directions(b_vectors), max_order=self.sh_max_order
        )

        @functools.cache  # one least-squares fit per step
        def coefs(pred: torch.Tensor) -> torch.Tensor:
            signal = self._diffusion_signal(pred, loaded, n_directions=basis.shape[0])
            return self.fit_sh_coefs(signal, basis.to(signal.device))

        def laplace_beltrami(pred: torch.Tensor) -> torch.Tensor:
            c = coefs(pred)
            w = (orders * (orders + 1.0)).to(c.device).view(1, -1, 1, 1)
            return shared_loss("sh_laplace_beltrami")(c, w)

        own = [PredictionTerm("loss_sh_laplace_beltrami", laplace_beltrami, self.lambda_smooth)]
        m0_map = read_batch_field(batch, "M0_map")
        if m0_map is not None:
            # The isotropic signal is c_00 * Y_00, not the coefficient itself.
            own.append(
                PredictionTerm(
                    "loss_b0_anchor",
                    lambda pred: shared_loss("l1")(coefs(pred)[:, 0:1] * _Y00, m0_map),
                    self.lambda_b0,
                )
            )
        if basis.shape[1] > 6:
            own.append(
                PredictionTerm(
                    "loss_sh_sparse_high",
                    lambda pred: shared_loss("sh_high_order_l1")(coefs(pred)),
                    self.lambda_sparse_high,
                )
            )
        return step, (*terms, *own)

    @staticmethod
    def _diffusion_signal(
        pred: torch.Tensor, loaded: torch.Tensor | None, *, n_directions: int
    ) -> torch.Tensor:
        """The ``(B, N_dir, H, W)`` signal to regularise: this step's prediction when it is one.

        A signal read from the batch is loader data, so its penalties cannot train the generator.
        """
        if pred.dim() == 4 and pred.shape[1] == n_directions:
            return pred
        if loaded is None:
            raise ValueError(
                f"QSpaceDiffusionStrategy: the batch declares {n_directions} diffusion directions, "
                f"but the prediction {tuple(pred.shape)} has no channel per direction and the batch carries no "
                "'dwi_signal', so the angular regulariser has nothing to act on."
            )
        return loaded
