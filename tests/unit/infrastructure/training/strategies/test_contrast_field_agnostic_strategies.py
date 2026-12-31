r"""Unit tests for the LCAH and DL-BAE training objectives.

Runs the production training step of ``AcquisitionHypernetworkStrategy`` (M3) and
``DispersionBlochAEStrategy`` (M4) without constructing a trainer.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.strategies.dispersion_bloch_ae_strategy import (
    DispersionBlochAEStrategy,
)
from spectramr.infrastructure.training.strategies.hypernetwork_strategy import (
    AcquisitionHypernetworkStrategy,
)
from spectramr.models.encoders.lcah_encoder import LCAHEncoder
from spectramr.models.losses.dispersion_monotonicity_loss import DispersionMonotonicity
from spectramr.models.losses.image.multifield_data_consistency import (
    MultiFieldDataConsistency,
)
from spectramr.models.physics_ae.disp_bloch_ae import DispersionBlochAutoencoder
from tests.unit.infrastructure.training.strategies._inline_step import inline_strategy

pytestmark = pytest.mark.unit

FIVE_FIELDS = (0.055, 0.3, 1.5, 3.0, 7.0)


def _lcah_step(
    model,
    batch: dict,
    acquisition_key: str = "acquisition",
    lipschitz_weight: float = 0.0,
    lipschitz_target: float | None = None,
) -> tuple[dict, AcquisitionHypernetworkStrategy]:
    strategy = inline_strategy(
        AcquisitionHypernetworkStrategy,
        model,
        _lcah_acquisition_key=acquisition_key,
        _lcah_block_lambda_l1=1.0,
        _lcah_lipschitz_weight=lipschitz_weight,
        _lcah_lipschitz_target=lipschitz_target,
        _lcah_report_radius=False,
    )
    losses = strategy._compute_losses_impl(
        input_batch=batch["input"], target_batch=batch["target"], epoch=0, batch=batch
    )
    return losses, strategy


class TestLCAHStep:
    @staticmethod
    def _model() -> LCAHEncoder:
        torch.manual_seed(0)
        return LCAHEncoder(in_channels=1, acq_dim=5, hidden_channels=8, out_channels=1)

    @staticmethod
    def _batch(n: int = 2) -> dict[str, torch.Tensor]:
        return {
            "input": torch.rand(n, 1, 8, 8),
            "target": torch.rand(n, 1, 8, 8),
            "acquisition": torch.rand(n, 5),
        }

    def test_returns_total_and_grad_carrying_pair(self) -> None:
        batch = self._batch()
        out, strategy = _lcah_step(self._model(), batch)
        assert "g_total_loss" in out and out["g_total_loss"].requires_grad
        assert strategy._last_prediction.shape == (2, 1, 8, 8)
        assert strategy._last_target is batch["target"]

    def test_missing_acquisition_vector_raises(self) -> None:
        """A hypernetwork with no conditioning vector is meaningless -- fail loudly."""
        batch = self._batch()
        del batch["acquisition"]
        with pytest.raises(KeyError, match="acquisition"):
            _lcah_step(self._model(), batch)

    def test_honours_a_custom_acquisition_key(self) -> None:
        batch = self._batch()
        batch["acq_vec"] = batch.pop("acquisition")
        out, _ = _lcah_step(self._model(), batch, acquisition_key="acq_vec")
        assert torch.isfinite(out["g_total_loss"])

    def test_broadcasts_a_shared_acquisition_vector(self) -> None:
        """One vector for the whole batch is a legitimate single-protocol arm."""
        batch = self._batch(3)
        batch["acquisition"] = torch.rand(5)
        _, strategy = _lcah_step(self._model(), batch)
        assert strategy._last_prediction.shape[0] == 3

    def test_lipschitz_penalty_is_added_only_when_configured(self) -> None:
        model, batch = self._model(), self._batch()
        plain, _ = _lcah_step(model, batch)
        assert "loss_lipschitz_budget" not in plain
        penalised, _ = _lcah_step(model, batch, lipschitz_weight=1.0, lipschitz_target=1e-6)
        assert "loss_lipschitz_budget" in penalised
        assert penalised["g_total_loss"].item() > plain["g_total_loss"].item()

    def test_zero_loss_when_prediction_matches_target(self) -> None:
        # eval(): in train mode the spectral-norm power iteration updates its
        # u/v vectors on every forward, so the reference pass and the scored
        # pass would use marginally different weights.
        model, batch = self._model().eval(), self._batch()
        with torch.no_grad():
            batch["target"] = model(batch["input"], batch["acquisition"])
        out, _ = _lcah_step(model, batch)
        assert out["loss_l1"].item() == pytest.approx(0.0, abs=1e-6)


class TestDispersionBlochAEStep:
    @staticmethod
    def _model() -> DispersionBlochAutoencoder:
        torch.manual_seed(0)
        return DispersionBlochAutoencoder(
            fields_present=FIVE_FIELDS,
            num_pools=1,
            hidden_channels=8,
            depth=2,
            repetition_times_s=(0.5,) * len(FIVE_FIELDS),
            echo_times_s=(0.015,) * len(FIVE_FIELDS),
        )

    def _call(self, batch, data_consistency_weight=1.0, monotonicity_weight=1.0):
        strategy = inline_strategy(
            DispersionBlochAEStrategy,
            self._model(),
            _dlbae_data_consistency=MultiFieldDataConsistency(),
            _dlbae_monotonicity=DispersionMonotonicity(),
            _dlbae_dc_weight=data_consistency_weight,
            _dlbae_mono_weight=monotonicity_weight,
        )
        out = strategy._compute_losses_impl(
            input_batch=batch.get("input"),
            target_batch=batch.get("target"),
            epoch=0,
            batch=batch,
        )
        self.graded_target = strategy._last_target
        return out

    def test_returns_both_terms_and_a_differentiable_total(self) -> None:
        out = self._call({"input": torch.rand(2, 5, 8, 8)})
        assert out["g_total_loss"].requires_grad
        assert "loss_multifield_data_consistency" in out
        assert "loss_dispersion_monotonicity" in out
        out["g_total_loss"].backward()

    def test_autoencodes_input_when_no_target_supplied(self) -> None:
        """DL-BAE is an autoencoder: the observed stack IS the reference."""
        x = torch.rand(1, 5, 6, 6)
        self._call({"input": x})
        assert torch.equal(self.graded_target, x)

    def test_uses_an_explicit_target_when_present(self) -> None:
        x, y = torch.rand(1, 5, 6, 6), torch.rand(1, 5, 6, 6)
        self._call({"input": x, "target": y})
        assert torch.equal(self.graded_target, y)

    def test_missing_input_raises(self) -> None:
        with pytest.raises(KeyError, match="multi-field stack"):
            self._call({"target": torch.rand(1, 5, 6, 6)})

    def test_weights_scale_the_respective_terms(self) -> None:
        batch = {"input": torch.rand(1, 5, 6, 6)}
        base = self._call(batch, data_consistency_weight=1.0, monotonicity_weight=0.0)
        scaled = self._call(batch, data_consistency_weight=2.0, monotonicity_weight=0.0)
        assert scaled["g_total_loss"].item() == pytest.approx(
            2.0 * base["g_total_loss"].item(), rel=1e-5
        )

    def test_monotonicity_term_sees_the_model_field_grid(self) -> None:
        """The hinge must be evaluated on sorted fields, not raw channel order."""
        out = self._call({"input": torch.rand(1, 5, 6, 6)})
        assert torch.isfinite(out["loss_dispersion_monotonicity"])
        assert out["loss_dispersion_monotonicity"].item() >= 0.0


def test_lcah_loss_needs_only_a_conditioned_forward() -> None:
    """The budget reads the parameters, so no Lipschitz method is asked of the model."""

    class Scale(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((1, 1), 3.0))

        def forward(self, x: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
            return x * self.weight

    ones = torch.ones(2, 1, 4, 4)
    batch = {"input": ones, "target": ones, "acquisition": torch.zeros(2, 5)}
    out, _ = _lcah_step(Scale(), batch, lipschitz_weight=0.5, lipschitz_target=1.0)
    assert out["loss_l1"].item() == pytest.approx(2.0)
    assert out["g_total_loss"].item() == pytest.approx(2.0 + 0.5 * 2.0)
