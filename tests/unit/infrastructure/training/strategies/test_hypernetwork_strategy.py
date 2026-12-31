"""LCAH strategy wiring: the acquisition vector reaches train and validation, and the radius is reported (#2193)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.hypernetwork_loss import (
    acquisition_vector,
    require_finite_acquisition,
)
from spectramr.infrastructure.training.strategies.hypernetwork_strategy import (
    AcquisitionHypernetworkStrategy,
)
from spectramr.models.encoders.lcah_encoder import LCAHEncoder


def _metadata(n: int = 2) -> dict[str, torch.Tensor]:
    return {
        "TE": torch.full((n,), 98.0),
        "TR": torch.full((n,), 7500.0),
        "TI": torch.full((n,), 1655.0),
        "FA": torch.full((n,), 160.0),
        "B0": torch.full((n,), 0.3),
        "contrast_type": ["inversion_recovery"] * n,
    }


def _strategy() -> AcquisitionHypernetworkStrategy:
    torch.manual_seed(0)
    strategy = object.__new__(AcquisitionHypernetworkStrategy)
    strategy.loop_state = LoopState()
    strategy.env = SimpleNamespace(
        generator=LCAHEncoder(in_channels=1, acq_dim=5, hidden_channels=8, out_channels=1)
    )
    strategy._lcah_acquisition_key = "acquisition"
    strategy._lcah_block_lambda_l1 = 1.0
    strategy._loss_weight_table = {}
    strategy._lcah_lipschitz_weight = 0.0
    strategy._lcah_lipschitz_target = None
    strategy._lcah_report_radius = True
    strategy._lcah_train_phi = []
    return strategy


class TestAcquisitionVector:
    def test_stacks_the_metadata_dict_in_canonical_order(self) -> None:
        phi = acquisition_vector({"acquisition_metadata": _metadata(3)})
        assert phi.shape == (3, 5)
        assert torch.allclose(phi[0], torch.tensor([98.0, 7500.0, 1655.0, 160.0, 0.3]))

    def test_a_direct_vector_wins(self) -> None:
        direct = torch.rand(2, 5)
        batch = {"acquisition": direct, "acquisition_metadata": _metadata()}
        assert acquisition_vector(batch) is direct

    def test_missing_source_raises(self) -> None:
        with pytest.raises(KeyError, match="acquisition_metadata"):
            acquisition_vector({"input": torch.rand(2, 1, 4, 4)})

    def test_missing_field_raises(self) -> None:
        meta = _metadata()
        del meta["TI"]
        with pytest.raises(KeyError, match="TI"):
            acquisition_vector({"acquisition_metadata": meta})

    def test_nan_vector_is_refused(self) -> None:
        meta = _metadata()
        meta["TI"] = torch.full((2,), float("nan"))
        with pytest.raises(ValueError, match="not finite"):
            require_finite_acquisition(acquisition_vector({"acquisition_metadata": meta}))


class TestTrainingStep:
    def test_trains_on_the_prepared_tensors_not_the_raw_batch(self) -> None:
        strategy = _strategy()
        prepared = torch.rand(2, 1, 8, 8)
        # A raw input of the wrong width would fail the 1-channel conv if it were used.
        raw = {"input": torch.rand(2, 4, 8, 8), "acquisition_metadata": _metadata()}
        out = strategy._compute_losses_impl(
            input_batch=prepared, target_batch=torch.rand(2, 1, 8, 8), epoch=0, batch=raw
        )
        assert torch.isfinite(out["g_total_loss"])
        assert strategy._last_prediction.shape == (2, 1, 8, 8)
        assert strategy._lcah_train_phi[0].shape == (2, 5)


class TestValidation:
    def test_forward_is_conditioned_on_the_context_vector(self) -> None:
        strategy = _strategy()
        x = torch.rand(2, 1, 8, 8)
        phi = acquisition_vector({"acquisition_metadata": _metadata()})
        with torch.no_grad():
            a = strategy._validation_forward(x, {"acquisition": phi})
            b = strategy._validation_forward(x, {"acquisition": phi * 2.0})
        assert a.shape == (2, 1, 8, 8)
        # The certificate is reported for the largest input graded, not a nominal one.
        assert torch.isclose(strategy._lcah_input_rms, x.square().mean(dim=(1, 2, 3)).max().sqrt())  # ty: ignore[invalid-argument-type]
        assert not torch.allclose(a, b)

    def test_misaligned_vector_rows_are_refused(self) -> None:
        strategy = _strategy()
        with pytest.raises(ValueError, match="refusing to broadcast"):
            strategy._validation_forward(torch.rand(4, 1, 8, 8), {"acquisition": torch.rand(3, 5)})

    def test_radius_is_zero_on_the_support_and_positive_off_it(self) -> None:
        strategy = _strategy()
        phi = acquisition_vector({"acquisition_metadata": _metadata()})
        strategy._lcah_train_phi = [phi, phi.clone()]
        on = strategy._certificate_metrics(phi, 1.0)
        off = strategy._certificate_metrics(phi + torch.tensor([10.0, 0.0, 0.0, 0.0, 0.0]), 1.0)
        assert on["val_lcah_certified_radius"] == 0.0
        assert off["val_lcah_certified_radius"] > 0.0
        assert off["val_lcah_lipschitz_product"] > 0.0
        # The duplicated support collapses to the one distinct protocol.
        assert strategy._lcah_train_phi[0].shape == (1, 5)

    def test_no_support_yet_reports_nothing(self) -> None:
        strategy = _strategy()
        phi = acquisition_vector({"acquisition_metadata": _metadata()})
        assert strategy._certificate_metrics(phi, 1.0) == {}


def test_acquisition_vector_reads_the_image_collates_per_sample_dicts() -> None:
    """The production image collate leaves ``acquisition_metadata`` as one dict per sample."""
    rows = [
        {"TE": 18.4, "TR": 500.0, "TI": 0.0, "FA": 180.0, "B0": 0.3},
        {"TE": 98.0, "TR": 7500.0, "TI": 1655.0, "FA": 160.0, "B0": 0.3},
    ]
    phi = acquisition_vector({"acquisition_metadata": rows})
    assert torch.allclose(phi, torch.tensor([list(r.values()) for r in rows]))


class TestBlockMatchesModel:
    """`training.acq_hypernetwork` describes the network `model.*` builds."""

    def _cfg(self, **kw):
        from spectramr.config.schemas.training.acq_hypernetwork import AcqHypernetworkConfig

        return AcqHypernetworkConfig(**kw)

    def test_agreeing_block_passes(self) -> None:
        from spectramr.infrastructure.training.strategies.hypernetwork_loss import (
            require_block_matches_model,
        )

        require_block_matches_model(self._cfg(hyper_layers=3), 3, "lcah_encoder")

    def test_a_depth_the_model_was_not_built_with_is_refused(self) -> None:
        from spectramr.infrastructure.training.strategies.hypernetwork_loss import (
            require_block_matches_model,
        )

        with pytest.raises(ValueError, match="hyper_layers=3"):
            require_block_matches_model(self._cfg(hyper_layers=3), 2, "lcah_encoder")

    def test_a_backbone_other_than_the_model_type_is_refused(self) -> None:
        from spectramr.infrastructure.training.strategies.hypernetwork_loss import (
            require_block_matches_model,
        )

        with pytest.raises(ValueError, match="target_backbone"):
            require_block_matches_model(self._cfg(), 2, "configurable_unet")


def _bound(*, block: dict, l1_weight: float | None) -> AcquisitionHypernetworkStrategy:
    strategy = object.__new__(AcquisitionHypernetworkStrategy)
    strategy._verify_strategy_config = lambda: None
    image_losses = [] if l1_weight is None else [SimpleNamespace(name="l1", weight=l1_weight)]
    strategy.config = SimpleNamespace(
        training=SimpleNamespace(
            acq_hypernetwork=SimpleNamespace(
                hyper_layers=2, target_backbone="lcah_encoder", acquisition_key="acquisition", **block
            )
        ),
        model=SimpleNamespace(model_type="lcah_encoder", model_kwargs={}),
        losses=SimpleNamespace(
            image_losses=image_losses,
            reconstruction=SimpleNamespace(warmup_iterations=0, warmup_losses=None),
        ),
    )
    strategy._setup_strategy_specific_components()
    return strategy


def _l1_read(strategy) -> float:
    from spectramr.models.losses.weights import build_loss_weight_table

    strategy._loss_weight_table = build_loss_weight_table(strategy.config.losses)
    strategy.loop_state = SimpleNamespace(iteration=0, loss_weight_overrides={})
    return strategy._live_or_static_weight("l1", strategy._lcah_block_lambda_l1)


def test_the_block_is_the_l1_weight_when_losses_declare_none() -> None:
    block = {"lambda_l1": 2.0, "lipschitz_weight": 0.0, "lipschitz_target": None}
    assert _l1_read(_bound(block=block, l1_weight=None)) == 2.0


def test_declared_and_block_l1_weights_that_agree_resolve() -> None:
    block = {"lambda_l1": 3.0, "lipschitz_weight": 0.0, "lipschitz_target": None}
    assert _l1_read(_bound(block=block, l1_weight=3.0)) == 3.0


def test_a_disagreeing_l1_weight_is_refused_not_silently_won_by_losses() -> None:
    from spectramr.domain.exceptions import ConfigurationError

    block = {"lambda_l1": 1.0, "lipschitz_weight": 0.0, "lipschitz_target": None}
    with pytest.raises(ConfigurationError, match="'l1'"):
        _l1_read(_bound(block=block, l1_weight=3.0))


def test_a_lipschitz_weight_without_a_target_is_refused() -> None:
    block = {"lambda_l1": 1.0, "lipschitz_weight": 0.5, "lipschitz_target": None}
    with pytest.raises(ValueError, match="lipschitz_target"):
        _bound(block=block, l1_weight=1.0)


def test_certificate_host_reads_do_not_grow_with_the_protocol_count() -> None:
    from tests.utils.host_reads import host_reads

    strategy = _strategy()
    strategy.env.generator.eval()
    support = torch.rand(3, 5)

    def reads(rows: int) -> int:
        strategy._lcah_train_phi = [support]
        phi = torch.rand(rows, 5, generator=torch.Generator().manual_seed(rows))
        return host_reads(lambda: strategy._certificate_metrics(phi, 1.0))

    assert reads(8) == reads(1)


def test_certificate_metrics_match_the_per_protocol_radius() -> None:
    strategy = _strategy()
    strategy.env.generator.eval()
    strategy._lcah_train_phi = [torch.rand(3, 5)]
    phi = torch.rand(4, 5)
    radii = torch.stack([strategy.certified_radius_for(row, 1.0) for row in phi])
    out = strategy._certificate_metrics(phi, 1.0)
    assert out["val_lcah_certified_radius"] == float(radii.mean())
    assert out["val_lcah_certified_radius_max"] == float(radii.max())
