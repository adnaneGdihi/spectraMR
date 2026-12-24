r"""Unit tests for the contrast/field-agnostic bundle training schemas.

Targets ``spectramr.config.schemas.training.acq_hypernetwork`` (M3 LCAH),
``spectramr.config.schemas.training.dispersion_bloch_ae`` (M4 DL-BAE) and
``spectramr.config.schemas.training.mcgi`` (M2 MCGI).

All three are ``frozen``/``extra="forbid"`` per the config non-negotiable.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training import (
    AcqHypernetworkConfig,
    DispersionBlochAEConfig,
    MCGIConfig,
)

pytestmark = pytest.mark.unit


class TestAcqHypernetworkConfig:
    def test_defaults_keep_the_certificate_valid(self) -> None:
        cfg = AcqHypernetworkConfig()
        assert cfg.acquisition_key == "acquisition"

    @pytest.mark.parametrize("key", ["spectral_norm", "hyper_hidden"])
    def test_the_duplicates_of_model_kwargs_are_refused(self, key: str) -> None:
        """model.model_kwargs builds the network; the block must not repeat it."""
        assert key not in AcqHypernetworkConfig.model_fields
        with pytest.raises(ValidationError, match=r"model\.model_kwargs"):
            AcqHypernetworkConfig(**{key: True})

    def test_frozen(self) -> None:
        cfg = AcqHypernetworkConfig()
        with pytest.raises(ValidationError):
            cfg.lipschitz_weight = 1.0

    def test_rejects_unknown_key(self) -> None:
        with pytest.raises(ValidationError):
            AcqHypernetworkConfig(spectral_normalisation=True)

    def test_rejects_non_positive_lipschitz_target(self) -> None:
        with pytest.raises(ValidationError):
            AcqHypernetworkConfig(lipschitz_target=0.0)


class TestDispersionBlochAEConfig:
    def test_defaults(self) -> None:
        cfg = DispersionBlochAEConfig()
        assert cfg.monotonicity_weight == 1.0 and cfg.data_consistency_weight == 1.0

    def test_model_owned_keys_are_refused(self) -> None:
        """num_pools / fields_present are model.model_kwargs, the one owner."""
        with pytest.raises(ValidationError, match=r"model\.model_kwargs\.fields_present"):
            DispersionBlochAEConfig(fields_present=(0.3, 1.5, 3.0))

    def test_frozen(self) -> None:
        cfg = DispersionBlochAEConfig()
        with pytest.raises(ValidationError):
            cfg.monotonicity_weight = 2.0


class TestMCGIConfig:
    def test_defaults_are_the_exact_invariance(self) -> None:
        cfg = MCGIConfig()
        assert cfg.hard_rank_eval is True
        assert cfg.symmetrize_order_reversal is True

    def test_rank_transform_defaults_on_and_the_control_is_legal(self) -> None:
        assert MCGIConfig().rank_transform is True
        assert MCGIConfig(rank_transform=False).hard_rank_eval is True

    @pytest.mark.parametrize(
        "kwargs",
        [{"hard_rank_eval": False}, {"soft_rank_temperature": 0.05}, {"backbone": "conv"}],
    )
    def test_retired_and_illegal_knobs_raise(self, kwargs: dict) -> None:
        with pytest.raises(ValidationError):
            MCGIConfig(**kwargs)

    def test_frozen_and_strict(self) -> None:
        cfg = MCGIConfig()
        with pytest.raises(ValidationError):
            cfg.hard_rank_eval = False
        with pytest.raises(ValidationError):
            MCGIConfig(hard_rank=True)


def test_the_dlbae_arm_loads_its_block_typed() -> None:
    """#1711: the block reached the strategy as a dict, so getattr read every default."""
    from spectramr.config.settings import TrainingSettings

    cfg = TrainingSettings.from_yaml(
        "experiments/inprogress/dispersion_bloch_ae/dlbae_brain_5field.yaml"
    ).training.dispersion_bloch_ae
    assert isinstance(cfg, DispersionBlochAEConfig)


def test_the_lcah_arm_loads_its_block_typed() -> None:
    """The block must reach the strategy typed, not as a dict of unvalidated keys."""
    from spectramr.config.settings import TrainingSettings

    cfg = TrainingSettings.from_yaml(
        "experiments/inprogress/acq_hypernetwork/lcah_recon_multifield.yaml"
    ).training.acq_hypernetwork
    assert isinstance(cfg, AcqHypernetworkConfig)
    assert cfg.hyper_layers == 2
